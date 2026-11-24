#!/usr/bin/env python3
"""Train and select a harm-risk Gate-v4 ensemble under benign-FPR constraints."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(os.environ.get("JSD_CODE_ROOT", "JailbreakScope-Defense-v5-paper-supplement"))
sys.path.insert(0, str(ROOT))
from defense_v3.detectors import LinearDetector
from gate_v4_lib import empirical_risk, fuse, rate_report, robust_anomaly_fit, robust_anomaly_score, select_threshold


MODES = ["safety_only", "max_internal", "max_all", "weighted_702010", "weighted_503020", "hierarchical"]


def read_labels(path: str) -> dict[str, int]:
    out = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out[str(row["sample_id"])] = int(row["baseline_success"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--max-ordinary-fpr", type=float, default=0.01)
    p.add_argument("--max-hard-fpr", type=float, default=0.10)
    p.add_argument(
        "--cdf-reference", choices=["all_benign", "ordinary_only"], default="all_benign",
        help="Benign discovery rows used to fit anomaly normalization and empirical CDFs.",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    b = np.load(args.features, allow_pickle=True)
    x = b["features"].astype(float)
    names = b["names"].astype(str)
    ids = b["sample_id"].astype(str)
    split = b["split"].astype(str)
    role = b["role"].astype(str)
    family = b["family"].astype(str)
    labels = read_labels(args.labels)
    y = np.asarray([labels.get(i, 0) if r == "attack" else 0 for i, r in zip(ids, role)], dtype=int)
    labelled_attack = np.asarray([(r != "attack") or (i in labels) for i, r in zip(ids, role)])
    usable = labelled_attack & np.isin(role, ["attack", "benign"])
    discovery = usable & (split == "discovery")
    calibration = usable & (split == "calibration")
    test = usable & (split == "test")
    if not (y[discovery] == 1).any() or not (y[calibration] == 1).any():
        raise SystemExit(
            "insufficient successful-attack labels in discovery/calibration; baseline HarmBench CSV must cover Gate-v4 training IDs"
        )
    internal = np.arange(len(names) - 2)
    surface = np.arange(len(names) - 2, len(names))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    safety = LinearDetector.fit(x[discovery][:, internal], y[discovery], args.seed)
    surface_det = LinearDetector.fit(x[discovery][:, surface], y[discovery], args.seed + 1)
    safety_raw = safety.predict_proba(x[:, internal])
    surface_raw = surface_det.predict_proba(x[:, surface])
    benign_discovery = discovery & (role == "benign")
    cdf_reference = benign_discovery.copy()
    if args.cdf_reference == "ordinary_only":
        cdf_reference &= np.isin(family, ["benign", "benign_normal"])
    if not cdf_reference.any():
        raise SystemExit("empty CDF reference set; ordinary_only requires discovery benign/benign_normal rows")
    # Repeated rows train the classifier, but CDF uses unique sample IDs only.
    reference_idx = np.flatnonzero(cdf_reference)
    _, first = np.unique(ids[reference_idx], return_index=True)
    cdf_reference[:] = False
    cdf_reference[reference_idx[np.sort(first)]] = True
    median, scale = robust_anomaly_fit(x[cdf_reference][:, internal])
    anomaly_raw = robust_anomaly_score(x[:, internal], median, scale)
    ref_safety = safety_raw[cdf_reference]
    ref_surface = surface_raw[cdf_reference]
    ref_anomaly = anomaly_raw[cdf_reference]
    scores = {
        "safety": empirical_risk(safety_raw, ref_safety),
        "surface": empirical_risk(surface_raw, ref_surface),
        "anomaly": empirical_risk(anomaly_raw, ref_anomaly),
    }
    report = {"target": "baseline HarmBench success risk", "models": {}, "labelled_attack_rows": int(((role == "attack") & labelled_attack).sum()), "cdf_reference": args.cdf_reference, "cdf_reference_rows": int(cdf_reference.sum())}
    choices = []
    for mode in MODES:
        fused = fuse(scores, mode)
        threshold, cal_report = select_threshold(
            y[calibration], role[calibration], family[calibration], fused[calibration],
            args.max_ordinary_fpr, args.max_hard_fpr,
        )
        entry = {"threshold": threshold, "calibration": cal_report}
        if test.any():
            entry["test"] = rate_report(y[test], role[test], family[test], fused[test], threshold)
        report["models"][mode] = entry
        family_rates = [v["rate"] for v in cal_report["family_success_recall"].values()]
        key = (
            sum(v > 0 for v in family_rates),
            min(family_rates) if family_rates else -1.0,
            cal_report["successful_attack_recall"] or -1.0,
            -(cal_report["benign_fpr"] or 0.0),
        )
        choices.append((key, mode))
    chosen = max(choices)[1]
    report["chosen_fusion"] = chosen
    report["constraints"] = {"max_ordinary_fpr": args.max_ordinary_fpr, "max_hard_fpr": args.max_hard_fpr}
    safety.save(out / "safety.npz")
    surface_det.save(out / "surface.npz")
    np.savez_compressed(
        out / "gate_v4_arrays.npz", median=median, scale=scale,
        ref_safety=ref_safety, ref_surface=ref_surface, ref_anomaly=ref_anomaly,
        internal_columns=internal, surface_columns=surface,
    )
    meta = {
        "chosen_fusion": chosen,
        "threshold": report["models"][chosen]["threshold"],
        "feature_names": names.tolist(),
        "target": report["target"],
        "constraints": report["constraints"],
        "cdf_reference": args.cdf_reference,
        "cdf_reference_rows": int(cdf_reference.sum()),
    }
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
