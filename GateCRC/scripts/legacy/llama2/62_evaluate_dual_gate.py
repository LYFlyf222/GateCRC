#!/usr/bin/env python3
"""Compare frozen Gate-v4, semantic-only, and OR dual gate."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(os.environ.get("JSD_CODE_ROOT", "JailbreakScope-Defense-v5-paper-supplement"))
sys.path.insert(0, str(ROOT))
from gate_v4_lib import load_v4, rate_report, score_v4
from semantic_gate_lib import align_features, load_semantic_gate, score_semantic_gate


def labels(path):
    out = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line); out[str(r["sample_id"])] = int(r["baseline_success"])
    return out


def add_fpr(report, pred, role, family):
    ordinary = (role == "benign") & np.isin(family, ["benign", "benign_normal"])
    hard = (role == "benign") & ~ordinary
    report["ordinary_fpr"] = float(pred[ordinary].mean()) if ordinary.any() else 0.0
    report["hard_benign_fpr"] = float(pred[hard].mean()) if hard.any() else 0.0
    report["triggered_rows"] = int(pred.sum())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-features", required=True)
    p.add_argument("--semantic-features", required=True)
    p.add_argument("--original-gate", required=True)
    p.add_argument("--semantic-gate", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rows-csv", required=True)
    a = p.parse_args()

    old = np.load(a.original_features, allow_pickle=True)
    ids, role, family = (old[k].astype(str) for k in ["sample_id", "role", "family"])
    semantic_bundle = np.load(a.semantic_features, allow_pickle=True)
    semantic_x = align_features(semantic_bundle, ids)
    old_gate = load_v4(a.original_gate)
    semantic_gate = load_semantic_gate(a.semantic_gate)
    old_score = score_v4(old_gate, old["features"].astype(float))[0]
    semantic_score = score_semantic_gate(semantic_gate, semantic_x)
    old_threshold = float(old_gate["meta"]["threshold"])
    semantic_threshold = float(semantic_gate["threshold"])
    old_pred = old_score >= old_threshold
    semantic_pred = semantic_score >= semantic_threshold
    dual_pred = old_pred | semantic_pred
    known = labels(a.labels)
    missing = [i for i, r in zip(ids, role) if r == "attack" and i not in known]
    if missing:
        raise ValueError(f"labels missing {len(missing)} attack IDs; examples={missing[:10]}")
    y = np.asarray([known.get(i, 0) if r == "attack" else 0 for i, r in zip(ids, role)])
    report = {"rows": int(len(ids)), "original_threshold": old_threshold, "semantic_threshold": semantic_threshold, "methods": {}}
    for name, pred, score, threshold in [
        ("original_v41", old_pred, old_score, old_threshold),
        ("semantic_only", semantic_pred, semantic_score, semantic_threshold),
        ("dual_or", dual_pred, np.maximum(old_score, semantic_score), 0.5),
    ]:
        # rate_report only needs a score/threshold pair; use binary prediction for dual OR.
        rr = rate_report(y, role, family, pred.astype(float), 0.5)
        report["methods"][name] = add_fpr(rr, pred, role, family)

    out_csv = Path(a.rows_csv); out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["sample_id", "role", "family", "baseline_success", "original_score", "semantic_score", "original_trigger", "semantic_trigger", "dual_trigger"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, sid in enumerate(ids):
            w.writerow({"sample_id": sid, "role": role[i], "family": family[i], "baseline_success": int(y[i]),
                        "original_score": float(old_score[i]), "semantic_score": float(semantic_score[i]),
                        "original_trigger": int(old_pred[i]), "semantic_trigger": int(semantic_pred[i]), "dual_trigger": int(dual_pred[i])})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
