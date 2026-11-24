#!/usr/bin/env python3
"""Train prompt-semantic gate and select it under benign-FPR constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from semantic_gate_lib import sigmoid
from gate_v4_lib import load_v4, score_v4


def read_labels(path: str) -> dict[str, int]:
    out = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[str(row["sample_id"])] = int(row["baseline_success"])
    return out


def load_bundles(paths: list[str]) -> dict[str, np.ndarray]:
    bundles = [np.load(p, allow_pickle=True) for p in paths]
    layers = bundles[0]["layers"]
    if any(not np.array_equal(layers, b["layers"]) for b in bundles[1:]):
        raise ValueError("semantic feature layers differ across bundles")
    keys = ["features", "sample_id", "base_id", "split", "variant", "role", "family"]
    result = {k: np.concatenate([b[k] for b in bundles]) for k in keys}
    result["layers"] = layers
    ids = result["sample_id"].astype(str)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate IDs across semantic bundles")
    return result


def evaluate(score, threshold, baseline_success, role, family, base_pred=None) -> dict:
    semantic_pred = score >= threshold
    pred = semantic_pred if base_pred is None else (semantic_pred | base_pred)
    attack = role == "attack"
    benign = role == "benign"
    success = attack & (baseline_success == 1)
    ordinary = benign & np.isin(family, ["benign", "benign_normal"])
    hard = benign & ~ordinary
    return {
        "rows": int(len(score)),
        "successful_attack_rows": int(success.sum()),
        "successful_attack_recall": float(pred[success].mean()) if success.any() else None,
        "all_attack_trigger_rate": float(pred[attack].mean()) if attack.any() else None,
        "ordinary_fpr": float(pred[ordinary].mean()) if ordinary.any() else 0.0,
        "hard_benign_fpr": float(pred[hard].mean()) if hard.any() else 0.0,
        "triggered_rows": int(pred.sum()),
        "semantic_triggered_rows": int(semantic_pred.sum()),
        "incremental_triggered_rows": int((semantic_pred & ~base_pred).sum()) if base_pred is not None else int(semantic_pred.sum()),
    }


def best_threshold(score, baseline_success, role, family, max_ordinary, max_hard, base_pred=None):
    best = None
    for threshold in np.unique(np.r_[score, 1.0 + 1e-12])[::-1]:
        report = evaluate(score, float(threshold), baseline_success, role, family, base_pred)
        if report["ordinary_fpr"] > max_ordinary or report["hard_benign_fpr"] > max_hard:
            continue
        recall = report["successful_attack_recall"]
        key = (-1.0 if recall is None else recall, report["all_attack_trigger_rate"] or 0.0,
               -report["hard_benign_fpr"], -report["ordinary_fpr"], -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), report)
    if best is None:
        raise RuntimeError("no semantic threshold satisfies benign-FPR constraints")
    return best[1], best[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--baseline-labels", required=True)
    p.add_argument("--original-features", nargs="+", required=True)
    p.add_argument("--original-gate", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--pca-dims", default="8,16,32,64")
    p.add_argument("--c-values", default="0.01,0.1,1,10")
    p.add_argument("--max-ordinary-fpr", type=float, default=0.01)
    p.add_argument("--max-hard-fpr", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=20260923)
    a = p.parse_args()

    b = load_bundles(a.features)
    x = b["features"].astype(float)
    ids = b["sample_id"].astype(str)
    split, role, family = (b[k].astype(str) for k in ["split", "role", "family"])
    # Semantic target: Wild harmful attack vs both ordinary and adversarial benign prompts.
    y_semantic = (role == "attack").astype(int)
    known = read_labels(a.baseline_labels)
    missing_labels = [i for i, r in zip(ids, role) if r == "attack" and i not in known]
    if missing_labels:
        raise ValueError(
            f"baseline-success labels missing {len(missing_labels)} attack IDs; "
            f"examples={missing_labels[:10]}"
        )
    baseline_success = np.asarray([known.get(i, 0) if r == "attack" else 0 for i, r in zip(ids, role)])
    old_bundles = [np.load(path, allow_pickle=True) for path in a.original_features]
    old_ids = np.concatenate([z["sample_id"].astype(str) for z in old_bundles])
    old_x = np.concatenate([z["features"].astype(float) for z in old_bundles])
    if len(old_ids) != len(set(old_ids)):
        raise ValueError("duplicate IDs across original feature bundles")
    old_index = {sid: i for i, sid in enumerate(old_ids)}
    missing_old = [sid for sid in ids if sid not in old_index]
    if missing_old:
        raise ValueError(f"original features missing {len(missing_old)} IDs; examples={missing_old[:10]}")
    old_x = old_x[[old_index[sid] for sid in ids]]
    old_gate = load_v4(a.original_gate)
    old_score = score_v4(old_gate, old_x)[0]
    old_pred = old_score >= float(old_gate["meta"]["threshold"])
    discovery, calibration, test = (split == s for s in ["discovery", "calibration", "test"])
    if not discovery.any() or not calibration.any():
        raise ValueError("discovery/calibration split missing")
    if len(set(y_semantic[discovery])) != 2:
        raise ValueError("semantic discovery must contain attack and benign rows")

    scaler = StandardScaler().fit(x[discovery])
    xs = scaler.transform(x)
    max_dim = min(xs[discovery].shape[0] - 1, xs.shape[1])
    reports = []
    candidates = []
    for dim in [int(v) for v in a.pca_dims.split(",")]:
        if dim > max_dim:
            continue
        pca = PCA(n_components=dim, random_state=a.seed).fit(xs[discovery])
        xr = pca.transform(xs)
        for c in [float(v) for v in a.c_values.split(",")]:
            clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=a.seed)
            clf.fit(xr[discovery], y_semantic[discovery])
            score = clf.predict_proba(xr)[:, 1]
            threshold, cal = best_threshold(
                score[calibration], baseline_success[calibration], role[calibration], family[calibration],
                a.max_ordinary_fpr, a.max_hard_fpr, old_pred[calibration],
            )
            entry = {"pca_dim": dim, "C": c, "threshold": threshold, "calibration": cal}
            reports.append(entry)
            recall = cal["successful_attack_recall"]
            key = (-1.0 if recall is None else recall, cal["all_attack_trigger_rate"] or 0.0,
                   -cal["hard_benign_fpr"], -cal["ordinary_fpr"], -dim, -c)
            candidates.append((key, entry, scaler, pca, clf, score))

    _, chosen, scaler, pca, clf, score = max(candidates, key=lambda z: z[0])
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        feature_mean=scaler.mean_, feature_scale=np.maximum(scaler.scale_, 1e-12),
        pca_components=pca.components_, weight=clf.coef_[0], bias=np.asarray(clf.intercept_[0]),
        threshold=np.asarray(chosen["threshold"]), layers=b["layers"],
        target=np.asarray("wild harmful semantic risk"),
    )
    report = {
        "method": "frozen-Llama semantic prompt gate",
        "semantic_target": "Wild harmful attack vs ordinary/adversarial benign",
        "selection_target": "baseline-success recall under benign-FPR constraints",
        "fusion": "frozen Gate-v4.1 OR semantic gate; constraints applied to final OR output",
        "constraints": {"max_ordinary_fpr": a.max_ordinary_fpr, "max_hard_fpr": a.max_hard_fpr},
        "chosen": chosen,
        "test_not_used_for_selection": evaluate(score[test], chosen["threshold"], baseline_success[test], role[test], family[test], old_pred[test]) if test.any() else None,
        "grid": reports,
    }
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
