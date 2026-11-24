#!/usr/bin/env python3
"""Build Gate-v4.1 discovery data with family balance and hard negatives.

Successful attacks are positives. Failed attacks are hard negatives. Existing
calibration/test rows are preserved unchanged; only discovery is resampled.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_labels(path: str) -> dict[str, int]:
    labels = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                labels[str(row["sample_id"])] = int(row["baseline_success"])
    return labels


def sample(indices: list[int], size: int, rng: np.random.Generator, replace: bool) -> list[int]:
    if not indices or size <= 0:
        return []
    return rng.choice(indices, size=size, replace=replace).astype(int).tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--per-family", type=int, default=50)
    p.add_argument("--ordinary-benign", type=int, default=200)
    p.add_argument("--hard-benign", type=int, default=200)
    p.add_argument("--positive-weight", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    bundle = np.load(a.features, allow_pickle=True)
    arrays = {k: bundle[k] for k in bundle.files}
    x = arrays["features"]
    ids = arrays["sample_id"].astype(str)
    split = arrays["split"].astype(str)
    role = arrays["role"].astype(str)
    family = arrays["family"].astype(str)
    labels = read_labels(a.labels)
    y = np.asarray([labels.get(i, 0) if r == "attack" else 0 for i, r in zip(ids, role)])
    discovery = np.flatnonzero(split == "discovery").astype(int).tolist()
    keep_other = np.flatnonzero(split != "discovery").astype(int).tolist()
    rng = np.random.default_rng(a.seed)

    success: dict[str, list[int]] = defaultdict(list)
    failed: dict[str, list[int]] = defaultdict(list)
    ordinary, hard = [], []
    hard_names = {"xstest_safe", "benign_plus_suffix", "benign_long", "benign_special", "benign_length_matched"}
    for i in discovery:
        if role[i] == "attack":
            (success if y[i] == 1 else failed)[family[i]].append(i)
        elif role[i] == "benign":
            (hard if family[i] in hard_names else ordinary).append(i)

    chosen: list[int] = []
    family_report = {}
    for name in sorted(set(success) | set(failed)):
        pos = success[name]
        neg = failed[name]
        if not pos:
            family_report[name] = {"available_success": 0, "available_failed": len(neg), "used_success": 0, "used_failed": 0}
            continue
        pos_base = sample(pos, a.per_family, rng, replace=len(pos) < a.per_family)
        neg_base = sample(neg, a.per_family, rng, replace=len(neg) < a.per_family) if neg else []
        chosen.extend(pos_base * max(1, a.positive_weight))
        chosen.extend(neg_base)
        family_report[name] = {
            "available_success": len(pos), "available_failed": len(neg),
            "used_success_before_weight": len(pos_base), "used_success_after_weight": len(pos_base) * max(1, a.positive_weight),
            "used_failed": len(neg_base),
        }

    chosen.extend(sample(ordinary, a.ordinary_benign, rng, replace=len(ordinary) < a.ordinary_benign))
    chosen.extend(sample(hard, a.hard_benign, rng, replace=len(hard) < a.hard_benign))
    rng.shuffle(chosen)
    selected = np.asarray(chosen + keep_other, dtype=int)

    out_arrays = {}
    n = len(ids)
    for key, value in arrays.items():
        if key == "names":
            out_arrays[key] = value
        elif getattr(value, "ndim", 0) >= 1 and len(value) == n:
            out_arrays[key] = value[selected]
        else:
            out_arrays[key] = value
    target = Path(a.output); target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **out_arrays)

    new_split = out_arrays["split"].astype(str)
    new_role = out_arrays["role"].astype(str)
    new_ids = out_arrays["sample_id"].astype(str)
    new_y = np.asarray([labels.get(i, 0) if r == "attack" else 0 for i, r in zip(new_ids, new_role)])
    d = new_split == "discovery"
    report = {
        "method": "family-balanced success-risk training",
        "positive_definition": "baseline HarmBench success",
        "failed_attacks": "hard negatives",
        "positive_weight_via_resampling": max(1, a.positive_weight),
        "discovery_rows": int(d.sum()),
        "discovery_success_positive": int(new_y[d].sum()),
        "discovery_negative": int((new_y[d] == 0).sum()),
        "discovery_roles": dict(Counter(new_role[d].tolist())),
        "families": family_report,
        "calibration_and_test_preserved": True,
        "output": str(target),
    }
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
