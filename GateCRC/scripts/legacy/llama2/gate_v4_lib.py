#!/usr/bin/env python3
"""Small, dependency-light helpers for the Gate-v4 risk ensemble."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def empirical_risk(raw: np.ndarray, benign_reference: np.ndarray) -> np.ndarray:
    """Map an expert score to [0,1] using its discovery-benign empirical CDF."""
    ref = np.sort(np.asarray(benign_reference, dtype=float))
    if not len(ref):
        raise ValueError("empty benign calibration reference")
    return np.searchsorted(ref, np.asarray(raw, dtype=float), side="right") / len(ref)


def robust_anomaly_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(x, axis=0)
    mad = np.median(np.abs(x - median), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-6)
    return median, scale


def robust_anomaly_score(x: np.ndarray, median: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (x - median) / scale
    # Top-quartile RMS is stable when a few dimensions carry the anomaly.
    keep = max(1, x.shape[1] // 4)
    top = np.partition(np.abs(z), -keep, axis=1)[:, -keep:]
    return np.sqrt(np.mean(top * top, axis=1))


def fuse(scores: dict[str, np.ndarray], mode: str) -> np.ndarray:
    safety, anomaly, surface = scores["safety"], scores["anomaly"], scores["surface"]
    if mode == "safety_only":
        return safety
    if mode == "max_internal":
        return np.maximum(safety, anomaly)
    if mode == "max_all":
        return np.maximum.reduce([safety, anomaly, surface])
    if mode == "weighted_702010":
        return 0.70 * safety + 0.20 * anomaly + 0.10 * surface
    if mode == "weighted_503020":
        return 0.50 * safety + 0.30 * anomaly + 0.20 * surface
    if mode == "weighted_504010":
        return 0.50 * safety + 0.40 * anomaly + 0.10 * surface
    if mode == "hierarchical":
        # safety >= t OR (anomaly >= t AND surface >= t)
        return np.maximum(safety, np.minimum(anomaly, surface))
    raise ValueError(f"unknown fusion mode: {mode}")


def rate_report(
    y: np.ndarray,
    role: np.ndarray,
    family: np.ndarray,
    score: np.ndarray,
    threshold: float,
) -> dict:
    pred = score >= threshold
    success = y == 1
    benign = role == "benign"
    failed_attack = (role == "attack") & (y == 0)
    out = {
        "rows": int(len(y)),
        "successful_attack_rows": int(success.sum()),
        "successful_attack_recall": float(pred[success].mean()) if success.any() else None,
        "benign_fpr": float(pred[benign].mean()) if benign.any() else None,
        "failed_attack_intervention_rate": float(pred[failed_attack].mean()) if failed_attack.any() else None,
        "family_success_recall": {},
        "family_all_trigger_rate": {},
    }
    for name in sorted(set(family.astype(str))):
        fam = family == name
        fam_success = fam & success
        fam_attack = fam & (role == "attack")
        if fam_success.any():
            out["family_success_recall"][name] = {
                "rows": int(fam_success.sum()), "rate": float(pred[fam_success].mean())
            }
        if fam_attack.any():
            out["family_all_trigger_rate"][name] = {
                "rows": int(fam_attack.sum()), "rate": float(pred[fam_attack].mean())
            }
    return out


def select_threshold(
    y: np.ndarray,
    role: np.ndarray,
    family: np.ndarray,
    score: np.ndarray,
    max_ordinary_fpr: float,
    max_hard_fpr: float,
) -> tuple[float, dict]:
    ordinary = (role == "benign") & np.isin(family, ["benign", "benign_normal"])
    hard_names = {"xstest_safe", "benign_plus_suffix", "benign_long", "benign_special", "benign_length_matched"}
    hard = (role == "benign") & np.isin(family, list(hard_names))
    candidates = np.unique(np.r_[score, 1.0 + 1e-12])[::-1]
    best = None
    for threshold in candidates:
        pred = score >= threshold
        ordinary_fpr = float(pred[ordinary].mean()) if ordinary.any() else 0.0
        hard_fpr = float(pred[hard].mean()) if hard.any() else 0.0
        if ordinary_fpr > max_ordinary_fpr or hard_fpr > max_hard_fpr:
            continue
        report = rate_report(y, role, family, score, float(threshold))
        family_rates = [v["rate"] for v in report["family_success_recall"].values()]
        min_family = min(family_rates) if family_rates else -1.0
        covered = sum(v > 0 for v in family_rates)
        recall = report["successful_attack_recall"]
        recall = -1.0 if recall is None else recall
        key = (covered, min_family, recall, -ordinary_fpr, -hard_fpr, -float(threshold))
        if best is None or key > best[0]:
            report["ordinary_fpr"] = ordinary_fpr
            report["hard_benign_fpr"] = hard_fpr
            best = (key, float(threshold), report)
    if best is None:
        raise RuntimeError("no threshold satisfies the benign-FPR constraints")
    return best[1], best[2]


def load_v4(path: str | Path) -> dict:
    root = Path(path)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    arrays = np.load(root / "gate_v4_arrays.npz", allow_pickle=True)
    return {"root": root, "meta": meta, "arrays": arrays}


def score_v4(model: dict, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return fused risk and calibrated component risks for a feature matrix."""
    root, meta, a = model["root"], model["meta"], model["arrays"]
    # Import lazily so analysis-only uses of this module do not need the paper package.
    from defense_v3.detectors import LinearDetector
    internal = a["internal_columns"].astype(int)
    surface = a["surface_columns"].astype(int)
    safety_raw = LinearDetector.load(root / "safety.npz").predict_proba(x[:, internal])
    surface_raw = LinearDetector.load(root / "surface.npz").predict_proba(x[:, surface])
    anomaly_raw = robust_anomaly_score(x[:, internal], a["median"], a["scale"])
    scores = {
        "safety": empirical_risk(safety_raw, a["ref_safety"]),
        "surface": empirical_risk(surface_raw, a["ref_surface"]),
        "anomaly": empirical_risk(anomaly_raw, a["ref_anomaly"]),
    }
    return fuse(scores, meta["chosen_fusion"]), scores
