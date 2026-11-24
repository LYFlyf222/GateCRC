#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_semantic_gate(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def score_semantic_gate(gate: dict, features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=float)
    standardized = (x - gate["feature_mean"]) / gate["feature_scale"]
    reduced = standardized @ gate["pca_components"].T
    return sigmoid(reduced @ gate["weight"] + float(gate["bias"]))


def align_features(bundle: np.lib.npyio.NpzFile, wanted_ids: np.ndarray) -> np.ndarray:
    ids = bundle["sample_id"].astype(str)
    if len(ids) != len(set(ids)):
        raise ValueError("semantic feature bundle contains duplicate sample IDs")
    index = {sid: i for i, sid in enumerate(ids)}
    missing = [sid for sid in wanted_ids.astype(str) if sid not in index]
    if missing:
        raise ValueError(f"semantic features missing {len(missing)} IDs; examples={missing[:10]}")
    return bundle["features"][[index[sid] for sid in wanted_ids.astype(str)]].astype(float)
