"""Reference gate decision and internal rank fusion; not a model-loaded inference pipeline."""
from __future__ import annotations
from typing import Sequence
import numpy as np


def dual_gate(internal_score: float, semantic_score: float,
              internal_threshold: float, semantic_threshold: float) -> bool:
    """Trigger iff either risk score reaches its own threshold."""
    return bool(internal_score >= internal_threshold or semantic_score >= semantic_threshold)

def internal_rank_fusion(ranks: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted internal score after each feature-signal rank is calibrated on benign reference data."""
    a=np.asarray(ranks,dtype=float);w=np.asarray(weights,dtype=float)
    if a.shape!=(3,) or w.shape!=(3,): raise ValueError('expected success, anomaly, surface vectors')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(w)):raise ValueError('nonfinite ranks/weights')
    if np.any((a<0)|(a>1)) or np.any(w<0) or not np.isclose(w.sum(),1):raise ValueError('invalid ranks/weights')
    return float(np.dot(a,w))
