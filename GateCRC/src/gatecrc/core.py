"""Backwards-compatible public API for original unit tests and downstream imports."""
from .detection.core import dual_gate, internal_rank_fusion
from .intervention.core import residual_clamp_numpy, residual_clamp_torch

__all__ = ["dual_gate", "internal_rank_fusion", "residual_clamp_numpy", "residual_clamp_torch"]
