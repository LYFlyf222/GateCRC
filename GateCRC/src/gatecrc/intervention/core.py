"""Reference CRC projection-gap operations; not GPU-validated end-to-end hooks."""
from __future__ import annotations
import numpy as np


def residual_clamp_numpy(hidden, direction, target: float, alpha: float, triggered=True):
    """Position-wise one-sided projection-gap update: H + alpha * relu(m-Hd) d^T.

    Expected H: (...,hidden_dim), d: (hidden_dim,), unit normalized.
    Returns a new array and never modifies the input.
    """
    h=np.asarray(hidden);d=np.asarray(direction)
    if h.ndim<2 or d.ndim!=1 or h.shape[-1]!=d.shape[0]:raise ValueError('hidden/direction shape mismatch')
    if not 0<=alpha<=1:raise ValueError('alpha must be in [0,1]')
    if not np.allclose(np.linalg.norm(d),1,atol=1e-4):raise ValueError('direction must be unit length')
    if not triggered or alpha==0:return h.copy()
    f=h.astype(np.float64);v=d.astype(np.float64)
    gap=np.maximum(float(target)-np.matmul(f,v),0.)
    return (f+float(alpha)*gap[...,None]*v).astype(h.dtype,copy=False)

def residual_clamp_torch(hidden, direction, target: float, alpha: float, triggered=True):
    """Torch equivalent; import torch lazily to keep CPU-only audit dependencies small."""
    import torch
    if not 0<=alpha<=1: raise ValueError('alpha must be in [0,1]')
    if hidden.ndim<2 or hidden.shape[-1]!=direction.numel():raise ValueError('shape mismatch')
    d=direction.to(device=hidden.device,dtype=torch.float32).reshape(-1)
    if not torch.allclose(torch.linalg.vector_norm(d),torch.ones((),device=d.device),atol=1e-4):raise ValueError('nonunit direction')
    if not triggered or alpha==0:return hidden.clone()
    hf=hidden.float()
    gap=(float(target)-torch.matmul(hf,d)).clamp_min(0)
    return (hf+float(alpha)*gap.unsqueeze(-1)*d).to(hidden.dtype)
