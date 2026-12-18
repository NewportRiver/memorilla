"""Model-independent, deterministic gradient aggregation for LITE-008-STAGE-B-R1.

All inputs are detached FP32 tensors. This module never mutates optimizer state or D.
"""
from __future__ import annotations
import torch


def _validate(gs):
    if not gs: raise ValueError("at least one gradient is required")
    shape=gs[0].shape
    if any(g.shape != shape for g in gs): raise ValueError("gradient shape mismatch")
    if any(g.dtype != torch.float32 for g in gs): raise TypeError("gradients must be FP32")
    if any(not torch.isfinite(g).all() for g in gs): raise ValueError("nonfinite gradient")


def mean_direction(gradients):
    _validate(gradients); return torch.stack([g.detach() for g in gradients]).mean(0)


def pcgrad(gradients):
    """Project conflicts in fixed input-order, then arithmetic-average results."""
    _validate(gradients)
    out=[g.detach().clone() for g in gradients]
    refs=[g.detach().clone() for g in gradients]
    for i in range(len(out)):
        for j in range(len(refs)):
            if i == j: continue
            ref=refs[j]; denom=torch.dot(ref.flatten(),ref.flatten())
            dot=torch.dot(out[i].flatten(),ref.flatten())
            if dot < 0 and float(denom) > 1e-20:
                out[i] = out[i] - (dot/denom)*ref
    return torch.stack(out).mean(0)


def norm_balanced_mean(gradients, eps=1e-12):
    _validate(gradients)
    return torch.stack([g/(torch.linalg.vector_norm(g).clamp_min(eps)) for g in gradients]).mean(0)


def scale_to_norm(direction, target_norm, eps=1e-12):
    if direction.dtype != torch.float32 or not torch.isfinite(direction).all(): raise ValueError("invalid direction")
    n=torch.linalg.vector_norm(direction)
    if float(n) <= eps: return torch.zeros_like(direction)
    return direction*(float(target_norm)/float(n))


def diagnostic(direction, gradients, effective_displacements=None):
    _validate(gradients)
    n=torch.linalg.vector_norm(direction)
    cos=[]; dots=[]
    for g in gradients:
        gn=torch.linalg.vector_norm(g); dots.append(float(torch.dot(direction.flatten(),g.flatten())))
        cos.append(float(torch.dot(direction.flatten(),g.flatten())/(n*gn).clamp_min(1e-12)))
    return {'norm':float(n),'cosine_with_inputs':cos,'first_order_loss_change_for_unit_step':[-x for x in dots], 'improving_count':sum(x>0 for x in dots),'degrading_count':sum(x<0 for x in dots)}
