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
    if not isinstance(target_norm, (int, float)) or not torch.isfinite(torch.tensor(float(target_norm))) or float(target_norm) < 0:
        raise ValueError("target norm must be finite and nonnegative")
    n=torch.linalg.vector_norm(direction)
    if float(n) <= eps: return torch.zeros_like(direction)
    return direction*(float(target_norm)/float(n))


def effective_displacement(direction, features, eps=1e-12):
    """Maximum ||direction @ u_i|| for feature vectors u_i.

    ``direction`` is the flattened/parameter-shaped D update and ``features``
    contains one projected feature per orientation. The last feature dimension
    must match direction's second dimension; no gradients are retained.
    """
    if direction.dtype != torch.float32 or not torch.isfinite(direction).all():
        raise ValueError("direction must be finite FP32")
    u = torch.as_tensor(features)
    if u.dtype != torch.float32 or not torch.isfinite(u).all():
        raise ValueError("features must be finite FP32")
    if direction.ndim != 2 or u.ndim != 2 or direction.shape[1] != u.shape[1]:
        raise ValueError("invalid direction/feature dimensions")
    if u.shape[0] == 0: raise ValueError("at least one feature is required")
    return torch.linalg.vector_norm(direction @ u.T, dim=0).max()


def scale_to_effective_displacement(direction, features, target_displacement, eps=1e-12):
    """Scale a direction to a declared maximum effective displacement."""
    if not isinstance(target_displacement, (int, float)) or not torch.isfinite(torch.tensor(float(target_displacement))) or float(target_displacement) <= 0:
        raise ValueError("target displacement must be finite and positive")
    d=effective_displacement(direction, features, eps)
    if float(d) <= eps: return torch.zeros_like(direction)
    scaled=direction*(float(target_displacement)/float(d))
    achieved=effective_displacement(scaled, features, eps)
    if not torch.isfinite(achieved): raise ValueError("nonfinite achieved displacement")
    return scaled


def norm_balanced_direct_update(current_D, gradients, projected_features, target_displacement, max_cumulative_displacement=None):
    """Build a detached candidate D using a norm-balanced direct update.

    This function never mutates ``current_D`` and does not instantiate or use an
    optimizer. The returned candidate is ``current_D - scaled_direction``.
    """
    if current_D.dtype != torch.float32 or not torch.isfinite(current_D).all():
        raise ValueError("current_D must be finite FP32")
    direction = norm_balanced_mean(gradients)
    scaled = scale_to_effective_displacement(direction, projected_features, target_displacement)
    if not torch.isfinite(scaled).all():
        raise ValueError("nonfinite direct update")
    candidate = current_D.detach().clone() - scaled
    if not torch.isfinite(candidate).all():
        raise ValueError("nonfinite candidate D")
    if max_cumulative_displacement is not None:
        if float(torch.linalg.vector_norm(candidate-current_D)) > float(max_cumulative_displacement):
            raise ValueError("cumulative displacement violation")
    return candidate, scaled


def diagnostic(direction, gradients, effective_displacements=None):
    _validate(gradients)
    n=torch.linalg.vector_norm(direction)
    cos=[]; dots=[]
    for g in gradients:
        gn=torch.linalg.vector_norm(g); dots.append(float(torch.dot(direction.flatten(),g.flatten())))
        cos.append(float(torch.dot(direction.flatten(),g.flatten())/(n*gn).clamp_min(1e-12)))
    return {'norm':float(n),'cosine_with_inputs':cos,'first_order_loss_change_for_unit_step':[-x for x in dots], 'improving_count':sum(x>0 for x in dots),'degrading_count':sum(x<0 for x in dots)}
