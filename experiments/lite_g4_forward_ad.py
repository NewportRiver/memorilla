"""Memory-bounded native forward-AD reference for G4.

This module deliberately contains no reverse-mode JVP fallback.  It propagates
one primal/tangent pair through one temporary FP32 decoder layer at a time.
"""
from __future__ import annotations
import copy
import torch
from torch.autograd import forward_ad


def layerwise_dual(m, hidden, tangent, masks_fn, layer_fn, depth=None):
    """Return final primal and tangent, releasing each temporary layer."""
    primal = hidden.detach().float()
    tang = tangent.detach().float()
    posids, pos, mask, pe = masks_fn(m, primal)
    if depth is None:
        depth = len(m.model.layers)
    for index in range(depth):
        layer = copy.deepcopy(m.model.layers[index]).float()
        try:
            with torch.no_grad(), forward_ad.dual_level():
                dual = forward_ad.make_dual(primal, tang)
                result = layer_fn(layer, dual, mask, posids, pos, pe)
                primal, tang = forward_ad.unpack_dual(result)
                if tang is None:
                    raise RuntimeError(f'layer {index} dropped forward tangent')
                primal = primal.detach().float()
                tang = tang.detach().float()
        finally:
            del layer
    return primal, tang


def causal_score_tangent(hidden, tangent, norm, output_weight, target, prediction_slice):
    """Score a complete candidate and its forward tangent with full vocab norm."""
    h = norm(hidden)
    ht = torch.func.jvp(norm, (hidden,), (tangent,))[1]
    sl = prediction_slice(h.shape[1], len(target))
    logits = torch.nn.functional.linear(h[:, sl, :], output_weight).float()
    logits_t = torch.nn.functional.linear(ht[:, sl, :], output_weight).float()
    logp = torch.log_softmax(logits, dim=-1)
    probs = logp.exp()
    score = logp[0, torch.arange(len(target)), target].sum()
    score_t = (logits_t - (probs * logits_t).sum(dim=-1, keepdim=True))[0, torch.arange(len(target)), target].sum()
    return score, score_t


def contrastive_loss_tangent(score_a, tangent_a, score_b, tangent_b, correct):
    margin = score_a - score_b if correct == 'A' else score_b - score_a
    margin_tangent = tangent_a - tangent_b if correct == 'A' else tangent_b - tangent_a
    loss = torch.nn.functional.softplus(-margin)
    loss_tangent = -torch.sigmoid(-margin) * margin_tangent
    return loss, loss_tangent


def synthetic_forward_ad_regression():
    x = torch.tensor([0.7, -0.2], dtype=torch.float64)
    d = torch.tensor([1.3, 0.4], dtype=torch.float64)
    with forward_ad.dual_level():
        y = forward_ad.make_dual(x, d)
        out = (y * y).sum() + torch.sin(y).sum()
        primal, tangent = forward_ad.unpack_dual(out)
        assert tangent is not None
    expected = (2 * x + torch.cos(x)) @ d
    assert torch.allclose(tangent, expected, rtol=1e-10, atol=1e-10)
    return {"passed": True, "tangent": float(tangent), "expected": float(expected)}
