"""Memory-bounded native forward-AD reference for G4.

This module deliberately contains no reverse-mode JVP fallback.  It propagates
one primal/tangent pair through one temporary FP32 decoder layer at a time.
"""
from __future__ import annotations
import copy
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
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
    with torch.no_grad(), forward_ad.dual_level():
        dual = forward_ad.make_dual(hidden, tangent)
        dual_norm = norm(dual)
        _, ht = forward_ad.unpack_dual(dual_norm)
        assert ht is not None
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


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qualify_model(mode="reduced", point="projected_A"):
    """Run one bounded model-backed native forward-AD qualification.

    Reverse-mode is used only to create the comparison direction; the reported
    independent derivative is produced by ``forward_ad`` in ``layerwise_dual``.
    """
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from experiments.lite_contrastive_worker import load_model, gradient
    from experiments.lite008z_r3_qualification import objective_and_grad
    from experiments.lite008n.layerwise_reference import masks, layer_call
    from experiments.lite_g4_contrastive_projected import causal_prediction_slice, EXPECTED
    from experiments.lite008z_gradient_gate import PROJ

    outdir = Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
    sealed = outdir/'recovered-individual.json'
    if not sealed.exists():
        raise FileNotFoundError(f'sealed operating points missing: {sealed}')
    cal = json.loads(sealed.read_text())
    vectors = [torch.tensor(v, dtype=torch.float32) for v in cal['features']['individual']]
    m, prefix, _native, (a, b) = load_model()
    # Native forward AD is unsupported by CPU flash SDPA; eager math attention is
    # the authorized mathematically equivalent reference backend.
    m.config._attn_implementation = 'eager'
    m.model.config._attn_implementation = 'eager'
    proj = torch.load(PROJ, map_location='cpu', weights_only=True)
    x = vectors[0 if point.endswith('A') else 1]
    z = proj['eos'].float() + proj['W'].float() @ x
    latent_hash = hashlib.sha256(z.numpy().tobytes()).hexdigest()
    expected = EXPECTED[point]
    if latent_hash != expected:
        raise RuntimeError(f'{point} latent hash mismatch: {latent_hash} != {expected}')
    correct = 'A' if point.endswith('A') else 'B'
    depth = 2 if mode == 'reduced' else len(m.model.layers)
    if mode == 'reduced':
        original_layers = m.model.layers
        m.model.layers = torch.nn.ModuleList(list(original_layers[:depth]))
    ra = objective_and_grad(m, prefix, z, a)
    rb = objective_and_grad(m, prefix, z, b)
    reverse = gradient(ra['score'], rb['score'], ra['grad'][0, 0], rb['grad'][0, 0], correct)
    reference_scores = {'A': float(ra['score']), 'B': float(rb['score'])}
    if mode == 'reduced':
        m.model.layers = original_layers
    direction = (reverse/reverse.norm()).detach()
    rows = []
    start = time.monotonic()
    for name, target in [('A', a), ('B', b)]:
        hidden = torch.cat([z.view(1, 1, -1), prefix,
                            m.get_input_embeddings()(target[None]).detach().float()], 1)
        tangent = torch.zeros_like(hidden); tangent[:, 0, :] = direction
        primal, tangent_out = layerwise_dual(m, hidden, tangent, masks, layer_call, depth)
        norm = copy.deepcopy(m.model.norm).float()
        weight = m.lm_head.weight.detach().float()
        score, score_t = causal_score_tangent(primal, tangent_out, norm, weight, target, causal_prediction_slice)
        score_error = abs(float(score)-reference_scores[name])
        rows.append({'candidate': name, 'score': float(score), 'reference_score': reference_scores[name],
                     'score_absolute_error': score_error, 'primal_passed': score_error <= 2e-5,
                     'forward_tangent': float(score_t), 'prediction_length': len(target), 'depth': depth})
        del hidden, tangent, primal, tangent_out, norm, weight
    sa, sb = rows[0]['score'], rows[1]['score']
    ta, tb = rows[0]['forward_tangent'], rows[1]['forward_tangent']
    margin = sa-sb if correct == 'A' else sb-sa
    margin_t = ta-tb if correct == 'A' else tb-ta
    loss = float(torch.nn.functional.softplus(torch.tensor(-margin)))
    loss_t = float(-torch.sigmoid(torch.tensor(-margin))*margin_t)
    reverse_directional = float(reverse.double() @ direction.double())
    forward_directional = loss_t
    absolute_error = abs(forward_directional-reverse_directional)
    relative_error = absolute_error/max(abs(reverse_directional),1e-30)
    sign_agreement = abs(reverse_directional) <= 1e-4 or reverse_directional*forward_directional > 0
    numerical_passed = (relative_error <= 0.001 or absolute_error <= 0.0001) and sign_agreement and all(r['primal_passed'] for r in rows)
    result = {'schema':'LITE-008-G4-NATIVE-FORWARD-AD-v1','status':'COMPLETED' if numerical_passed else 'FAILED_NUMERICAL_ACCEPTANCE',
              'mode':mode,'point':point,'latent_sha256':latent_hash,'projection_sha256':_sha(PROJ),
              'direction':'reverse_mode_contrastive_gradient_normalized','reference_depth':depth,'forward_depth':depth,'reverse_gradient_norm':float(reverse.norm()),
              'candidates':rows,'margin':margin,'margin_tangent':margin_t,'loss':loss,
              'loss_tangent':loss_t,'reverse_directional':reverse_directional,'forward_directional':forward_directional,
              'absolute_error':absolute_error,'relative_error':relative_error,'sign_agreement':sign_agreement,
              'numerical_passed':numerical_passed,'elapsed_seconds':time.monotonic()-start,'optimizer_updates':0}
    output = os.environ.get('MEMORILLA_WORK_OUTPUT')
    if output:
        p=Path(output); p.mkdir(parents=True, exist_ok=True); (p/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if not numerical_passed:
        raise RuntimeError('forward/reverse numerical acceptance failed')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--mode', choices=['reduced', 'full'], default='reduced')
    ap.add_argument('--point', choices=['projected_A', 'projected_B'], default='projected_A')
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.synthetic:
        print(json.dumps(synthetic_forward_ad_regression()))
    else:
        qualify_model(args.mode, args.point)
