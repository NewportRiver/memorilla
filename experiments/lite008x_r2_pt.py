"""Read-only historical PT schema adapter; synthetic tests are NOT qualification.

Schema is derived from lite008w/fit_projection.py: exactly W, eos, lambda,
manifest_sha256, feature_sha256, teacher_keys (ordered list of tuple pairs).
No model loader, fitting, conversion, or unrestricted pickle fallback exists here.
The parent supplies an independently trusted contract, crosswalk and inventories.
JSON reference uses Python accumulation then float32 rounding; Torch uses float32
matvec accumulation, so compare with explicit atol/rtol, NOT equal output hashes.
"""
import io
import math
from pathlib import Path

from experiments.lite008x_r1_immutable import (
    IntegrityError, REQUIRED, canonical, digest, file_hash, verify_bundle,
)

HISTORICAL_SHA256 = '1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'
KEYS = {'W', 'eos', 'lambda', 'manifest_sha256', 'feature_sha256', 'teacher_keys'}
CONTRACT_KEYS = {'projection_sha256', 'manifest_sha256', 'feature_sha256',
                 'teacher_keys', 'crosswalk', 'encoder', 'decoder'}


def tensor_hash(tensor):
    """Hash dtype, shape and exact contiguous CPU bytes (no NumPy dependency)."""
    import torch
    if type(tensor) is not torch.Tensor or tensor.device.type != 'cpu':
        raise IntegrityError('ordinary CPU tensor required')
    raw = bytes(tensor.detach().contiguous().view(torch.uint8).reshape(-1).tolist())
    return digest(canonical({'dtype': str(tensor.dtype), 'shape': list(tensor.shape)}) + raw)


def input_hash(identity, feature):
    return digest(canonical({'identity': identity, 'feature_sha256': tensor_hash(feature)}))


def _tensor(t, shape):
    import torch
    if (type(t) is not torch.Tensor or t.device.type != 'cpu' or
            t.layout != torch.strided or t.dtype != torch.float32 or
            tuple(t.shape) != tuple(shape) or t.requires_grad or t.grad_fn is not None or
            not bool(torch.isfinite(t).all())):
        raise IntegrityError('tensor dtype/shape/finite/gradient violation')


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise IntegrityError('trusted lowercase SHA256 required')


def evaluate(path, contract, row_key, identity, feature, expected_input_sha256):
    """Historical dimensions and historical artifact SHA are non-overridable.

    Contract keys: projection_sha256, manifest_sha256, feature_sha256,
    teacher_keys (ordered pair roster), crosswalk (row_key -> complete identity),
    encoder and decoder (R1 exact inventory specs). Identity must match the
    supplied crosswalk exactly, including all R1 REQUIRED content fields.
    This computes one EOS + W @ x, not a model/decoder forward or qualification.
    """
    if contract.get('projection_sha256') != HISTORICAL_SHA256:
        raise IntegrityError('not the historical projection')
    return _evaluate(path, contract, row_key, identity, feature,
                     expected_input_sha256, (576, 384), False)


def evaluate_synthetic(path, contract, row_key, identity, feature,
                       expected_input_sha256, *, shape):
    """Explicitly isolated tiny fixture API; cannot qualify real-sized artifacts."""
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(type(n) is not int or not 0 < n <= 16 for n in shape)):
        raise IntegrityError('synthetic dimensions must be in 1..16')
    if contract.get('projection_sha256') == HISTORICAL_SHA256:
        raise IntegrityError('historical artifact forbidden in synthetic API')
    return _evaluate(path, contract, row_key, identity, feature,
                     expected_input_sha256, tuple(shape), True)


def _evaluate(path, contract, row_key, identity, feature, expected_input, shape, synthetic):
    import torch
    if set(contract) != CONTRACT_KEYS:
        raise IntegrityError('incomplete/extra trusted contract keys')
    contract_before = digest(canonical(contract))
    for key in ('projection_sha256', 'manifest_sha256', 'feature_sha256'):
        _sha(contract[key])
    _sha(expected_input)
    if not REQUIRED <= identity.keys() or any(identity[k] is None or identity[k] == '' for k in REQUIRED):
        raise IntegrityError('incomplete identity')
    if identity != contract['crosswalk'].get(row_key):
        raise IntegrityError('crosswalk identity mismatch')
    if (identity['manifest_sha256'] != contract['manifest_sha256'] or
            identity['factual_direction'] not in ('A', 'B') or
            len(identity['candidate_answers']) != 2 or len(identity['candidate_token_ids']) != 2):
        raise IntegrityError('manifest/candidate identity mismatch')
    enc, dec = verify_bundle(contract['encoder']), verify_bundle(contract['decoder'])
    if identity['encoder_identity'] != enc or identity['decoder_identity'] != dec:
        raise IntegrityError('model identity mismatch')
    _tensor(feature, (shape[1],))
    before_input = input_hash(identity, feature)
    if before_input != expected_input:
        raise IntegrityError('input SHA mismatch')
    path = Path(path)
    if path.stat().st_size > 67108864:
        raise IntegrityError('artifact exceeds size cap')
    pre = file_hash(path)
    raw = path.read_bytes()
    if pre != contract['projection_sha256'] or digest(raw) != pre:
        raise IntegrityError('artifact SHA mismatch')
    # Deserialize the verified byte snapshot, never a second path open.
    obj = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    if file_hash(path) != pre:
        raise IntegrityError('artifact changed during load')
    if type(obj) is not dict or set(obj) != KEYS:
        raise IntegrityError('historical schema keys mismatch')
    if type(obj['lambda']) is not float or obj['lambda'] != 0.001:
        raise IntegrityError('lambda mismatch')
    for key in ('manifest_sha256', 'feature_sha256'):
        if obj[key] != contract[key]:
            raise IntegrityError(key + ' mismatch')
    roster = obj['teacher_keys']
    if (type(roster) is not list or not roster or
            any(type(pair) is not tuple or len(pair) != 2 or
                any(type(v) is not str or not v for v in pair) for pair in roster) or
            len(set(roster)) != len(roster) or canonical(roster) != canonical(contract['teacher_keys'])):
        raise IntegrityError('teacher association/order mismatch')
    w, eos = obj['W'], obj['eos']
    _tensor(w, shape)
    _tensor(eos, (shape[0],))
    before = {'W': tensor_hash(w), 'eos': tensor_hash(eos)}
    metadata = canonical({k: obj[k] for k in KEYS - {'W', 'eos'}})
    with torch.no_grad():
        z = eos + w @ feature
    _tensor(z, (shape[0],))
    if (before != {'W': tensor_hash(w), 'eos': tensor_hash(eos)} or
            metadata != canonical({k: obj[k] for k in KEYS - {'W', 'eos'}}) or
            before_input != input_hash(identity, feature) or
            contract_before != digest(canonical(contract)) or file_hash(path) != pre or
            verify_bundle(contract['encoder']) != enc or verify_bundle(contract['decoder']) != dec):
        raise IntegrityError('post-forward mutation detected')
    _tensor(w, shape)
    _tensor(eos, (shape[0],))
    _tensor(feature, (shape[1],))
    return {'status': 'SYNTHETIC_ONLY' if synthetic else 'HISTORICAL_MATVEC_ONLY',
            'projection_sha256': pre, 'input_sha256': before_input,
            'tensor_sha256': before, 'output_sha256': tensor_hash(z),
            'output': z.tolist(), 'encoder_identity': enc, 'decoder_identity': dec,
            'optimizer_updates': 0, 'solver_operations': 0, 'decoder_forwards': 0}


def compare_json_reference(result, reference, *, atol=1e-6, rtol=1e-5):
    """Compare R1 JSON output; bind identical artifact tensor values separately.

    PT and JSON container/input/output hashes intentionally differ. Parent must
    establish provenance equivalence; this function checks numeric parity only.
    """
    if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise IntegrityError('invalid comparison tolerance')
    a, b = result['output'], reference['output']
    if len(a) != len(b) or not all(math.isfinite(x) and math.isfinite(y) and
            abs(x-y) <= atol + rtol * abs(y) for x, y in zip(a, b)):
        raise IntegrityError('JSON/Torch numerical mismatch')
    return {'matched': True, 'atol': atol, 'rtol': rtol,
            'max_abs_error': max((abs(x-y) for x, y in zip(a, b)), default=0.0)}
