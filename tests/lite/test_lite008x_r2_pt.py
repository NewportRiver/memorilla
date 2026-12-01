"""Synthetic only. Run AFTER the parent clears Gate1; never loads real artifacts."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import lite008x_r2_pt as pt
from experiments.lite008x_r1_immutable import evaluate as json_evaluate
from experiments.lite008x_r1_immutable import canonical, digest, file_hash, verify_bundle


class FrozenPTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        model = self.root / 'model'
        model.mkdir()
        (model / 'weights').write_bytes(b'synthetic inventory; not a model')
        spec = {'root': str(model), 'files': {'weights': file_hash(model / 'weights')},
                'settings': {'synthetic': True}}
        ident = verify_bundle(spec)
        self.identity = dict(manifest_sha256='a'*64, partition='synthetic', entity='e',
            query='q', evidence='v', candidate_answers=['a', 'b'], candidate_token_ids=[1, 2],
            factual_direction='A', encoder_identity=ident, decoder_identity=ident,
            generation_config={'synthetic': True})
        self.obj = {'W': torch.tensor([[1., 2., 3.], [-2., 1., 0.]]),
                    'eos': torch.tensor([10., -5.]), 'lambda': .001,
                    'manifest_sha256': 'a'*64, 'feature_sha256': 'b'*64,
                    'teacher_keys': [('synthetic_0', 'A'), ('synthetic_0', 'B')]}
        self.path = self.root / 'synthetic.pt'
        self.contract = dict(projection_sha256='', manifest_sha256='a'*64,
            feature_sha256='b'*64, teacher_keys=copy.deepcopy(self.obj['teacher_keys']),
            crosswalk={'row': copy.deepcopy(self.identity)}, encoder=spec, decoder=copy.deepcopy(spec))
        self.x = torch.tensor([.5, -1., 2.])
        self.save()

    def save(self):
        torch.save(self.obj, self.path)
        self.contract['projection_sha256'] = file_hash(self.path)

    def run_adapter(self):
        return pt.evaluate_synthetic(self.path, self.contract, 'row', self.identity,
            self.x, pt.input_hash(self.identity, self.x), shape=(2, 3))

    def test_forward_orientation_eos_hashes_and_restricted_load(self):
        before = file_hash(self.path)
        with patch.object(torch, 'load', wraps=torch.load) as load:
            out = self.run_adapter()
        self.assertEqual(load.call_args.kwargs, {'weights_only': True, 'map_location': 'cpu'})
        self.assertEqual(out['output'], [14.5, -7.])
        self.assertEqual(out['status'], 'SYNTHETIC_ONLY')
        self.assertEqual(out['projection_sha256'], before)
        self.assertEqual(out, self.run_adapter())
        self.assertEqual(out['solver_operations'], 0)
        self.assertEqual(out['optimizer_updates'], 0)

    def test_json_reference_rounding_tolerance(self):
        obj = dict(dtype='float32', shape=[2, 3], W=self.obj['W'].tolist(),
                   eos=self.obj['eos'].tolist(), encoder_identity=self.identity['encoder_identity'],
                   decoder_identity=self.identity['decoder_identity'])
        path = self.root / 'reference.json'
        path.write_text(json.dumps(obj))
        feature = self.x.tolist()
        reference = json_evaluate(path, file_hash(path), (2, 3), self.contract['encoder'],
            self.contract['decoder'], self.identity, feature,
            digest(canonical({'identity': self.identity, 'feature': feature})))
        out = self.run_adapter()
        self.assertTrue(pt.compare_json_reference(out, reference)['matched'])
        reference['output'][0] += 1e-7
        self.assertTrue(pt.compare_json_reference(out, reference)['matched'])
        reference['output'][0] += 1
        with self.assertRaises(pt.IntegrityError):
            pt.compare_json_reference(out, reference)

    def test_schema_and_tensor_rejections(self):
        original = copy.deepcopy(self.obj)
        changes = [('extra', 1), ('lambda', .01), ('manifest_sha256', 'c'*64),
                   ('feature_sha256', 'c'*64), ('teacher_keys', [('wrong', 'A')]),
                   ('teacher_keys', list(reversed(self.obj['teacher_keys']))),
                   ('W', self.obj['W'].double()), ('W', self.obj['W'].T),
                   ('W', torch.full((2, 3), float('nan'))),
                   ('eos', torch.zeros(3)), ('eos', torch.full((2,), float('inf'))),
                   ('W', self.obj['W'].clone().requires_grad_())]
        for key, value in changes:
            with self.subTest(key=key, value=str(value)):
                self.obj = copy.deepcopy(original)
                self.obj[key] = value
                self.save()
                with self.assertRaises(pt.IntegrityError):
                    self.run_adapter()
        self.obj = copy.deepcopy(original)
        del self.obj['eos']
        self.save()
        with self.assertRaises(pt.IntegrityError):
            self.run_adapter()

    def test_identity_inventory_and_input_rejections(self):
        self.identity['query'] = 'incompatible'
        with self.assertRaises(pt.IntegrityError):
            self.run_adapter()
        self.identity['query'] = 'q'
        with self.assertRaises(pt.IntegrityError):
            pt.evaluate_synthetic(self.path, self.contract, 'row', self.identity,
                self.x, 'f'*64, shape=(2, 3))
        (self.root / 'model' / 'extra').write_bytes(b'not in inventory')
        with self.assertRaises(pt.IntegrityError):
            self.run_adapter()

    def test_no_unrestricted_fallback(self):
        with patch.object(torch, 'load', side_effect=TypeError('weights_only unsupported')) as load:
            with self.assertRaises(TypeError):
                self.run_adapter()
            self.assertEqual(load.call_count, 1)

    def test_file_mutation_during_load(self):
        real_load = torch.load
        def changed(*args, **kwargs):
            obj = real_load(*args, **kwargs)
            self.path.write_bytes(b'mutated')
            return obj
        with patch.object(torch, 'load', side_effect=changed):
            with self.assertRaises(pt.IntegrityError):
                self.run_adapter()

    def test_mutation_during_forward(self):
        real_matmul = torch.Tensor.__matmul__
        for target in ('W', 'eos', 'input', 'artifact', 'identity', 'inventory'):
            with self.subTest(target=target):
                self.setUp()
                loaded = {}
                real_load = torch.load
                def capture(*args, **kwargs):
                    obj = real_load(*args, **kwargs)
                    loaded.update(obj)
                    return obj
                def mutate(w, x):
                    out = real_matmul(w, x)
                    if target == 'W':
                        w[0, 0] += 1
                    elif target == 'eos':
                        loaded['eos'][0] += 1
                    elif target == 'input':
                        x[0] += 1
                    elif target == 'artifact':
                        self.path.write_bytes(b'changed')
                    elif target == 'identity':
                        self.identity['query'] = 'changed'
                    else:
                        (self.root / 'model' / 'weights').write_bytes(b'changed')
                    return out
                with patch.object(torch, 'load', side_effect=capture), \
                     patch.object(torch.Tensor, '__matmul__', mutate):
                    with self.assertRaises(pt.IntegrityError):
                        self.run_adapter()

    def test_synthetic_cannot_qualify_real_dimensions_or_historical_artifact(self):
        with self.assertRaises(pt.IntegrityError):
            pt.evaluate(self.path, self.contract, 'row', self.identity, self.x,
                        pt.input_hash(self.identity, self.x))
        with self.assertRaises(pt.IntegrityError):
            pt.evaluate_synthetic(self.path, self.contract, 'row', self.identity,
                self.x, pt.input_hash(self.identity, self.x), shape=(576, 384))
        self.contract['projection_sha256'] = pt.HISTORICAL_SHA256
        with self.assertRaises(pt.IntegrityError):
            self.run_adapter()


if __name__ == '__main__':
    unittest.main()
