import json,hashlib,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; AUD=ROOT/'docs/memorilla-lite/audits'
class ZArtifacts(unittest.TestCase):
 def test_gradient_gate_is_fail_closed(self):
  d=json.load(open(AUD/'LITE-008Z-NUMERICAL-GRADIENT-QUALIFICATION.json')); self.assertEqual(d['status'],'FAIL'); self.assertFalse(d['full_depth']['gradient_finite']); self.assertEqual(d['full_depth']['layers'],30)
 def test_no_learning_after_gate(self):
  d=json.load(open(AUD/'LITE-008Z-UPDATE-LEDGER.json')); self.assertEqual(d['optimizer_updates'],0)
 def test_manifest_fixed_entity(self):
  d=json.load(open(AUD/'LITE-008Z-DATASET-MANIFEST.json')); p=d['calibration_pair']; self.assertIn('Arven',p['query']); self.assertEqual(p['query_entity'],'Arven')
 def test_immutable_projection_pin(self):
  p=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'; h=hashlib.sha256(p.read_bytes()).hexdigest(); self.assertEqual(h,'1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85')
if __name__=='__main__': unittest.main()
