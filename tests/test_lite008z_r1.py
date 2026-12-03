import json,unittest
from pathlib import Path
A=Path(__file__).resolve().parents[1]/'docs/memorilla-lite/audits'
class R1(unittest.TestCase):
 def load(self,n): return json.loads((A/n).read_text())
 def test_initialization_outcomes(self):
  d=self.load('LITE-008Z-R1-INITIALIZATION-COMPARISON.json');self.assertFalse(d['vjp']['zero']['gradient']['finite']);
  for n in ['native_instruct_eos','base_eos','norm_matched_random','projected_base_eos','projected_instruct_eos']: self.assertTrue(d['vjp'][n]['gradient']['finite'])
 def test_no_updates(self): self.assertEqual(self.load('LITE-008Z-R1-RESOURCE-TELEMETRY.json')['optimizer_updates'],0)
 def test_complete_multitoken_loss(self):
  d=self.load('LITE-008Z-R1-CONTINUATION-LOSS-QUALIFICATION.json');self.assertTrue(all(x['token_count']==2 for x in d['candidates'].values()));self.assertEqual(d['first_token_only'],'not_used')
 def test_json_nonfinite_representation(self):
  d=self.load('LITE-008Z-R1-FULL-DEPTH-VJP-TRACE.json');self.assertIsInstance(d['conditions']['zero']['gradient']['norm'],str)
if __name__=='__main__':unittest.main()
