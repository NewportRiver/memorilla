import json
from pathlib import Path
import unittest
ROOT=Path(__file__).parents[1]
AUD=ROOT/'docs/memorilla-lite/audits'
class YContractTests(unittest.TestCase):
 def test_manifest_is_frozen_and_entities_are_query_distinct(self):
  d=json.load(open(AUD/'LITE-008Y-DATASET-MANIFEST.json'));self.assertEqual(len(d['calibration']),4);self.assertEqual(len(d['evaluation']),8);self.assertTrue(d['protected_holdout_accessed'] is False)
  self.assertEqual(len({x['entity'] for x in d['evaluation']}),8)
 def test_prompt_contract_uses_official_template(self):
  s=(ROOT/'experiments/lite008y_textual.py').read_text();self.assertIn('apply_chat_template',s);self.assertNotIn('im_start',s);self.assertIn('add_generation_prompt=True',s)
 def test_deferred_latent_gate_is_explicit(self):
  for n in ['LITE-008Y-EXTERNAL-INJECTION-RESULTS.json','LITE-008Y-FROZEN-PROJECTION-COMPATIBILITY.json']:
   self.assertEqual(json.load(open(AUD/n))['status'],'DEFERRED')
 def test_textual_thresholds_not_weakened(self):
  r=json.load(open(AUD/'LITE-008Y-TEXTUAL-COMPETENCE-RESULTS.json'));self.assertEqual(r['complete_generation_reversals'],0);self.assertEqual(r['thresholds']['generation'],6)
 def test_r1_audits_and_budget(self):
  r=json.load(open(AUD/'LITE-008Y-R1-RETROSPECTIVE-GENERATION-AUDIT.json'));self.assertEqual(r['status'],'COMPLETE_NO_INFERENCE');self.assertEqual(r['records_count'],80)
  n=json.load(open(AUD/'LITE-008Y-R1-NATURAL-RELATIONSHIPS.json'));self.assertEqual(len(n['rows']),4)
  b=json.load(open(Path.home()/'.cache/memorilla-lite/LITE-008Y-R1/cumulative-budget.json'));self.assertLessEqual(b['actual_seconds']+b['reserved_seconds'],1800)
if __name__=='__main__':unittest.main()
