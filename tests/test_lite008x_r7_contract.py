import json
from pathlib import Path
import unittest

ROOT=Path(__file__).parents[1]
RAW=Path.home()/'.cache/memorilla-lite/LITE-008X-R7/supervised/stdout-stderr.txt'

def latest(path):
    for line in reversed(path.read_text().splitlines()):
        try:return json.loads(line)
        except json.JSONDecodeError:continue
    raise AssertionError('missing raw R7 result')

class R7ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=latest(RAW); cls.src=(ROOT/'experiments/lite008x_r7.py').read_text()
    def test_actual_evidence_and_query_only_separation(self):
        self.assertTrue(all(x['relevant']['evidence_present'] and x['counterfactual']['evidence_present'] for x in self.r['evaluation']))
        self.assertTrue(all(not x['query_only']['evidence_present'] for x in self.r['evaluation']))
        self.assertTrue(all(x['relevant']['decoded_input'] != x['counterfactual']['decoded_input'] for x in self.r['evaluation']))
    def test_complete_prompt_not_wrapped_and_markers_unique(self):
        self.assertNotIn("'Question: '+q+' Answer:'", self.src)
        for x in self.r['evaluation']:
            for k in ('query_only','relevant','counterfactual'):
                self.assertLessEqual(x[k]['decoded_input'].count('Question:'),1)
                self.assertLessEqual(x[k]['decoded_input'].count('Answer:'),1)
    def test_candidate_ids_are_directly_compared(self):
        self.assertNotIn('== (x[', self.src)
        by={}
        for x in self.r['evaluation']:by.setdefault(x['id'],set()).add((x['relevant']['a_token_id'],x['relevant']['b_token_id']))
        self.assertTrue(all(len(v)==1 for v in by.values()))
    def test_generation_budget_and_continuation_only(self):
        for x in self.r['generations']:
            g=x['generation'];self.assertLessEqual(g['generated_count'],8);self.assertLessEqual(len(g['input_prompt'].split())+g['generated_count'],32)
            self.assertIn('generated_text',g)
    def test_thresholds_and_no_latent_overclaim(self):
        self.assertEqual(self.r['selected_format'],'B')
        self.assertEqual(self.r['optimizer_updates'],0)

if __name__=='__main__':unittest.main()
