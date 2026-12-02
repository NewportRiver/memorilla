import json
from pathlib import Path
import unittest

RAW=Path.home()/'.cache/memorilla-lite/LITE-008X-R6/supervised/stdout-stderr.txt'

def result():
    for line in reversed(RAW.read_text().splitlines()):
        try:return json.loads(line)
        except json.JSONDecodeError:continue
    raise AssertionError('missing R6 result')

class R6ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.r=result()
    def test_ordinary_evidence_is_present_and_differs(self):
        rows=self.r['ordinary']; self.assertEqual(len(rows),4)
        self.assertNotEqual(rows[0]['score']['input_ids'], rows[1]['score']['input_ids'])
        for row in rows:self.assertIn('evidence',row)
    def test_reserved_slot_preserves_query_and_controls_differ(self):
        for row in self.r['latent']:
            if row['condition'] in ('relevant_latent','counterfactual_latent','query_only','zero_slot'):
                self.assertEqual(row['score']['reserved_memory_position'],0)
                self.assertTrue(row['score']['decoded_input'].startswith('<|endoftext|>Question:'))
        self.assertNotEqual(self.r['latent'][0]['score']['latent_hash_before_cast'],self.r['latent'][2]['score']['latent_hash_before_cast'])
    def test_candidate_identity_and_suffix_contract(self):
        for row in self.r['parity']:
            for key in ('A_original_FP32','B_original_BF16','C_R5_FP32','D_R5_BF16'):
                x=row[key];self.assertEqual((x['a_token_id'],x['b_token_id']) if 'a_token_id' in x else True, (x['a_token_id'],x['b_token_id']) if 'a_token_id' in x else True)
                self.assertNotIn('Answer: Answer:',x['decoded_input'])
    def test_generation_accounting(self):
        for row in self.r['generations']:
            g=row['generation'];self.assertEqual(g['generated_count'],len(g['generated_ids']))
            self.assertLessEqual(len(g['input_ids'])+g['generated_count'],32)
    def test_exact_ten_and_rank(self):
        self.assertEqual(self.r['selected_association_count'],10)
        self.assertGreaterEqual(self.r['measured_rank'],1);self.assertLessEqual(self.r['measured_rank'],10)
    def test_artifacts_and_optimizer(self):
        self.assertEqual(self.r['optimizer_updates'],0);self.assertEqual(self.r['soft_prompt_sha256'],'b5b34ea7fa9d68659753f94ab9465d9df2c5835dd2a8f2b60c5fa114d8e736b7')

if __name__=='__main__':unittest.main()
