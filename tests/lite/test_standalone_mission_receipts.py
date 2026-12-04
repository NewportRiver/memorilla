"""Stdlib regression: receipts cannot override observed thread violations."""
import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.lite008x_r2_supervisor import atomic_json

def qualifies(receipt,observed_threads=1):
    return receipt['state']=='COMPLETED' and receipt['returncode']==0 and observed_threads<=receipt['limits']['max_threads'] and not receipt.get('live_group_survivors')

class ReceiptTests(unittest.TestCase):
    def test_sampled_completion_does_not_override_observation(self):
        r={'state':'COMPLETED','returncode':0,'limits':{'max_threads':1},'live_group_survivors':[]}
        self.assertTrue(qualifies(r));self.assertFalse(qualifies(r,2))
    def test_terminated_zero_exit_is_not_pass(self):
        r={'state':'TERMINATED_RESOURCE_LIMIT','returncode':0,'limits':{'max_threads':1}}
        self.assertFalse(qualifies(r))
    def test_revised_policy_accepts_two_but_rejects_three(self):
        r={'state':'COMPLETED','returncode':0,'limits':{'max_threads':2},'live_group_survivors':[]}
        self.assertTrue(qualifies(r,2));self.assertFalse(qualifies(r,3))
    def test_survivor_invalidates_receipt(self):
        r={'state':'COMPLETED','returncode':0,'limits':{'max_threads':2},'live_group_survivors':[999]}
        self.assertFalse(qualifies(r,2))
    def test_atomic_interruption_preserves_previous_generation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.json';atomic_json(p,{'generation':1})
            def interrupt():raise RuntimeError('simulated interruption')
            with self.assertRaises(RuntimeError):atomic_json(p,{'generation':2},before_replace=interrupt)
            self.assertEqual(json.loads(p.read_text()),{'generation':1})
            self.assertEqual(list(Path(d).iterdir()),[p])
if __name__=='__main__':unittest.main()
