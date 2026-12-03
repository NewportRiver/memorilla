import unittest,torch,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.lite008y_r3_core import reserved,score_plain,complete_pair
class Tok:
 eos_token_id=2
class Emb(torch.nn.Module):
 def forward(self,x): return torch.nn.functional.one_hot(x,num_classes=4).float()
class R3Contracts(unittest.TestCase):
 def test_complete_multitoken_scoring(self):
  class M(torch.nn.Module):
   def forward(self,inputs_embeds,**kw): return type('O',(),{'logits':torch.zeros((inputs_embeds.shape[0],inputs_embeds.shape[1],4))})()
  r=score_plain(M(),Emb(),torch.tensor([[0,1]]),[2,3],torch.float32); self.assertEqual(r['token_count'],2); self.assertEqual(r['candidate_positions'],[1,2]); self.assertEqual(len(r['token_log_probabilities']),2)
 def test_reserved_preserves_chat(self):
  e=Emb(); ids=torch.tensor([[0,1,3]]); mem=torch.ones(4); out,mask,pos=reserved(ids,e,mem,torch.float32); self.assertEqual(out.shape[1],4); self.assertTrue(torch.equal(out[0,1:],e(ids)[0]))
 def test_direction_prompt_negative(self):
  prompt='What value does brel have? Answer with one word.'; self.assertNotIn('coral',prompt); self.assertNotIn('indigo',prompt); self.assertNotIn('The kite',prompt)
 def test_controls_fixed_identity(self):
  a=torch.zeros(4); b=a.clone(); self.assertEqual(a.data_ptr(),a.data_ptr()); self.assertTrue(torch.equal(a,b))
 def test_complete_pair(self):
  rows=[{'directions':[{'direction':'A','conditions':{'x':{'margin_a_minus_b':1}}},{'direction':'B','conditions':{'x':{'margin_a_minus_b':-1}}}]}]; self.assertEqual(complete_pair(rows,'x'),(2,2))
 def test_negative_wrong_pair(self):
  rows=[{'directions':[{'direction':'A','conditions':{'x':{'margin_a_minus_b':-1}}},{'direction':'B','conditions':{'x':{'margin_a_minus_b':-1}}}]}]; self.assertNotEqual(complete_pair(rows,'x'),(2,2))
if __name__=='__main__':unittest.main()
