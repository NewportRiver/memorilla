"""Model-free synthetic fixtures for contrastive parent publication and authorization."""
import hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from experiments.lite_contrastive_worker import scalars,gradient
from experiments import lite_contrastive_supervise as parent
class ParentTests(unittest.TestCase):
 def exercise(self,resource='COMPLETED',accepted=True,bad_hash=False,bad_margin=False,cap=False,direction='B',qualified=True):
  with tempfile.TemporaryDirectory() as temp:
   out=Path(temp);n=out/'contrastive-v1';n.mkdir();ledger=out/'scientific.json';label='cv1-fixture'
   def put(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d))
   put(out/'optimizer-ledger.json',{'units':[{'attempts':17}]});put(out/'mission-checkpoint.json',{'optimizer_caps':{}})
   put(ledger,{'work_units':[{'label':label}]})
   for name in parent.REQUIRED:
    receipt=n/(name+'-receipt.json');put(receipt,{'state':'COMPLETED'});put(n/(name+'.json'),{'passed':qualified,'receipt':str(receipt)})
   if cap:put(n/'optimizer-ledger.json',{'caps':{'A':8,'B':24},'units':[{'direction':'B'} for _ in range(24)]})
   def mock_run(*args,**kwargs):
    payload=out/label/'payload';payload.mkdir(parents=True);ck=payload/'memory.pt';ck.write_bytes(b'synthetic checkpoint fixture, not a tensor')
    put(out/label/'result.json',{'state':resource})
    put(payload/'trials.json',[{'status':'fixture'}])
    put(payload/'output.json',{'accepted':accepted,'checkpoint':str(ck),'sha256':'bad' if bad_hash else hashlib.sha256(ck.read_bytes()).hexdigest(),'pre':{'margin':0.},'post':{'margin':-.1 if bad_margin else .2},'displacement_from_eos':.12,'functional_pass':True})
   with patch.multiple(parent,OUT=out,N=n,LEDGER=ledger),patch.object(parent.subprocess,'run',side_effect=mock_run),patch.object(sys,'argv',['parent',label,'train',direction]):
    try:parent.main()
    except (SystemExit,AssertionError,FileNotFoundError) as exc:error=exc
    else:error=None
   promoted=(n/('accepted-'+direction+'.json')).exists();historical=json.loads((out/'optimizer-ledger.json').read_text())
   self.assertEqual(historical,{'units':[{'attempts':17}]})
   return promoted,error
 def test_compliant_accepted_promoted(self):self.assertTrue(self.exercise()[0])
 def test_failed_receipt_never_promoted(self):self.assertFalse(self.exercise(resource='KILLED')[0])
 def test_failed_search_never_promoted(self):self.assertFalse(self.exercise(accepted=False)[0])
 def test_hash_mismatch_never_promoted(self):self.assertFalse(self.exercise(bad_hash=True)[0])
 def test_margin_failure_never_promoted(self):self.assertFalse(self.exercise(bad_margin=True)[0])
 def test_cap_enforced(self):self.assertFalse(self.exercise(cap=True)[0])
 def test_A_blocked_until_B_success(self):self.assertFalse(self.exercise(direction='A')[0])
 def test_qualification_required(self):self.assertFalse(self.exercise(qualified=False)[0])
 def test_authoritative_gradient_matches_synthetic_autograd(self):
  ga=torch.tensor([2.,-1.,.5]);gb=torch.tensor([-.25,3.,1.]);z=torch.tensor([.4,-.2,.7],requires_grad=True);a=z@ga;b=z@gb
  loss=torch.nn.functional.softplus(b-a);ref=torch.autograd.grad(loss,z)[0]
  self.assertTrue(torch.allclose(gradient(float(a.detach()),float(b.detach()),ga,gb,'A'),ref))
  z2=torch.tensor([.4,-.2,.7],requires_grad=True);a2=z2@ga;b2=z2@gb;loss_b=torch.nn.functional.softplus(a2-b2);ref_b=torch.autograd.grad(loss_b,z2)[0]
  self.assertTrue(torch.allclose(gradient(float(a2.detach()),float(b2.detach()),ga,gb,'B'),ref_b))
 def test_rejects_historical_nll_contamination_and_half_coefficient(self):
  ga=torch.tensor([2.,1.]);gb=torch.tensor([-.5,3.]);a,b=2.,-1.
  got=gradient(a,b,ga,gb,'A');correct=-torch.sigmoid(torch.tensor(-(a-b)))*(ga-gb)
  historical=-ga-.5*torch.sigmoid(torch.tensor(-(a-b)))*(ga-gb)
  self.assertTrue(torch.allclose(got,correct));self.assertFalse(torch.allclose(got,historical))
 def test_orientation_and_shared_token_cancellation(self):
  ga=torch.tensor([4.,2.]);gb=torch.tensor([4.,-1.]);a,b=-3.,-5.
  self.assertTrue(torch.allclose(gradient(a,b,ga,gb,'A'),-torch.sigmoid(torch.tensor(-(a-b)))*(ga-gb)))
  self.assertTrue(torch.allclose(gradient(a,b,ga,gb,'B'),-torch.sigmoid(torch.tensor(-(b-a)))*(gb-ga)))
  self.assertEqual(float((ga-gb)[0]),0.)

if __name__=='__main__':unittest.main()
