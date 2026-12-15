import pytest
import torch
from experiments.lite_stage_b_worker import parameter_gradient,latent_slot,zero_D,checkpoint_payload,verify_checkpoint,atomic_torch,authorize_training_record
from experiments.lite_stage_b_authorized_worker import contrastive,contrastive_from_scores

def test_contrastive_only_contract():
 loss, coeff=contrastive_from_scores(-20.078943252563477,-19.244903564453125)
 assert abs(loss-1.1947106)<1e-5
 assert coeff<0
 assert abs(loss-(-(-20.078943252563477)))>1.0

def test_gradient_outer_product():
 g=torch.arange(576,dtype=torch.float32); Q=torch.arange(384*8,dtype=torch.float32).reshape(384,8); x=torch.arange(384,dtype=torch.float32)
 got=parameter_gradient(g,Q,x); assert got.shape==(576,8); assert torch.equal(got,torch.outer(g,Q.T@x))

def test_zero_d_and_shapes():
 D=zero_D(); assert D.shape==(576,8) and torch.count_nonzero(D)==0
 z=latent_slot(torch.zeros(576),torch.zeros(576,384),torch.zeros(384,8),torch.ones(384),D); assert z.shape==(576,)

def test_training_authorization_rejects_dev():
 with pytest.raises(PermissionError): authorize_training_record({'partition':'independent_development'},'independent_development')

def test_checkpoint_roundtrip_and_provenance(tmp_path):
 p=tmp_path/'d.pt'; payload=checkpoint_payload(zero_D(),{},0,'m','b',{}, {}, {}, 'root','r',0); atomic_torch(p,payload); assert verify_checkpoint(p,'m','b')['optimizer_step']==0
 with pytest.raises(ValueError): verify_checkpoint(p,'wrong','b')

def test_nonfinite_gradient_rejected():
 with pytest.raises(ValueError): parameter_gradient(torch.full((576,),float('nan')),torch.zeros(384,8),torch.ones(384))
