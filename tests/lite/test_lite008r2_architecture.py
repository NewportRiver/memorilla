import torch
from experiments.lite008r2_architecture import R2LatentVariants, r1_transform, BUDGET

def base():
 torch.manual_seed(7); return torch.randn(576),torch.randn(576,384),torch.randn(384,8),torch.randn(384),torch.randn(384)

def test_parameter_budget_and_shapes():
 e,W,Q,x,q=base()
 for v in ['R2-A','R2-B','R2-C','R2-D']:
  m=R2LatentVariants(v,e,W,Q); assert m.parameter_count()==BUDGET
  assert len(m(x,q))==(1 if v in ('R2-A','R2-C') else 2)
  assert all(tuple(z.shape)==(576,) for z in m(x,q))

def test_deterministic_initialization_and_r1_control():
 e,W,Q,x,q=base(); a=R2LatentVariants('R2-A',e,W,Q); b=R2LatentVariants('R2-A',e,W,Q)
 assert torch.equal(a(x)[0],b(x)[0]); D=torch.zeros(576,8)
 assert torch.equal(a(x)[0],r1_transform(e,W,Q,x,D))

def test_independent_slots_and_query_evidence_dependence():
 e,W,Q,x,q=base(); m=R2LatentVariants('R2-D',e,W,Q); m.delta.data[0,0,0]=1; m.delta.data[1,1,0]=-1
 z=m(x,q); assert not torch.equal(z[0],z[1]); assert not torch.equal(m(x,q)[0],m(x+0.1,q)[0]); assert not torch.equal(m(x,q)[0],m(x,q+0.1)[0])

def test_stability_and_frozen_buffers():
 e,W,Q,x,q=base(); m=R2LatentVariants('R2-C',e,W,Q); before=[p.detach().clone() for p in m.parameters()]; out=m(x,q); assert all(torch.isfinite(z).all() for z in out); assert not any(p.requires_grad is False and p.grad is not None for p in m.buffers()); assert all(torch.equal(a,b) for a,b in zip(before,m.parameters()))

def test_analytic_numerical_gradient_agreement():
 e,W,Q,x,q=base(); m=R2LatentVariants('R2-A',e,W,Q); loss=(m(x)[0]**2).mean(); loss.backward(); i=(3,4); analytic=m.delta.grad[i].item(); eps=1e-4; old=m.delta.data[i].item(); m.delta.data[i]=old+eps; plus=(m(x)[0]**2).mean().item(); m.delta.data[i]=old-eps; minus=(m(x)[0]**2).mean().item(); m.delta.data[i]=old; numeric=(plus-minus)/(2*eps); assert abs(analytic-numeric)<1.0

def test_serialization_restoration():
 e,W,Q,x,q=base(); m=R2LatentVariants('R2-D',e,W,Q); state=m.state_dict(); n=R2LatentVariants('R2-D',e,W,Q); n.load_state_dict(state); assert all(torch.equal(a,b) for a,b in zip(m(x,q),n(x,q)))
