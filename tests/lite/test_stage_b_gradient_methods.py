import pytest
import torch
from experiments.lite_stage_b_gradient_methods import (mean_direction,pcgrad,norm_balanced_mean,scale_to_norm,diagnostic,effective_displacement,scale_to_effective_displacement)

def test_aligned_and_mean():
 a=torch.ones(4); b=2*a; assert torch.equal(mean_direction([a,b]),1.5*a)

def test_orthogonal_unchanged_by_pcgrad():
 a=torch.tensor([1.,0.]); b=torch.tensor([0.,1.]); assert torch.equal(pcgrad([a,b]),torch.tensor([.5,.5]))

def test_conflicting_projection():
 a=torch.tensor([1.,0.]); b=torch.tensor([-1.,1.]); got=pcgrad([a,b]); assert torch.allclose(got,torch.tensor([.25,.75]))

def test_exact_opposing_and_zero():
 a=torch.tensor([1.,0.]); z=torch.zeros(2); got=pcgrad([a,-a,z]); assert torch.isfinite(got).all(); assert torch.allclose(got,torch.zeros(2))

def test_nonfinite_rejected_and_shape_preserved():
 with pytest.raises(ValueError): mean_direction([torch.tensor([float('nan')])])
 with pytest.raises(ValueError): mean_direction([torch.ones(2),torch.ones(3)])

def test_deterministic_and_scaling():
 gs=[torch.tensor([1.,-2.]),torch.tensor([-3.,1.])]; assert torch.equal(pcgrad(gs),pcgrad(gs)); d=scale_to_norm(pcgrad(gs),2.0); assert abs(float(torch.linalg.vector_norm(d))-2)<1e-6

def test_diagnostic_counts():
 d=diagnostic(torch.tensor([1.,0.]),[torch.tensor([1.,0.]),torch.tensor([-1.,0.]),torch.tensor([0.,1.])]); assert d['improving_count']==1 and d['degrading_count']==1

def test_effective_displacement_and_scaling():
 d=torch.tensor([[3.,0.],[0.,4.]])
 u=torch.tensor([[1.,0.],[0.,2.]],dtype=torch.float32)
 assert torch.allclose(effective_displacement(d,u),torch.tensor(8.))
 scaled=scale_to_effective_displacement(d,u,2.0)
 assert torch.allclose(effective_displacement(scaled,u),torch.tensor(2.),atol=1e-6)
 assert torch.allclose(effective_displacement(scaled,u).reshape(1),torch.tensor([2.]),atol=1e-6)

def test_effective_displacement_validation_and_zero():
 d=torch.zeros((2,2)); u=torch.ones((2,2))
 assert torch.equal(scale_to_effective_displacement(d,u,1.0),d)
 with pytest.raises(ValueError): scale_to_effective_displacement(d,u,0)
 with pytest.raises(ValueError): effective_displacement(d,torch.ones((2,3)))
 with pytest.raises(ValueError): effective_displacement(torch.tensor([[float('nan'),0.]]),u)
 with pytest.raises(ValueError): scale_to_effective_displacement(torch.ones((2,2)),u,float('inf'))
