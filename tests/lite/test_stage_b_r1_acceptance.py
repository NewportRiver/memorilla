import pytest
from experiments.lite_stage_b_r1_supervise import validate_training_acceptance

BASE={'orientations':[{'pre_loss':2.0,'post_loss':1.5,'pre_correct':False,'post_correct':True} for _ in range(8)],'mean_pre_loss':2.0,'mean_post_loss':1.5}

def test_training_acceptance_requires_all_eight_and_improvement(): assert validate_training_acceptance(BASE)
@pytest.mark.parametrize('mut', [
 lambda x: {**x,'orientations':x['orientations'][:7]},
 lambda x: {**x,'mean_post_loss':2.1},
 lambda x: {**x,'orientations':[{'pre_loss':2,'post_loss':3,'pre_correct':False,'post_correct':True} for _ in range(8)]},
 lambda x: {**x,'orientations':[{'pre_loss':2,'post_loss':1.5,'pre_correct':True,'post_correct':False}]+x['orientations'][1:]},
 lambda x: {**x,'orientations':[{'pre_loss':float('nan'),'post_loss':1.5,'pre_correct':False,'post_correct':True}]+x['orientations'][1:]},
])
def test_training_acceptance_rejects_mandatory_failures(mut):
 with pytest.raises(RuntimeError): validate_training_acceptance(mut(BASE))

def test_individual_degradation_tolerance():
 x={**BASE,'orientations':[{'pre_loss':1,'post_loss':1.03,'pre_correct':False,'post_correct':True} for _ in range(8)]}
 assert validate_training_acceptance(x, tolerance=.05)
 with pytest.raises(RuntimeError): validate_training_acceptance(x, tolerance=.01)
