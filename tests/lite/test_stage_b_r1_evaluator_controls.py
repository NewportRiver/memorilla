import pytest
from experiments.lite_stage_b_r1_evaluate import validate_evaluation_controls

def test_evaluator_controls_require_real_results_and_immutability():
 good={'training':{'complete_reversals':3,'pass':True,'rows':[{'margin':.1},{'margin':.2}]},'fresh_confirmation':{'complete_reversals':3,'pass':True,'rows':[{'margin':.1},{'margin':.2}]},'mandatory_controls':{'protected_holdout_accessed':False,'optimizer_state_touched':False}}
 assert validate_evaluation_controls(good,'abc','abc')
 bad=dict(good); bad['mandatory_controls']=dict(good['mandatory_controls'],optimizer_state_touched=True)
 with pytest.raises(RuntimeError): validate_evaluation_controls(bad,'abc','abc')
 with pytest.raises(RuntimeError): validate_evaluation_controls(good,'abc','def')
