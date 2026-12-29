import json, pytest
from experiments.lite_stage_b_r1_worker import verify_persisted_authorization

def auth(): return {'state':'RUNNING','authorization_consumed':True,'attempt_id':'a','candidate_step':1,'predecessor_sha256':'p','protocol_sha256':'q','manifest_sha256':'m','basis_sha256':'b','projection_sha256':'x','decoder_sha256':'d','target_effective_displacement':.1,'output':'/tmp/out'}

def test_worker_authorization_binds_before_loading():
 assert verify_persisted_authorization(auth(), {'attempt_id':'a','candidate_step':1,'predecessor_sha256':'p','protocol_sha256':'q','manifest_sha256':'m','basis_sha256':'b','projection_sha256':'x','decoder_sha256':'d','target_effective_displacement':.1,'output':'/tmp/out'})
@pytest.mark.parametrize('field', ['attempt_id','predecessor_sha256','protocol_sha256','manifest_sha256','basis_sha256','projection_sha256','decoder_sha256','output'])
def test_worker_authorization_mismatch_rejected(field):
 a=auth(); b={k:v for k,v in a.items() if k not in ('state','authorization_consumed')}; b[field]='bad'
 with pytest.raises(RuntimeError): verify_persisted_authorization(a,b)
