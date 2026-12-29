import pytest
from experiments.lite_stage_b_r1_supervise import validate_resource_receipt

BASE={'rss_bytes':100,'available_memory_bytes':700*1024*1024,'numerical_intra_threads':1,'numerical_inter_threads':1,'os_threads':2,'rolling_cpu_cores':1.0,'wall_seconds':10,'returncode':0,'elapsed_seconds':10}

def test_valid_resource_receipt(): assert validate_resource_receipt(BASE)
@pytest.mark.parametrize('key,value', [('rss_bytes',2**30+1),('available_memory_bytes',511*1024*1024),('numerical_intra_threads',2),('numerical_inter_threads',2),('os_threads',3),('rolling_cpu_cores',1.06),('wall_seconds',301)])
def test_invalid_resource_receipt(key,value):
 r=dict(BASE); r[key]=value
 with pytest.raises(RuntimeError): validate_resource_receipt(r)

def test_missing_resource_receipt_field():
 r=dict(BASE); del r['rss_bytes']
 with pytest.raises(RuntimeError): validate_resource_receipt(r)
