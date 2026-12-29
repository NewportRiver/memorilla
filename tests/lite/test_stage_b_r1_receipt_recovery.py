import pytest
from experiments.lite_stage_b_r1_supervise import execute_monitored_worker

def test_timeout_receipt_is_persisted_before_fail_closed(tmp_path):
 receipt=tmp_path/'timeout.json'
 with pytest.raises(RuntimeError):
  execute_monitored_worker(['/bin/sh','-c','sleep 1'],receipt_path=receipt,timeout=.01)
 assert receipt.exists()
 data=receipt.read_text()
 assert 'elapsed_seconds' in data and 'deadline_violation' in data
