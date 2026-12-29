import json
from experiments.lite_stage_b_r1_supervise import execute_monitored_worker

def test_monitored_worker_returns_valid_receipt(tmp_path):
 out=tmp_path/'receipt.json'
 result=execute_monitored_worker(['/bin/true'], receipt_path=out, timeout=5)
 assert result['returncode']==0
 assert result['elapsed_seconds'] >= 0
 assert result['rss_bytes'] >= 0
 assert json.loads(out.read_text())['returncode']==0
