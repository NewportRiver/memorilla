import json, subprocess, os
from pathlib import Path

def test_real_worker_cli_rejects_incomplete_transaction_before_decoder_load(tmp_path):
 tx={'state':'RUNNING','authorization_consumed':True}
 auth={'attempt_id':'a'}
 tp=tmp_path/'tx.json'; ap=tmp_path/'auth.json'; tp.write_text(json.dumps(tx)); ap.write_text(json.dumps(auth))
 p=subprocess.run([os.path.expanduser('~/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python'),'experiments/lite_stage_b_r1_worker.py','--checkpoint',str(tmp_path/'missing.pt'),'--output',str(tmp_path/'out.pt'),'--step','1','--target-displacement','.1','--transaction',str(tp),'--authorization',str(ap)],capture_output=True,text=True)
 assert p.returncode != 0
 assert 'incomplete' in (p.stderr+p.stdout)
 assert not (tmp_path/'out.pt').exists()
