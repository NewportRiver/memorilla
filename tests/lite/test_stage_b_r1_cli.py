import json
from pathlib import Path
from experiments.lite_stage_b_r1_supervise import cli_main

def test_preflight_is_read_only_and_reports_limits(tmp_path, capsys):
 ledger=tmp_path/'ledger.json'; ledger.write_text(json.dumps({'limit_seconds':10800,'actual_seconds':10,'historical_charge_seconds':1800,'reserved_seconds':300,'evaluation_reserve_seconds':600,'r1_attempts':2}))
 rc=cli_main(['preflight','--ledger',str(ledger)])
 assert rc==0
 out=capsys.readouterr().out
 assert 'preflight' in out and '10800' in out
 assert not (tmp_path/'decoder_loaded').exists()

def test_unknown_cli_mode_rejected():
 import pytest
 with pytest.raises(SystemExit): cli_main(['bad'])
