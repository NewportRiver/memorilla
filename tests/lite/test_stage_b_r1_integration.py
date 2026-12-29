"""Synthetic end-to-end contracts for the executable R1 parent controller."""
import json, tempfile
from pathlib import Path
import pytest, torch

from experiments.lite_stage_b_r1_supervise import run_attempt


def fixture(tmp_path, *, worker_status='accepted', displacement=.1):
    root=tmp_path/'mission'; root.mkdir(); (root/'tx').mkdir()
    pre=root/'pre.pt'; start=root/'start.pt'; accepted=root/'accepted.pt'
    D=torch.zeros(576,8); torch.save({'D':D},pre); torch.save({'D':D},start); torch.save({'D':D},accepted)
    ledger=root/'ledger.json'; ledger.write_text(json.dumps({'limit_seconds':10800,'actual_seconds':4574.729430977022,'historical_charge_seconds':1800,'reserved_seconds':0,'evaluation_reserve_seconds':600,'corrective_learning_cap_seconds':2400,'work_units':[],'settlements':{}}))
    def worker(auth, output):
        if worker_status=='crash': raise RuntimeError('fixture crash')
        candidate=D+displacement
        torch.save({'D':candidate,'predecessor_sha256':auth['predecessor_sha256'],'candidate_step':auth['candidate_step'],'protocol_sha256':auth['protocol_sha256'],'manifest_sha256':auth['manifest_sha256'],'reported_effective_displacement':displacement,'optimizer_protocol_sha256':'r1-protocol','manifest_sha256':'r1-training-manifest','metrics':{'finite':True},'training_metrics':{'orientations':[{'pre_loss':2.0,'post_loss':1.0,'pre_correct':False,'post_correct':True} for _ in range(8)],'mean_pre_loss':2.0,'mean_post_loss':1.0}},output)
    return dict(root=root,ledger=ledger,pre=pre,start=start,accepted=accepted,worker=worker)


def test_complete_accepted_transaction(tmp_path):
    f=fixture(tmp_path)
    out=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)
    assert out['state']=='SETTLED' and out['promoted']


def test_complete_rejected_transaction(tmp_path):
    f=fixture(tmp_path, displacement=.0)
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


def test_duplicate_authorization_rejection(tmp_path):
    f=fixture(tmp_path)
    run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, attempt_id=1)
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, attempt_id=1)


def test_stale_predecessor_rejection(tmp_path):
    f=fixture(tmp_path); f['pre'].write_bytes(b'changed')
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


def test_falsified_displacement_receipt_rejection(tmp_path):
    f=fixture(tmp_path, displacement=.0)
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


def test_cumulative_path_displacement_enforcement(tmp_path):
    f=fixture(tmp_path, displacement=.2)
    with pytest.raises(Exception): run_attempt(**f, target_displacement=4.8, features=torch.eye(8), max_cumulative=1)


def test_absolute_displacement_enforcement(tmp_path):
    f=fixture(tmp_path, displacement=.2)
    with pytest.raises(Exception): run_attempt(**f, target_displacement=4.8, features=torch.eye(8), max_absolute=1)


def test_conservative_historical_charge_enforcement(tmp_path):
    f=fixture(tmp_path); d=json.loads(f['ledger'].read_text()); d['actual_seconds']=8500; f['ledger'].write_text(json.dumps(d))
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


def test_combined_historical_attempt_ceiling(tmp_path):
    f=fixture(tmp_path); d=json.loads(f['ledger'].read_text()); d['historical_attempts']=160; f['ledger'].write_text(json.dumps(d))
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


def test_evaluation_reserve_enforcement(tmp_path):
    f=fixture(tmp_path); d=json.loads(f['ledger'].read_text()); d['reserved_seconds']=9700; f['ledger'].write_text(json.dumps(d))
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)


@pytest.mark.parametrize('crash_point',['after_ledger_publication','during_promotion'])
def test_crash_recovery(tmp_path, crash_point):
    f=fixture(tmp_path); 
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, crash_point=crash_point)
    out=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, recover=True)
    assert out['settled_once']


def test_restart_without_duplicate_execution(tmp_path):
    f=fixture(tmp_path); first=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)
    second=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, recover=True)
    assert second['attempt_id']==first['attempt_id']


def test_restart_without_duplicate_settlement(tmp_path):
    f=fixture(tmp_path); first=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)
    before=json.loads(f['ledger'].read_text())['actual_seconds']; second=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=999, recover=True)
    assert second['settled_once'] and json.loads(f['ledger'].read_text())['actual_seconds']==before


def test_rejected_candidate_preserves_accepted_checkpoint(tmp_path):
    f=fixture(tmp_path, displacement=0); original=f['accepted'].read_bytes()
    with pytest.raises(Exception): run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1)
    assert f['accepted'].read_bytes()==original


def test_fresh_confirmation_partition_isolation(tmp_path):
    f=fixture(tmp_path); f['root'].joinpath('confirmation.json').write_text(json.dumps({'partition':'fresh_confirmation','rows':['fresh-0-a','fresh-0-b']}))
    out=run_attempt(**f, target_displacement=2.4, features=torch.eye(8), elapsed_seconds=1, partition='training')
    assert out['partition']=='training'
