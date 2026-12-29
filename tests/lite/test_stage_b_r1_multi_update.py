import json, torch
from pathlib import Path
from experiments.lite_stage_b_r1_supervise import run_attempt

def fixture(tmp_path):
    root=tmp_path/'mission'; root.mkdir(); (root/'tx').mkdir(); D=torch.zeros(576,8)
    pre=root/'pre.pt'; start=root/'start.pt'; accepted=root/'accepted.pt'
    for p in (pre,start,accepted): torch.save({'D':D},p)
    ledger=root/'ledger.json'; ledger.write_text(json.dumps({'limit_seconds':10800,'actual_seconds':4574.729430977022,'historical_charge_seconds':1800,'reserved_seconds':0,'evaluation_reserve_seconds':600,'work_units':[]}))
    return {'root':root,'ledger':ledger,'pre':pre,'start':start,'accepted':accepted,'worker':lambda a,o:None}

def test_three_attempt_lineage_and_accounting(tmp_path):
    f=fixture(tmp_path)
    scale=.1/(576**.5)
    def worker(auth, output):
        d=torch.load(f['accepted'],map_location='cpu',weights_only=True)['D']
        torch.save({'D':d+scale,'predecessor_sha256':auth['predecessor_sha256'],'candidate_step':auth['candidate_step'],'protocol_sha256':'r1-protocol','optimizer_protocol_sha256':'r1-protocol','manifest_sha256':'r1-training-manifest','training_metrics':{'orientations':[{'pre_loss':2,'post_loss':1,'pre_correct':False,'post_correct':True} for _ in range(8)],'mean_pre_loss':2,'mean_post_loss':1}},output)
    f['worker']=worker
    a=run_attempt(**f,target_displacement=.1,features=torch.eye(8),elapsed_seconds=1,attempt_id=1)
    # Rejected second attempt uses a nonfinite candidate and must preserve the accepted pointer.
    def reject(auth, output):
        d=torch.load(f['accepted'],map_location='cpu',weights_only=True)['D']
        torch.save({'D':d+scale*10,'predecessor_sha256':auth['predecessor_sha256'],'candidate_step':auth['candidate_step'],'protocol_sha256':'r1-protocol','optimizer_protocol_sha256':'r1-protocol','manifest_sha256':'r1-training-manifest','training_metrics':{'orientations':[{'pre_loss':2,'post_loss':1,'pre_correct':False,'post_correct':True} for _ in range(8)],'mean_pre_loss':2,'mean_post_loss':1}},output)
    f['worker']=reject
    try: run_attempt(**f,target_displacement=.1,features=torch.eye(8),elapsed_seconds=1,attempt_id=2)
    except Exception: pass
    f['worker']=worker
    f['pre']=f['accepted']
    b=run_attempt(**f,target_displacement=.1,features=torch.eye(8),elapsed_seconds=1,attempt_id=3)
    ledger=json.loads(f['ledger'].read_text())
    assert a['promoted'] and b['promoted']
    assert len(ledger['work_units'])==3
    assert sum(u['status']=='COMPLETED' for u in ledger['work_units'])==2
    assert sum(u['status']=='REJECTED' for u in ledger['work_units'])==1
