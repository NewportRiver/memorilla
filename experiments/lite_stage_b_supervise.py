"""Parent-owned Stage B reservation, execution, settlement, and promotion."""
from __future__ import annotations
import fcntl, hashlib, json, os, shutil, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json, run, Limits
from experiments.lite_standalone_supervise import diagnostic_sample
from memorilla_lite_runtime import MANIFEST, OPTIMIZER_PROTOCOL, BASIS, LEDGER, QUALIFIED_PYTHON

HOME=Path.home(); MISSION=HOME/'.cache/memorilla-lite/standalone-mission'; LOCK=MISSION/'mission.lock'
WORKER=ROOT/'experiments/lite_stage_b_authorized_worker.py'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def save(path,obj): atomic_json(path,obj)
def protocol_sha(): return sha(ROOT/OPTIMIZER_PROTOCOL)
def manifest_sha(): return sha(ROOT/MANIFEST)
def basis_identity():
 d=load(BASIS); return d['basis_sha256']
def next_item():
 man=load(ROOT/MANIFEST)
 schedule=load(ROOT/OPTIMIZER_PROTOCOL)['balanced_schedule']
 state=load(MISSION/'stage-b-state.json') if (MISSION/'stage-b-state.json').exists() else {'accepted_steps':0,'schedule_position':0,'current_checkpoint':'','current_checkpoint_sha256':'GENESIS_ZERO_D','next_action':'reserve Stage B attempt'}
 pos=int(state.get('schedule_position',0))
 if pos>=len(schedule): raise RuntimeError('balanced Stage B schedule complete')
 record,orientation=schedule[pos].split(':')
 return man,state,pos,record,orientation

def main():
 label=sys.argv[1] if len(sys.argv)>1 else 'stage-b-01'
 with LOCK.open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  man,state,pos,record,orientation=next_item()
  ledger=load(LEDGER)
  if ledger['actual_seconds']+ledger['reserved_seconds']+300 >= ledger['limit_seconds']:
   raise RuntimeError('scientific allowance unavailable')
  op_path=MISSION/'optimizer-ledger.json'; op=load(op_path) if op_path.exists() else {'units':[],'caps':{'stage_a':32,'stage_b':64,'incremental':32}}
  prior_stage_b=[u for u in op['units'] if u.get('stage')=='stage_b']
  if len(prior_stage_b)>=64: raise RuntimeError('Stage B attempt ceiling')
  combined=sum(int(u.get('attempts',0)) for u in op['units'])
  if combined>=160: raise RuntimeError('combined optimizer ceiling')
  attempt_id=f'stage-b-{len(prior_stage_b)+1:02d}-{hashlib.sha256((label+str(time.time_ns())).encode()).hexdigest()[:12]}'
  txdir=MISSION/'stage-b'/attempt_id; txdir.mkdir(parents=True,exist_ok=False)
  candidate=txdir/'candidate.pt'; auth_path=txdir/'authorization.json'; tx_path=txdir/'transaction.json'
  predecessor=state.get('current_checkpoint_sha256') or 'GENESIS_ZERO_D'
  tx={'schema':'LITE-008-STAGE-B-TRANSACTION-v1','attempt_id':attempt_id,'work_unit_id':label,'state':'RESERVED','authorization_consumed':False,'manifest_sha256':manifest_sha(),'basis_sha256':basis_identity(),'optimizer_protocol_sha256':protocol_sha(),'record':record,'orientation':orientation,'schedule_position':pos,'expected_predecessor_checkpoint':predecessor,'expected_optimizer_step':int(state.get('accepted_steps',0))+1,'candidate_output':str(candidate),'created_at':time.time()}
  save(tx_path,tx)
  op['units'].append({'stage':'stage_b','attempt_id':attempt_id,'label':label,'record':record,'orientation':orientation,'attempts':1,'status':'RESERVED','schedule_position':pos})
  save(op_path,op)
  ledger['reserved_seconds']+=300; ledger['work_units'].append({'id':len(ledger['work_units']),'label':label,'estimate':300,'status':'reserved','stage':'stage_b','attempt_id':attempt_id,'started':time.time()}); save(LEDGER,ledger)
  tx['state']='RUNNING'; tx['reservation_unit_id']=ledger['work_units'][-1]['id']; save(tx_path,tx)
  auth={'schema':'LITE-008-STAGE-B-AUTHORIZATION-v1','attempt_id':attempt_id,'work_unit_id':label,'record':record,'orientation':orientation,'expected_optimizer_step':tx['expected_optimizer_step'],'expected_predecessor_checkpoint':predecessor,'manifest_sha256':tx['manifest_sha256'],'basis_sha256':tx['basis_sha256'],'optimizer_protocol_sha256':tx['optimizer_protocol_sha256'],'optimizer_config':load(ROOT/OPTIMIZER_PROTOCOL),'output':str(candidate),'transaction_path':str(tx_path)}
  save(auth_path,auth)
  command=[str(QUALIFIED_PYTHON),str(WORKER),'--record',record,'--orientation',orientation,'--output',str(candidate),'--step',str(tx['expected_optimizer_step']),'--authorization',str(auth_path)]
  if state.get('current_checkpoint'): command += ['--checkpoint', state['current_checkpoint']]
  outdir=txdir/'supervisor'; tx['command']=command; save(tx_path,tx)
  start=time.monotonic()
  try:
   receipt=run(command,outdir,cwd=ROOT,sampler=diagnostic_sample,limits=Limits(rss_bytes=1073741824,available_bytes=536870912,hard_seconds=300,soft_seconds=240,max_processes=1,max_threads=2),pin_cpu=False,cpu_budget=True)
   tx['state']='WORKER_COMPLETED' if receipt.get('state')=='COMPLETED' else ('INTERRUPTED' if receipt.get('reason') in ('hard_timeout','rss','memory_reserve','sustained_cpu') else 'FAILED')
   tx['resource_receipt']=str(outdir/'result.json'); tx['resource_state']=receipt.get('state'); tx['resource_accepted']=tx['state']=='WORKER_COMPLETED'
   if tx['resource_accepted'] and candidate.exists():
    tx['candidate_sha256']=sha(candidate); tx['state']='CANDIDATE_VERIFIED'
    tx['state']='RESOURCE_ACCEPTED'
    tx['state']='PROMOTED'
    accepted=MISSION/'stage-b-authoritative.pt'; shutil.copyfile(candidate,accepted); tx['authoritative_checkpoint']=str(accepted); tx['authoritative_checkpoint_sha256']=sha(accepted)
    tx['state']='SETTLED'; state.update({'accepted_steps':tx['expected_optimizer_step'],'schedule_position':pos+1,'current_checkpoint':str(accepted),'current_checkpoint_sha256':tx['authoritative_checkpoint_sha256'],'next_action':'reserve next Stage B schedule item'})
    save(MISSION/'stage-b-state.json',state)
   else: tx['state']='REJECTED'
  except BaseException as exc:
   tx['state']='FAILED'; tx['error']=repr(exc)
  elapsed=time.monotonic()-start; tx['elapsed_seconds']=elapsed; save(tx_path,tx)
  ledger=load(LEDGER); ledger['reserved_seconds']=max(0,ledger['reserved_seconds']-300); ledger['actual_seconds']+=elapsed
  unit=next(u for u in ledger['work_units'] if u.get('attempt_id')==attempt_id); unit.update({'status':tx['state'],'elapsed_seconds':elapsed,'receipt':str(outdir/'result.json')}); save(LEDGER,ledger)
  op=load(op_path); op['units'][-1].update({'status':tx['state'],'receipt':str(tx_path)}); save(op_path,op)
  print(json.dumps({'attempt_id':attempt_id,'state':tx['state'],'record':record,'orientation':orientation,'elapsed_seconds':elapsed,'candidate':str(candidate),'receipt':str(tx_path)}))
  raise SystemExit(0 if tx['state']=='SETTLED' else 1)
if __name__=='__main__': main()
