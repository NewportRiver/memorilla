"""Parent-owned R1 transaction engine.

The parent is the only authority allowed to reserve/settle resources or promote
checkpoints. All durable records use atomic replacement and are idempotent.
"""
from __future__ import annotations
import hashlib, json, os, time, uuid
from pathlib import Path

STATES={'RESERVED':{'AUTHORIZED','FAILED','INTERRUPTED'},'AUTHORIZED':{'RUNNING','FAILED','INTERRUPTED'},'RUNNING':{'WORKER_COMPLETED','FAILED','INTERRUPTED'},'WORKER_COMPLETED':{'RESOURCE_ACCEPTED','REJECTED','FAILED'},'RESOURCE_ACCEPTED':{'CANDIDATE_VERIFIED','REJECTED','FAILED'},'CANDIDATE_VERIFIED':{'PROMOTED','REJECTED','FAILED'},'PROMOTED':{'SETTLED','FAILED'},'SETTLED':set(),'REJECTED':set(),'FAILED':set(),'INTERRUPTED':set()}

def sha256_path(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''): h.update(block)
 return h.hexdigest()

def atomic_json(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); os.replace(tmp,path)

def transition(tx_path,state,**updates):
 tx=json.loads(Path(tx_path).read_text())
 if tx.get('state')==state: return tx
 if state not in STATES.get(tx.get('state'),set()): raise RuntimeError(f'invalid transition {tx.get("state")}->{state}')
 tx.update(updates); tx['state']=state; tx.setdefault('history',[]).append({'state':state,'time':time.time()}); atomic_json(tx_path,tx); return tx

def new_transaction(root,predecessor,protocol_sha,manifest_sha,reservation_id,attempt):
 aid=f'r1-{attempt}-{uuid.uuid4().hex[:12]}'; p=Path(root)/f'{aid}.json'
 tx={'schema':'LITE-008-STAGE-B-R1-TX-v2','attempt_id':aid,'attempt':int(attempt),'state':'RESERVED','predecessor_sha256':predecessor,'protocol_sha256':protocol_sha,'manifest_sha256':manifest_sha,'reservation_id':reservation_id,'authorization_consumed':False,'settled':False,'history':[{'state':'RESERVED','time':time.time()}]}
 atomic_json(p,tx); return p

def authorize(tx_path, *, step, output, record, orientation):
 tx=json.loads(Path(tx_path).read_text())
 if tx['state']!='RESERVED': raise RuntimeError('authorization requires RESERVED transaction')
 auth={'schema':'LITE-008-STAGE-B-R1-AUTH-v1','attempt_id':tx['attempt_id'],'expected_step':int(step),'predecessor_sha256':tx['predecessor_sha256'],'protocol_sha256':tx['protocol_sha256'],'manifest_sha256':tx['manifest_sha256'],'output':str(Path(output).resolve()),'record':record,'orientation':orientation,'issued_at':time.time()}
 atomic_json(Path(tx_path).with_suffix('.authorization.json'),auth); transition(tx_path,'AUTHORIZED',authorization_path=str(Path(tx_path).with_suffix('.authorization.json'))); return auth

def consume_authorization(tx_path,auth):
 tx=json.loads(Path(tx_path).read_text())
 if tx['state']!='AUTHORIZED' or tx.get('authorization_consumed'): raise RuntimeError('authorization unavailable or already consumed')
 if auth['attempt_id']!=tx['attempt_id'] or auth['predecessor_sha256']!=tx['predecessor_sha256']: raise RuntimeError('authorization binding mismatch')
 transition(tx_path,'RUNNING',authorization_consumed=True); return json.loads(Path(tx_path).read_text())

def validate_candidate(candidate,tx_path,expected_step,target,max_cumulative=4.0):
 import torch
 tx=json.loads(Path(tx_path).read_text()); p=torch.load(candidate,map_location='cpu',weights_only=True)
 if tx['state']!='WORKER_COMPLETED': raise RuntimeError('candidate transaction state invalid')
 if p.get('predecessor_sha256')!=tx['predecessor_sha256'] or p.get('candidate_step')!=expected_step: raise RuntimeError('candidate identity mismatch')
 D=p.get('D')
 if D is None or tuple(D.shape)!=(576,8) or D.dtype!=torch.float32 or not torch.isfinite(D).all(): raise RuntimeError('candidate tensor invalid')
 if abs(float(p.get('actual_effective_displacement',-1))-target)>1e-4: raise RuntimeError('effective displacement mismatch')
 if float(p.get('actual_effective_displacement'))>max_cumulative: raise RuntimeError('cumulative displacement exceeded')
 return True

def promote_checkpoint(candidate, destination, *, expected_predecessor, expected_step):
 import torch
 candidate=Path(candidate); destination=Path(destination)
 p=torch.load(candidate,map_location='cpu',weights_only=True)
 if p.get('predecessor_sha256')!=expected_predecessor or p.get('candidate_step')!=expected_step: raise RuntimeError('promotion identity mismatch')
 state={k:v for k,v in p.items() if k in ('D','optimizer_step','schedule_position','schema')}; state.update({'schema':'LITE-008-STAGE-B-R1-CHECKPOINT-v1','predecessor_sha256':expected_predecessor,'optimizer_updates':0})
 tmp=destination.with_name(destination.name+'.tmp'); torch.save(state,tmp); os.replace(tmp,destination); return sha256_path(destination)

def settle_once(ledger_path, tx_path, *, elapsed, status):
 ledger_path=Path(ledger_path); tx_path=Path(tx_path); tx=json.loads(tx_path.read_text())
 if tx.get('settled'): return json.loads(ledger_path.read_text())
 ledger=json.loads(ledger_path.read_text()); rid=tx.get('reservation_id'); units=[u for u in ledger.get('work_units',[]) if u.get('reservation_id')==rid or u.get('attempt_id')==tx.get('attempt_id')]
 if units:
  for u in units: u.update({'status':status,'elapsed_seconds':elapsed,'settled_by':'r1-parent'})
  ledger['reserved_seconds']=max(0.0,float(ledger.get('reserved_seconds',0))-float(units[0].get('estimate',300)))
  ledger['actual_seconds']=float(ledger.get('actual_seconds',0))+float(elapsed)
 atomic_json(ledger_path,ledger); tx['settled']=True; tx['settled_at']=time.time(); atomic_json(tx_path,tx); return ledger
