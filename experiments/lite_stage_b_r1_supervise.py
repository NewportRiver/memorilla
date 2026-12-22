"""R1 parent transaction primitives and bounded candidate launcher.

All transitions are atomically persisted; candidate promotion is separate from worker output.
"""
from __future__ import annotations
import hashlib, json, os, time, uuid
from pathlib import Path

def sha256_path(path):
 h=hashlib.sha256();
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def atomic_json(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); os.replace(tmp,path)

def transition(tx_path,state,**updates):
 tx=json.loads(Path(tx_path).read_text()); allowed={'RESERVED':['AUTHORIZED','FAILED','INTERRUPTED'],'AUTHORIZED':['RUNNING','FAILED','INTERRUPTED'],'RUNNING':['WORKER_COMPLETED','FAILED','INTERRUPTED'],'WORKER_COMPLETED':['RESOURCE_ACCEPTED','REJECTED','FAILED'],'RESOURCE_ACCEPTED':['CANDIDATE_VERIFIED','REJECTED','FAILED'],'CANDIDATE_VERIFIED':['PROMOTED','REJECTED','FAILED'],'PROMOTED':['SETTLED','FAILED'],'SETTLED':[],'REJECTED':[],'FAILED':[],'INTERRUPTED':[]}
 if state not in allowed.get(tx['state'],[]): raise RuntimeError(f'invalid transition {tx["state"]}->{state}')
 tx.update(updates); tx['state']=state; tx.setdefault('history',[]).append({'state':state,'time':time.time()}); atomic_json(tx_path,tx); return tx

def new_transaction(root,predecessor,protocol_sha,manifest_sha,reservation_id,attempt):
 aid=f'r1-{attempt}-{uuid.uuid4().hex[:12]}'; p=Path(root)/f'{aid}.json'; tx={'schema':'LITE-008-STAGE-B-R1-TX-v1','attempt_id':aid,'attempt':attempt,'state':'RESERVED','predecessor_sha256':predecessor,'protocol_sha256':protocol_sha,'manifest_sha256':manifest_sha,'reservation_id':reservation_id,'authorization_consumed':False,'history':[{'state':'RESERVED','time':time.time()}]}; atomic_json(p,tx); return p

def validate_candidate(candidate,tx_path,expected_step,target,max_cumulative=4.0):
 import torch
 tx=json.loads(Path(tx_path).read_text()); p=torch.load(candidate,map_location='cpu',weights_only=True)
 if tx['state']!='WORKER_COMPLETED': raise RuntimeError('candidate transaction state invalid')
 if p.get('predecessor_sha256')!=tx['predecessor_sha256']: raise RuntimeError('stale predecessor')
 if p.get('candidate_step')!=expected_step: raise RuntimeError('step identity mismatch')
 D=p.get('D');
 if D is None or tuple(D.shape)!=(576,8) or D.dtype!=torch.float32 or not torch.isfinite(D).all(): raise RuntimeError('candidate tensor invalid')
 if abs(float(p.get('actual_effective_displacement',-1))-target)>1e-4: raise RuntimeError('effective displacement mismatch')
 return True
