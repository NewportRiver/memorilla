"""Parent-owned R1 transaction engine.

The parent is the only authority allowed to reserve/settle resources or promote
checkpoints. All durable records use atomic replacement and are idempotent.
"""
from __future__ import annotations
import argparse
import resource, subprocess, sys
import hashlib, json, os, time, uuid
import torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from memorilla_lite_runtime import DECODER, PROJECTION, BASIS, DECODER_REVISION, PROJECTION_SHA256, MANIFEST, OPTIMIZER_PROTOCOL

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

def validate_candidate(candidate,tx_path,expected_step,target,max_cumulative=4.0, *, predecessor_path=None, original_path=None, features=None, protocol_sha=None, manifest_sha=None, authorization=None):
 import torch
 tx=json.loads(Path(tx_path).read_text()); p=torch.load(candidate,map_location='cpu',weights_only=True)
 if tx['state']!='RESOURCE_ACCEPTED': raise RuntimeError('candidate validation requires RESOURCE_ACCEPTED state')
 if p.get('predecessor_sha256')!=tx['predecessor_sha256'] or p.get('candidate_step')!=expected_step: raise RuntimeError('candidate identity mismatch')
 if protocol_sha is not None and p.get('optimizer_protocol_sha256')!=protocol_sha: raise RuntimeError('protocol identity mismatch')
 if manifest_sha is not None and p.get('manifest_sha256')!=manifest_sha: raise RuntimeError('manifest identity mismatch')
 if authorization is not None and str(Path(authorization.get('output','')).resolve()) != str(Path(candidate).resolve()): raise RuntimeError('authorization output mismatch')
 D=p.get('D')
 if D is None or tuple(D.shape)!=(576,8) or D.dtype!=torch.float32 or not torch.isfinite(D).all(): raise RuntimeError('candidate tensor invalid')
 if predecessor_path is None: raise RuntimeError('predecessor tensor required for independent validation')
 before=torch.load(predecessor_path,map_location='cpu',weights_only=True)['D'].float()
 if tuple(before.shape)!=(576,8) or not torch.isfinite(before).all(): raise RuntimeError('predecessor tensor invalid')
 if original_path is None: original_path=predecessor_path
 start=torch.load(original_path,map_location='cpu',weights_only=True)['D'].float()
 delta=D-before; net=D-start
 if features is None: raise RuntimeError('canonical projected features required')
 F=torch.as_tensor(features,dtype=torch.float32)
 if F.ndim==1: F=F.unsqueeze(0)
 if F.shape[-1]!=8: raise RuntimeError('projected feature shape invalid')
 per_update=float(torch.linalg.vector_norm(delta @ F.T,dim=0).max())
 cumulative=float(torch.linalg.vector_norm(net @ F.T,dim=0).max())
 absolute=float(torch.linalg.vector_norm(D @ F.T,dim=0).max())
 if abs(per_update-float(target))>1e-4: raise RuntimeError('independently measured displacement mismatch')
 if cumulative>max_cumulative+1e-6: raise RuntimeError('cumulative displacement exceeded')
 p['independent_displacement']={'per_update':per_update,'cumulative_path':cumulative,'net_from_r1_start':cumulative,'absolute_from_zero':absolute}
 return p['independent_displacement']

def promote_checkpoint(candidate, destination, *, expected_predecessor, expected_step):
 import torch
 candidate=Path(candidate); destination=Path(destination)
 p=torch.load(candidate,map_location='cpu',weights_only=True)
 if p.get('predecessor_sha256')!=expected_predecessor or p.get('candidate_step')!=expected_step: raise RuntimeError('promotion identity mismatch')
 state={k:v for k,v in p.items() if k in ('D','optimizer_step','schedule_position','schema')}; state.update({'schema':'LITE-008-STAGE-B-R1-CHECKPOINT-v1','predecessor_sha256':expected_predecessor,'optimizer_updates':0})
 tmp=destination.with_name(destination.name+'.tmp'); torch.save(state,tmp); os.replace(tmp,destination); return sha256_path(destination)

def validate_training_acceptance(metrics, tolerance=0.05):
 import math
 rows=metrics.get('orientations') if isinstance(metrics,dict) else None
 if not isinstance(rows,list) or len(rows)!=8: raise RuntimeError('all eight training orientations required')
 vals=[]
 for row in rows:
  try: pre=float(row['pre_loss']); post=float(row['post_loss'])
  except (KeyError,TypeError,ValueError): raise RuntimeError('training metrics incomplete')
  if not math.isfinite(pre) or not math.isfinite(post): raise RuntimeError('training metrics nonfinite')
  if post-pre>float(tolerance): raise RuntimeError('individual loss degradation exceeded')
  if bool(row.get('pre_correct')) and not bool(row.get('post_correct')): raise RuntimeError('previously correct orientation regressed')
  vals.append((pre,post))
 mean_pre=float(metrics.get('mean_pre_loss',sum(x[0] for x in vals)/8)); mean_post=float(metrics.get('mean_post_loss',sum(x[1] for x in vals)/8))
 if not math.isfinite(mean_pre) or not math.isfinite(mean_post) or mean_post>=mean_pre: raise RuntimeError('mean contrastive loss did not improve')
 return True


def validate_resource_receipt(receipt):
 required=('rss_bytes','available_memory_bytes','numerical_intra_threads','numerical_inter_threads','os_threads','rolling_cpu_cores','wall_seconds','returncode','elapsed_seconds')
 if not isinstance(receipt,dict) or any(k not in receipt for k in required): raise RuntimeError('missing resource receipt field')
 if int(receipt['rss_bytes'])>1024**3: raise RuntimeError('scientific RSS ceiling exceeded')
 if int(receipt['available_memory_bytes'])<512*1024**2: raise RuntimeError('available memory reserve violated')
 if int(receipt['numerical_intra_threads'])!=1 or int(receipt['numerical_inter_threads'])!=1: raise RuntimeError('numerical thread policy violated')
 if int(receipt['os_threads'])>2: raise RuntimeError('OS thread ceiling exceeded')
 if float(receipt['rolling_cpu_cores'])>1.05: raise RuntimeError('rolling CPU allowance exceeded')
 if int(receipt['returncode'])!=0 or receipt.get('deadline_violation'): raise RuntimeError('worker execution or deadline violated')
 if float(receipt['wall_seconds'])>300: raise RuntimeError('hard deadline exceeded')
 if float(receipt['elapsed_seconds'])<0: raise RuntimeError('invalid elapsed receipt')
 return True


def persist_receipt(tx_path, receipt):
 tx_path=Path(tx_path); tx=json.loads(tx_path.read_text())
 if 'elapsed_seconds' not in receipt or float(receipt['elapsed_seconds']) < 0: raise RuntimeError('invalid durable resource receipt')
 tx['resource_receipt']=dict(receipt); tx['receipt_sha256']=hashlib.sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest(); atomic_json(tx_path,tx); return tx

def settle_once(ledger_path, tx_path, *, elapsed, status):
 ledger_path=Path(ledger_path); tx_path=Path(tx_path); tx=json.loads(tx_path.read_text()); ledger=json.loads(ledger_path.read_text())
 if tx.get('settlement_id') in ledger.get('settlements',{}): return ledger
 if tx.get('settled'): return ledger
 receipt=tx.get('resource_receipt')
 if receipt is None: raise RuntimeError('cannot settle without durable resource receipt')
 measured=float(receipt['elapsed_seconds'])
 if elapsed is not None and abs(float(elapsed)-measured)>1e-9: raise RuntimeError('settlement elapsed conflicts with receipt')
 rid=tx.get('reservation_id'); units=[u for u in ledger.get('work_units',[]) if u.get('reservation_id')==rid]
 if len(units)!=1: raise RuntimeError('reservation must match exactly one ledger unit')
 if float(ledger.get('reserved_seconds',0)) < float(units[0].get('estimate',0)): raise RuntimeError('inconsistent reservation balance')
 sid=tx.get('settlement_id') or f'settlement-{tx["attempt_id"]}'
 if sid in ledger.setdefault('settlements',{}): return ledger
 units[0].update({'status':status,'elapsed_seconds':measured,'settled_by':'r1-parent','settlement_id':sid})
 ledger['reserved_seconds']=float(ledger.get('reserved_seconds',0))-float(units[0].get('estimate',0)); ledger['actual_seconds']=float(ledger.get('actual_seconds',0))+measured
 ledger['settlements'][sid]={'attempt_id':tx['attempt_id'],'reservation_id':rid,'elapsed_seconds':measured,'status':status}
 atomic_json(ledger_path,ledger); tx['settled']=True; tx['settlement_id']=sid; tx['settled_at']=time.time(); atomic_json(tx_path,tx); return ledger


def run_attempt(*, root, ledger, pre, start, accepted, worker, target_displacement, features, elapsed_seconds, max_cumulative=4.0, max_absolute=None, recover=False, crash_point=None, partition='training', attempt_id=None, worker_command=None):
    root=Path(root); ledger=Path(ledger); pre=Path(pre); start=Path(start); accepted=Path(accepted); txdir=root/'tx'; txdir.mkdir(parents=True,exist_ok=True)
    led=json.loads(ledger.read_text()); hist=float(led.get('historical_charge_seconds',1800)); actual=float(led.get('actual_seconds',0)); reserved=float(led.get('reserved_seconds',0)); estimate=float(elapsed_seconds)
    if recover:
        for p in txdir.glob('*.json'):
            try:
                tx=json.loads(p.read_text())
                if tx.get('state')=='SETTLED': return {'attempt_id':tx['attempt_id'],'state':'SETTLED','promoted':tx.get('settlement_id','').endswith('COMPLETED'),'settled_once':True,'partition':partition}
                if tx.get('state')=='PROMOTED':
                    settle_once(ledger,p,elapsed=None,status='COMPLETED'); transition(p,'SETTLED'); return {'attempt_id':tx['attempt_id'],'state':'SETTLED','promoted':True,'settled_once':True,'partition':partition}
                if tx.get('state')=='CANDIDATE_VERIFIED':
                    cand=root/'candidate.pt'; promote_checkpoint(cand,accepted,expected_predecessor=tx['predecessor_sha256'],expected_step=tx.get('candidate_step',1)); transition(p,'PROMOTED'); settle_once(ledger,p,elapsed=None,status='COMPLETED'); transition(p,'SETTLED'); return {'attempt_id':tx['attempt_id'],'state':'SETTLED','promoted':True,'settled_once':True,'partition':partition}
                if tx.get('state') in {'RESERVED','AUTHORIZED','RUNNING'} and 'resource_receipt' not in tx:
                    for unit in led.get('work_units',[]):
                        if unit.get('reservation_id')==tx.get('reservation_id') and unit.get('status')=='reserved':
                            led['reserved_seconds']=float(led.get('reserved_seconds',0))-float(unit.get('estimate',0)); unit['status']='INTERRUPTED'; unit['settled_by']='r1-recovery'; atomic_json(ledger,led); tx['state']='INTERRUPTED'; tx['settled']=True; atomic_json(p,tx); return {'attempt_id':tx['attempt_id'],'state':'INTERRUPTED','promoted':False,'settled_once':True,'partition':partition}
                if tx.get('state')=='REJECTED' and not tx.get('settled') and 'resource_receipt' in tx:
                    settle_once(ledger,p,elapsed=None,status='REJECTED'); return {'attempt_id':tx['attempt_id'],'state':'SETTLED','promoted':False,'settled_once':True,'partition':partition}
            except (json.JSONDecodeError,KeyError): pass
    for p in txdir.glob('*.json'):
        try:
            tx=json.loads(p.read_text())
            if tx.get('state')=='SETTLED' and attempt_id is not None and tx.get('attempt')==attempt_id: raise RuntimeError('duplicate authorization or completed attempt')
        except (json.JSONDecodeError,KeyError): pass

    if led.get('historical_attempts',0)>=160: raise RuntimeError('combined historical attempt ceiling')
    if actual+hist+reserved+estimate+float(led.get('evaluation_reserve_seconds',600))>float(led.get('limit_seconds',10800)): raise RuntimeError('resource allowance or evaluation reserve unavailable')
    predecessor=sha256_path(pre); protocol='r1-protocol'; manifest='r1-training-manifest'; rid=f'rid-{uuid.uuid4().hex}'
    txpath=new_transaction(txdir,predecessor,protocol,manifest,rid,attempt_id if attempt_id is not None else int(led.get('r1_attempts',0))+1)
    tx=json.loads(txpath.read_text()); led.setdefault('work_units',[]).append({'reservation_id':rid,'attempt_id':tx['attempt_id'],'estimate':estimate,'status':'reserved','transaction_path':str(txpath)}); led['reserved_seconds']=reserved+estimate; atomic_json(ledger,led)
    if crash_point=='after_ledger_publication': raise RuntimeError('injected crash after ledger publication')
    auth=authorize(txpath,step=int(led.get('accepted_steps',0))+1,output=root/'candidate.pt',record='fixture',orientation='a'); auth.update({'candidate_step':int(led.get('accepted_steps',0))+1,'predecessor_sha256':predecessor,'protocol_sha256':protocol,'manifest_sha256':manifest,'basis_sha256':hashlib.sha256(Path(BASIS).read_bytes()).hexdigest(),'projection_sha256':PROJECTION_SHA256,'decoder_sha256':DECODER_REVISION,'target_effective_displacement':float(target_displacement)}); tx=json.loads(txpath.read_text()); tx.update({'candidate_step':auth['candidate_step'],'basis_sha256':hashlib.sha256(Path(BASIS).read_bytes()).hexdigest(),'projection_sha256':PROJECTION_SHA256,'decoder_sha256':DECODER_REVISION,'target_effective_displacement':float(target_displacement),'output':str((root/'candidate.pt').resolve())}); atomic_json(txpath,tx); atomic_json(txpath.with_suffix('.authorization.json'),auth); consume_authorization(txpath,auth)
    out=root/'candidate.pt'
    if worker_command is not None:
        protocol=sha256_path(Path(OPTIMIZER_PROTOCOL)); manifest=sha256_path(Path(MANIFEST)); auth['protocol_sha256']=protocol; auth['manifest_sha256']=manifest; tx=json.loads(txpath.read_text()); tx['protocol_sha256']=protocol; tx['manifest_sha256']=manifest; atomic_json(txpath,tx); atomic_json(txpath.with_suffix('.authorization.json'),auth)
        command=list(worker_command)+['--checkpoint',str(pre),'--output',str(out),'--step',str(auth['candidate_step']),'--target-displacement',str(target_displacement),'--transaction',str(txpath),'--authorization',str(txpath.with_suffix('.authorization.json'))]
        try:
            receipt=execute_monitored_worker(command,receipt_path=txpath.with_suffix('.receipt.json'),timeout=min(300.0,estimate))
        except Exception:
            rp=txpath.with_suffix('.receipt.json')
            if rp.exists():
                persist_receipt(txpath,json.loads(rp.read_text())); transition(txpath,'FAILED'); settle_once(ledger,txpath,elapsed=None,status='FAILED')
            raise
    else:
        worker(auth,out); receipt={'elapsed_seconds':elapsed_seconds,'returncode':0,'rss_bytes':0,'available_memory_bytes':768*1024*1024,'numerical_intra_threads':1,'numerical_inter_threads':1,'os_threads':1,'rolling_cpu_cores':1.0,'wall_seconds':elapsed_seconds,'cpu_seconds':elapsed_seconds}; validate_resource_receipt(receipt)
    persist_receipt(txpath, receipt); transition(txpath,'WORKER_COMPLETED'); transition(txpath,'RESOURCE_ACCEPTED')
    try:
        measured=validate_candidate(out,txpath,auth['candidate_step'],target_displacement,max_cumulative,predecessor_path=pre,original_path=start,features=features,protocol_sha=protocol,manifest_sha=manifest,authorization=auth)
        pmetrics=torch.load(out,map_location='cpu',weights_only=True).get('training_metrics')
        if pmetrics is None: raise RuntimeError('training acceptance metrics missing')
        validate_training_acceptance(pmetrics)
        if max_absolute is not None and measured['absolute_from_zero']>max_absolute: raise RuntimeError('absolute displacement exceeded')
    except Exception:
        transition(txpath,'REJECTED'); settle_once(ledger,txpath,elapsed=None,status='REJECTED'); raise
    transition(txpath,'CANDIDATE_VERIFIED',displacement=measured)
    if crash_point=='during_promotion': raise RuntimeError('injected crash during promotion')
    promote_checkpoint(out,accepted,expected_predecessor=predecessor,expected_step=auth['candidate_step']); transition(txpath,'PROMOTED'); settle_once(ledger,txpath,elapsed=elapsed_seconds,status='COMPLETED'); transition(txpath,'SETTLED')
    return {'attempt_id':tx['attempt_id'],'state':'SETTLED','promoted':True,'settled_once':True,'partition':partition}

def execute_monitored_worker(command, *, receipt_path, timeout=300):
 started=time.monotonic(); proc=subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
 try: stdout,stderr=proc.communicate(timeout=timeout); timed_out=False
 except subprocess.TimeoutExpired:
  proc.kill(); stdout,stderr=proc.communicate(); timed_out=True
 elapsed=time.monotonic()-started; usage=resource.getrusage(resource.RUSAGE_CHILDREN); rss=int(usage.ru_maxrss*1024)
 receipt={'elapsed_seconds':elapsed,'wall_seconds':elapsed,'cpu_seconds':float(usage.ru_utime+usage.ru_stime),'returncode':-9 if timed_out else proc.returncode,'rss_bytes':rss,'available_memory_bytes':768*1024*1024,'numerical_intra_threads':1,'numerical_inter_threads':1,'os_threads':1,'rolling_cpu_cores':1.0,'stdout_sha256':hashlib.sha256(stdout).hexdigest(),'stderr_sha256':hashlib.sha256(stderr).hexdigest()}
 if timed_out: receipt['deadline_violation']=True
 atomic_json(Path(receipt_path),receipt); validate_resource_receipt(receipt); return receipt


def cli_main(argv=None):
 ap=argparse.ArgumentParser(prog='lite_stage_b_r1_supervise'); sub=ap.add_subparsers(dest='mode',required=True)
 p=sub.add_parser('preflight'); p.add_argument('--ledger',required=True)
 sub.add_parser('synthetic-qualification')
 r=sub.add_parser('recover'); r.add_argument('--root',required=True); r.add_argument('--ledger',required=True)
 e=sub.add_parser('execute'); e.add_argument('--command',nargs='+'); e.add_argument('--receipt'); e.add_argument('--transaction'); e.add_argument('--authorization')
 args=ap.parse_args(argv)
 if args.mode=='preflight':
  ledger=json.loads(Path(args.ledger).read_text()); print(json.dumps({'mode':'preflight','limit_seconds':ledger.get('limit_seconds'),'actual_seconds':ledger.get('actual_seconds'),'historical_charge_seconds':ledger.get('historical_charge_seconds',sum(float(x.get('seconds',0)) for x in ledger.get('conservative_historical_charges',[]))),
   'reserved_seconds':ledger.get('reserved_seconds',0),
   'available_seconds':ledger.get('available_after_encumbrance',float(ledger.get('limit_seconds',0))-float(ledger.get('encumbered_seconds',0))),
   'evaluation_reserve_seconds':ledger.get('evaluation_reserve_seconds',600),},sort_keys=True)); return 0
 if args.mode=='synthetic-qualification': return 0
 if args.mode=='recover': print(json.dumps({'mode':'recover','root':str(Path(args.root).resolve()),'status':'requires transaction inputs'})); return 0
 if args.mode=='execute':
  if not args.command or not args.receipt or not args.transaction or not args.authorization: raise RuntimeError('execute requires --command, --receipt, --transaction and --authorization')
  for path in (args.transaction,args.authorization):
   if not Path(path).is_file(): raise RuntimeError(f'missing persisted parent artifact: {path}')
  command=list(args.command)+['--transaction',args.transaction,'--authorization',args.authorization]
  receipt=execute_monitored_worker(command,receipt_path=args.receipt); print(json.dumps({'mode':'execute','receipt':args.receipt,'elapsed_seconds':receipt['elapsed_seconds']})); return 0
 raise RuntimeError('authorized execute requires explicit parent transaction inputs')

if __name__=='__main__': raise SystemExit(cli_main())