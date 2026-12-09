"""Separate contrastive authorization; delegates monitoring/accounting unchanged to R3."""
import fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_standalone_supervise import PY,OUT,LEDGER
N=OUT/'contrastive-v1'
REQUIRED=['synthetic','decompose-native','decompose-history','qualify-reduced','qualify-fd']
def load(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 label,mode=sys.argv[1:3];assert label.startswith('cv1-');N.mkdir(exist_ok=True)
 with (N/'owner.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ledger=N/'optimizer-ledger.json';op=load(ledger) if ledger.exists() else {'namespace':'contrastive-v1','caps':{'A':8,'B':24,'combined':32,'mission':160},'units':[]}
  assert not (OUT/label).exists(),'unique work-unit required'
  learning=mode=='train';direction=sys.argv[3] if learning else None
  if learning:
   assert direction in ['A','B']
   for prerequisite in REQUIRED:
    q=load(N/(prerequisite+'.json'));assert q['passed'] and load(Path(q['receipt']))['state']=='COMPLETED'
   if direction=='A':assert load(N/'accepted-B.json')['functional_pass']
   assert not (N/('failed-search-'+direction+'.json')).exists(),'bounded search already failed'
   prior=N/('accepted-'+direction+'.json')
   if prior.exists():assert not load(prior)['functional_pass'],'direction already passed'
   historical=sum(u['attempts'] for u in load(OUT/'optimizer-ledger.json')['units'])
   assert len(op['units'])<32 and historical+len(op['units'])<160
   assert sum(u['direction']==direction for u in op['units'])<op['caps'][direction]
   op['units'].append({'token':label,'direction':direction,'attempts':1,'status':'reserved'});atomic_json(ledger,op)
  os.environ['CONTRASTIVE_OUTPUT']=str(OUT/label/'payload')
  command=[str(PY),'experiments/lite_standalone_supervise.py',label,'experiments/lite_contrastive_worker.py',mode]
  if learning:command.extend([direction,label])
  completed=subprocess.run(command,cwd=ROOT)
  receipt=OUT/label/'result.json';r=load(receipt);payload=OUT/label/'payload';output=payload/'output.json';data=load(output) if output.exists() else {}
  data.update(receipt=str(receipt),resource_pass=r['state']=='COMPLETED',label=label)
  if learning:
   op['units'][-1].update(status=r['state'],receipt=str(receipt),trials=load(payload/'trials.json') if (payload/'trials.json').exists() else [],accepted=False)
   if r['state']=='COMPLETED' and data.get('accepted'):
    ck=Path(data['checkpoint']);assert ck.parent==payload and digest(ck)==data['sha256']
    assert data['post']['margin']>=data['pre']['margin']+.0001 and data['displacement_from_eos']<=3.36
    atomic_json(N/('accepted-'+direction+'.json'),data);op['units'][-1]['accepted']=True
   elif r['state']=='COMPLETED':atomic_json(N/('failed-search-'+direction+'.json'),data)
   atomic_json(ledger,op)
   scientific=load(LEDGER);unit=next(u for u in scientific['work_units'] if u['label']==label);unit['contrastive_trials']=op['units'][-1]['trials'];unit['trial_time_accounting']='included in parent elapsed_seconds';atomic_json(LEDGER,scientific)
  else:
   data['passed']=bool(data.get('passed')) and r['state']=='COMPLETED';atomic_json(N/(mode+'.json'),data)
  cp=load(OUT/'mission-checkpoint.json');cp.update(phase='New contrastive Stage A; original G3 remains FAIL',contrastive_namespace=str(N),contrastive_last_unit=label,contrastive_last_resource_state=r['state'],contrastive_attempts=len(op['units']),optimizer_attempts_consumed=sum(u['attempts'] for u in load(OUT/'optimizer-ledger.json')['units'])+len(op['units']),next_action='Proceed only through contrastive protocol prerequisites',working_tree_clean=False)
  cp['optimizer_caps'].update(contrastive_stage_a=32,combined=160);atomic_json(OUT/'mission-checkpoint.json',cp)
  print(json.dumps({'label':label,'resource_state':r['state'],'passed':data.get('passed'),'accepted':data.get('accepted'),'functional_pass':data.get('functional_pass')}))
  sys.exit(0 if r['state']=='COMPLETED' and (learning or data.get('passed')) else 1)
if __name__=='__main__':main()
