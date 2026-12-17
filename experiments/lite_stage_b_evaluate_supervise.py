"""Parent-controlled read-only Stage B evaluation. It reserves wall-clock scientific time only."""
import fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
from memorilla_lite_runtime import LEDGER
from experiments.lite_stage_b_evaluate import evaluate
HOME=Path.home(); MISSION=HOME/'.cache/memorilla-lite/standalone-mission'; LOCK=MISSION/'mission.lock'
def main():
 out=Path(sys.argv[1]) if len(sys.argv)>1 else MISSION/'stage-b-evaluation.json'; checkpoint=MISSION/'stage-b-authoritative.pt'
 with LOCK.open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  ledger=json.loads(LEDGER.read_text()); reserve=300.0
  if ledger['actual_seconds']+ledger['reserved_seconds']+reserve>ledger['limit_seconds']: raise RuntimeError('evaluation scientific allowance unavailable')
  ledger['reserved_seconds']+=reserve; atomic_json(LEDGER,ledger)
  started=time.monotonic()
  try: result=evaluate(checkpoint,out); status='COMPLETED'
  except BaseException as exc: result={'error':repr(exc)}; status='FAILED'
  elapsed=time.monotonic()-started; ledger=json.loads(LEDGER.read_text()); ledger['reserved_seconds']-=reserve; ledger['actual_seconds']+=elapsed
  ledger['work_units'].append({'id':len(ledger['work_units']),'label':'stage-b-evaluation','estimate':reserve,'status':status,'elapsed_seconds':elapsed,'evaluation':str(out)}); atomic_json(LEDGER,ledger)
  state=json.loads((MISSION/'stage-b-state.json').read_text()); state.update({'phase':'STAGE_B_EVALUATION','next_action':'publish definitive Stage B scientific decision','evaluation_receipt':str(out),'evaluation_status':status}); atomic_json(MISSION/'stage-b-state.json',state)
  print(json.dumps({'status':status,'elapsed_seconds':elapsed,'receipt':str(out),'result':result},default=str)); raise SystemExit(0 if status=='COMPLETED' else 1)
if __name__=='__main__': main()
