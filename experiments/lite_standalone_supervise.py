"""Mission parent: atomic cumulative reservation, single-owner lock, existing monitor."""
import fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import run,atomic_json,sample,Limits

def diagnostic_sample(pid):
    r=sample(pid)
    if r['threads']>1:
        r['task_names']={p.name:(p/'comm').read_text().strip() for p in Path(f'/proc/{pid}/task').iterdir()}
    return r
HOME=Path.home(); OUT=HOME/'.cache/memorilla-lite/standalone-mission'
LEDGER=HOME/'.cache/memorilla-lite/LITE-008Z-update-ledger.json'
PY=HOME/'.cache/memorilla-lite/LITE-008D-R4/venv/bin/python'
def main():
    label=sys.argv[1]; command=[str(PY)]+sys.argv[2:]
    # Diagnostic authorization was exercised; further runs require new authorization.
    thread_diagnostic=sys.argv[2:] == ['experiments/lite_thread_qualification.py']
    if thread_diagnostic:
        raise SystemExit('THREAD_ROLE_UNRESOLVED: diagnostic completed; strict scientific policy retained')
    limits=Limits()
    with (OUT/'mission.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=json.loads(LEDGER.read_text()); assert d['actual_seconds']+d['reserved_seconds']+300<=d['limit_seconds']
        unit={'id':len(d['work_units']),'label':label,'estimate':300,'status':'reserved','started':time.time()}
        d['work_units'].append(unit);d['reserved_seconds']+=300;atomic_json(LEDGER,d)
        start=time.monotonic();r=run(command,OUT/label,cwd=ROOT,sampler=diagnostic_sample,limits=limits)
        elapsed=time.monotonic()-start
        d=json.loads(LEDGER.read_text());d['reserved_seconds']-=300;d['actual_seconds']+=elapsed
        d['work_units'][unit['id']].update(status=r['state'],elapsed_seconds=elapsed,returncode=r['returncode'],settled_by='parent',receipt=str(OUT/label/'result.json'))
        atomic_json(LEDGER,d)
        print(json.dumps({k:r.get(k) for k in ['state','reason','returncode','peak_sampled_rss_bytes','peak_vmhwm_bytes','wait4','live_group_survivors']}))
        print('cumulative_seconds',d['actual_seconds']);sys.exit(0 if r['state']=='COMPLETED' else 1)
if __name__=='__main__':main()
