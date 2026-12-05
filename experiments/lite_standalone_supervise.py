"""Mission parent: atomic cumulative reservation, single-owner lock, existing monitor."""
import fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import run,atomic_json,sample,Limits

def diagnostic_sample(pid):
    import os
    r=sample(pid)
    tasks={}; tree_rss=0
    process_cpu=0.0
    for member in r['members']:
        status=dict(line.split(':',1) for line in Path(f'/proc/{member}/status').read_text().splitlines())
        tree_rss+=int(status['VmRSS'].split()[0])*1024
        pst=Path(f'/proc/{member}/stat').read_text().rsplit(')',1)[1].split()
        process_cpu+=(int(pst[11])+int(pst[12]))/os.sysconf('SC_CLK_TCK')
        for p in Path(f'/proc/{member}/task').iterdir():
            tid=int(p.name); affinity=os.sched_getaffinity(tid)
            st=(p/'stat').read_text().rsplit(')',1)[1].split()
            tasks[str(tid)]={'affinity':sorted(affinity),'user_ticks':int(st[11]),'system_ticks':int(st[12]),'runtime_ns':int((p/'schedstat').read_text().split()[0])}
    r['process_cpu_seconds']=process_cpu
    r['task_telemetry']=tasks; r['process_tree_rss_bytes']=tree_rss
    r['rss_bytes']=max(r['rss_bytes'],tree_rss)
    r['threads']=max(r['threads'],len(tasks))
    return r
HOME=Path.home(); OUT=HOME/'.cache/memorilla-lite/standalone-mission'
LEDGER=HOME/'.cache/memorilla-lite/LITE-008Z-update-ledger.json'
PY=HOME/'.cache/memorilla-lite/LITE-008D-R4/venv/bin/python'
def main():
    label=sys.argv[1]; command=[str(PY)]+sys.argv[2:]
    # Owner correction at baseline f41b52a: two OS threads, one numerical thread/core.
    import os
    for key in ['OMP_PLACES','GOMP_CPU_AFFINITY','KMP_AFFINITY']:
        os.environ.pop(key,None)
    os.environ['OMP_PROC_BIND']='false'
    limits=Limits(max_threads=2)
    with (OUT/'mission.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=json.loads(LEDGER.read_text()); assert d['actual_seconds']+d['reserved_seconds']+300<=d['limit_seconds']
        assert not any(u.get('label')==label for u in d['work_units']), 'work-unit label already used'
        learning=len(command)>3 and command[1]=='experiments/lite_stage_a_learning.py' and command[2]=='train'
        optpath=OUT/'optimizer-ledger.json';op=None
        if learning:
            policy=json.loads((OUT/'cpu-policy-r3-frozen-confirmation-retry/result.json').read_text())
            assert policy['state']=='COMPLETED' and policy['cpu_policy']=='rolling_10s_max_1.05'
            assert json.loads((OUT/'cpu-policy-r3-confirmation.json').read_text())['optimizer_updates']==0
            assert json.loads((OUT/'stage-a-gate.json').read_text())['passed']
            assert json.loads((OUT/'stage-a-controls.json').read_text())['passed']
            direction=command[3];count=int(command[4]);token=command[5]
            assert direction in ['A','B'] and count==1
            op=json.loads(optpath.read_text()) if optpath.exists() else {'units':[],'caps':{'stage_a':32,'stage_b':64,'incremental':32}}
            assert not any(u['token']==token for u in op['units'])
            assert sum(u['attempts'] for u in op['units'] if u['direction']==direction)<16
            assert sum(u['attempts'] for u in op['units'])<32
            tr=OUT/('stage-a-'+direction+'-trajectory.json')
            prior=json.loads(tr.read_text()) if tr.exists() else {'rows':[],'reached_stop':False}
            assert not prior['reached_stop'],'direction already completed'
            op['units'].append({'token':token,'direction':direction,'attempts':1,'checkpoint_completed':len(prior['rows']),'status':'reserved','scientific_label':label})
            atomic_json(optpath,op)
        unit={'id':len(d['work_units']),'label':label,'estimate':300,'status':'reserved','started':time.time()}
        d['work_units'].append(unit);d['reserved_seconds']+=300;atomic_json(LEDGER,d)
        os.environ['MEMORILLA_WORK_OUTPUT']=str(OUT/'pending'/label)
        start=time.monotonic();r=run(command,OUT/label,cwd=ROOT,sampler=diagnostic_sample,limits=limits,pin_cpu=False,cpu_budget=True)
        elapsed=time.monotonic()-start
        d=json.loads(LEDGER.read_text());d['reserved_seconds']-=300;d['actual_seconds']+=elapsed
        d['work_units'][unit['id']].update(status=r['state'],elapsed_seconds=elapsed,returncode=r['returncode'],settled_by='parent',receipt=str(OUT/label/'result.json'))
        atomic_json(LEDGER,d)
        if op is not None:
            if r['state']=='COMPLETED':
                from experiments.lite_accept_learning import promote
                promote(r,OUT/'pending'/label,OUT,direction,len(prior['rows']),token)
            op['units'][-1]['status']=r['state']
            op['units'][-1]['receipt']=str(OUT/label/'result.json')
            atomic_json(optpath,op)
        cp=OUT/'mission-checkpoint.json'
        checkpoint=json.loads(cp.read_text()) if cp.exists() else {}
        checkpoint.update(last_work_unit=label,last_work_unit_status=r['state'],scientific_seconds=d['actual_seconds'],reserved_seconds=d['reserved_seconds'],available_seconds=d['limit_seconds']-d['actual_seconds']-d['reserved_seconds'],optimizer_ledger=str(optpath),last_receipt=str(OUT/label/'result.json'))
        import subprocess
        checkpoint.update(current_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),cpu_policy='rolling_10s_max_1.05',phase='G3 factual-B learning',active_blocker=None if r['state']=='COMPLETED' else r['reason'])
        if learning:
            current=json.loads((OUT/('stage-a-'+direction+'-trajectory.json')).read_text())
            used=sum(u['attempts'] for u in op['units'] if u['direction']==direction)
            next_token='stage-a-'+direction+'-'+str(used+1).zfill(2)
            checkpoint.update(optimizer_attempts_consumed=sum(u['attempts'] for u in op['units']),B_attempts_remaining=16-used,learned_checkpoint=current.get('checkpoint_path',str(OUT/('stage-a-'+direction+'.pt'))),learned_checkpoint_sha256=current['checkpoint_sha256'],completed_direction_updates=len(current['rows']),last_margin=current['rows'][-1]['post_margin'],next_action=('Evaluate Stage A decision' if current['reached_stop'] or used>=16 else str(PY)+' experiments/lite_standalone_supervise.py '+next_token+' experiments/lite_stage_a_learning.py train '+direction+' 1 '+next_token))
        atomic_json(cp,checkpoint)
        print(json.dumps({k:r.get(k) for k in ['state','reason','returncode','peak_sampled_rss_bytes','peak_vmhwm_bytes','wait4','live_group_survivors']}))
        print('cumulative_seconds',d['actual_seconds']);sys.exit(0 if r['state']=='COMPLETED' else 1)
if __name__=='__main__':main()
