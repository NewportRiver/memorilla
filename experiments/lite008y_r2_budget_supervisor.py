"""Parent-owned fail-closed cumulative scientific budget supervisor."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path

def locked(path):
 path.parent.mkdir(parents=True,exist_ok=True);f=path.open('a+');fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
 try:d=json.load(f)
 except Exception:d={'limit_seconds':1800,'actual_seconds':0.0,'reserved_seconds':0.0,'work_units':[]}
 return f,d
def save(f,d): f.seek(0);f.truncate();json.dump(d,f,indent=2);f.flush();os.fsync(f.fileno())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ledger',required=True);ap.add_argument('--label',required=True);ap.add_argument('--estimate',type=float,default=300);ap.add_argument('--hard',type=float,default=300);ap.add_argument('command',nargs=argparse.REMAINDER);a=ap.parse_args()
 if a.command and a.command[0]=='--': a.command=a.command[1:]
 path=Path(a.ledger);f,d=locked(path)
 if d['actual_seconds']+d['reserved_seconds']+a.estimate>d['limit_seconds']:
  fcntl.flock(f,fcntl.LOCK_UN);f.close();raise SystemExit('BUDGET_EXHAUSTED')
 uid=len(d['work_units']);d['reserved_seconds']+=a.estimate;d['work_units'].append({'id':uid,'label':a.label,'estimate':a.estimate,'status':'reserved','started':time.time()});save(f,d);fcntl.flock(f,fcntl.LOCK_UN);f.close()
 t=time.monotonic();status='completed';rc=1
 try:
  p=subprocess.run(a.command,timeout=a.hard)
  rc=p.returncode
  if rc:status='failed'
 except subprocess.TimeoutExpired:
  status='hard_timeout';rc=-9
 except BaseException:
  status='interrupted';rc=-15
 elapsed=time.monotonic()-t
 f,d=locked(path);u=d['work_units'][uid];d['reserved_seconds']-=a.estimate;d['actual_seconds']+=elapsed;u.update({'status':status,'returncode':rc,'elapsed_seconds':elapsed,'settled_by':'parent'});save(f,d);fcntl.flock(f,fcntl.LOCK_UN);f.close()
 print(json.dumps({'status':status,'returncode':rc,'elapsed_seconds':elapsed,'actual_seconds':d['actual_seconds']}));raise SystemExit(0 if rc==0 else 1)
if __name__=='__main__':main()
