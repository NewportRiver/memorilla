"""Bounded contrastive Stage A continuation; no additional objectives or schedules."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite_standalone_supervise import PY,OUT
N=OUT/'contrastive-v1'
def main():
 for c,cap in [('B',24),('A',8)]:
  while True:
   accepted=N/('accepted-'+c+'.json')
   if accepted.exists() and json.loads(accepted.read_text())['functional_pass']:break
   if (N/('failed-search-'+c+'.json')).exists():raise SystemExit('bounded search failed '+c)
   op=json.loads((N/'optimizer-ledger.json').read_text());units=[u for u in op['units'] if u['direction']==c]
   if any(u['status']!='COMPLETED' for u in units):raise SystemExit('resource/interrupted receipt requires reconciliation')
   if len(units)>=cap:raise SystemExit('authorized schedule exhausted '+c)
   label='cv1-'+c+'-'+str(len(units)+1).zfill(2)
   subprocess.run([str(PY),'experiments/lite_contrastive_supervise.py',label,'train',c],cwd=ROOT,check=True)
   data=json.loads(accepted.read_text()) if accepted.exists() else {}
   print(json.dumps({'direction':c,'label':label,'post':data.get('post'),'functional_pass':data.get('functional_pass')}),flush=True)
 print('New contrastive individual-memory gate passed; original G3 remains FAIL. G4 requires independent qualification.',flush=True)
if __name__=='__main__':main()
