"""G4 low-memory component: exact projected operating-point memory finite differences."""
import json,hashlib,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_contrastive_worker import load_model,gradient,scalars
from experiments.lite008z_gradient_gate import PROJ
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 m,pre,native,(a,b)=load_model();cal=json.loads((OUT/'calibration.json').read_text());p=torch.load(PROJ,map_location='cpu',weights_only=True);rows={}
 for name,x in [('projected_A',torch.tensor(cal['vectors'][0])),('projected_B',torch.tensor(cal['vectors'][1]))]:
  z=p['eos'].float()+p['W'].float()@x;c='A' if name.endswith('A') else 'B';ra=objective_and_grad(m,pre,z,a);rb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rb['score'],ra['grad'][0,0],rb['grad'][0,0],c);d=g/g.norm();fs=[]
  for eps in [.003,.01,.0003,.001]:
   pp=z+eps*d;mm=z-eps*d
   with torch.no_grad():lp=scalars(objective_and_grad(m,pre,pp,a,False)['score'],objective_and_grad(m,pre,pp,b,False)['score'],c)['contrastive_loss'];lm=scalars(objective_and_grad(m,pre,mm,a,False)['score'],objective_and_grad(m,pre,mm,b,False)['score'],c)['contrastive_loss']
   num=(lp-lm)/(2*eps);ana=float(g.double()@d.double());err=abs(ana-num);fs.append({'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':err/max(abs(ana),1e-30),'absolute_error':err,'primary':eps in [.003,.01],'passed':err<=1e-4 or err/max(abs(ana),1e-30)<=.05})
  rows[name]={'orientation':c,'gradient_norm':float(g.double().norm()),'fd':fs,'passed':all(v['passed'] and (not v['primary'] or v['analytic']*v['numeric']>0) for v in fs)}
 out={'schema':'LITE-008-G4-CORRECTED-MEMORY-FD','rows':rows,'passed':all(v['passed'] for v in rows.values()),'optimizer_updates':0};atomic_json(OUT/'memory-fd.json',out);print(json.dumps(out));assert out['passed']
if __name__=='__main__':main()
