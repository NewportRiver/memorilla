"""G4 component 2: D autograd and full-depth parameter-space finite differences."""
import json,sys,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_contrastive_worker import load_model,gradient
from experiments.lite008z_gradient_gate import PROJ
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_g4_contrastive_projected import full_objective,compare,objective_forward
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 m,pre,native,(a,b)=load_model();cal=json.loads((OUT/'calibration.json').read_text());p=torch.load(PROJ,map_location='cpu',weights_only=True);rows={}
 for name,x in [('projected_A',torch.tensor(cal['vectors'][0])),('projected_B',torch.tensor(cal['vectors'][1]))]:
  c='A' if name.endswith('A') else 'B';W=p['W'].float();eos=p['eos'].float();z=eos+W@x;ra=objective_and_grad(m,pre,z,a);rb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rb['score'],ra['grad'][0,0],rb['grad'][0,0],c);Q=torch.linalg.qr(torch.tensor([r['feature'] for r in json.loads((Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json').read_text())['features'] if r['partition']=='teacher_training'][:8],dtype=torch.float64).T,mode='reduced').Q.float();u=Q.T@x
  # Independent reduced-depth conventional autograd comparison.
  zleaf=z.detach().clone().requires_grad_(True);loss_z=full_objective(m,pre,zleaf,a,b,c,depth=2);gz=torch.autograd.grad(loss_z,zleaf)[0];D=torch.zeros((576,8),requires_grad=True);loss_d=full_objective(m,pre,eos+W@x+D@u,a,b,c,depth=2);gd2=torch.autograd.grad(loss_d,D)[0];auto=compare(torch.outer(gz,u),gd2)
  # Full-depth parameter direction uses the qualified full-depth memory gradient.
  gd=torch.outer(g,u);H=gd/gd.norm();fd=[]
  for eps in [.003,.01,.0003,.001]:
   with torch.no_grad():lp=objective_forward(m,pre,eos+W@x+(D+eps*H)@u,a,b,c);lm=objective_forward(m,pre,eos+W@x+(D-eps*H)@u,a,b,c)
   ana=float((gd*H).sum());num=float((lp-lm)/(2*eps));err=abs(ana-num);fd.append({'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':err/max(abs(ana),1e-30),'absolute_error':err,'primary':eps in [.003,.01],'passed':err<=1e-4 or err/max(abs(ana),1e-30)<=.05})
  rows[name]={'orientation':c,'autograd':auto,'gradient_connected':gd.grad_fn is not None,'parameter_fd':fd,'passed':auto['passed'] and all(v['passed'] for v in fd if v['primary'])}
 out={'schema':'LITE-008-G4-CORRECTED-PARAMETER','rows':rows,'passed':all(v['passed'] for v in rows.values()),'optimizer_updates':0};atomic_json(OUT/'parameter-autograd-fd.json',out);print(json.dumps(out));assert out['passed']
if __name__=='__main__':main()
