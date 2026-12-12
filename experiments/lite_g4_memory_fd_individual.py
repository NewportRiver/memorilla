import json,hashlib,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite_contrastive_worker import load_model,gradient
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_g4_contrastive_projected import objective_forward
from experiments.lite008z_gradient_gate import PROJ
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
def main():
 torch.set_num_threads(1);m,pre,native,(a,b)=load_model();m.config._attn_implementation='eager';m.model.config._attn_implementation='eager';cal=json.loads((OUT/'recovered-individual.json').read_text());p=torch.load(PROJ,map_location='cpu',weights_only=True);rows={}
 for name,x in [('projected_A',torch.tensor(cal['features']['individual'][0])),('projected_B',torch.tensor(cal['features']['individual'][1]))]:
  c='A' if name.endswith('A') else 'B';z=p['eos'].float()+p['W'].float()@x;ra=objective_and_grad(m,pre,z,a);rb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rb['score'],ra['grad'][0,0],rb['grad'][0,0],c); dirs={'analytical':g/g.norm(),'gaussian_17':torch.Generator().manual_seed(17)};r={}
  q=torch.randn(g.shape,generator=dirs['gaussian_17']);dirs['gaussian_17']=q/q.norm()
  for dn,d in dirs.items():
   ana=float(torch.dot(g,d)); vals=[]
   for eps in [.003,.01,.0003,.001]:
    with torch.no_grad(): lp=objective_forward(m,pre,z+eps*d,a,b,c);lm=objective_forward(m,pre,z-eps*d,a,b,c)
    num=float((lp-lm)/(2*eps));err=abs(ana-num);vals.append({'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':err,'relative_error':err/max(abs(ana),1e-30),'primary':eps in [.003,.01],'sign_agreement':abs(ana)<=1e-4 or ana*num>0,'finite':bool(torch.isfinite(torch.tensor([lp,lm,num])).all()),'passed':bool(torch.isfinite(torch.tensor([lp,lm,num])).all() and (err<=1e-4 or err/max(abs(ana),1e-30)<=.05) and (abs(ana)<=1e-4 or ana*num>0))})
   r[dn]={'direction_norm':float(d.norm()),'measurements':vals,'passed':all(v['passed'] for v in vals if v['primary'])}
  rows[name]={'orientation':c,'gradient_norm':float(g.norm()),'directions':r}
 out={'schema':'LITE-008-G4-MEMORY-FD-INDIVIDUAL','rows':rows,'passed':all(v['directions']['analytical']['passed'] and v['directions']['gaussian_17']['passed'] for v in rows.values()),'optimizer_updates':0};(OUT/'memory-fd-individual.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));assert out['passed']
if __name__=='__main__':main()
