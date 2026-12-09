"""G4 component 1: exact projected operating points, memory FD and official JVP."""
import json,hashlib,sys,copy,traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_contrastive_worker import load_model,gradient,scalars
from experiments.lite008z_gradient_gate import PROJ,sha
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_g4_contrastive_projected import full_objective
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected';T={'fd':.05,'abs':1e-4,'jvp':1e-3}
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 m,pre,native,(a,b)=load_model();cal=json.loads((OUT/'calibration.json').read_text());xs={'projected_A':torch.tensor(cal['vectors'][0]),'projected_B':torch.tensor(cal['vectors'][1])};p=torch.load(PROJ,map_location='cpu',weights_only=True);rows={}
 for name,z in ((k,p['eos'].float()+p['W'].float()@v) for k,v in xs.items()):
  c='A' if name.endswith('A') else 'B';ra=objective_and_grad(m,pre,z,a);rb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rb['score'],ra['grad'][0,0],rb['grad'][0,0],c);d=g/g.norm();fds=[]
  for eps in [.003,.01,.0003,.001]:
   with torch.no_grad():lp=scalars(objective_and_grad(m,pre,z+eps*d,a,False)['score'],objective_and_grad(m,pre,z+eps*d,b,False)['score'],c)['contrastive_loss'];lm=scalars(objective_and_grad(m,pre,z-eps*d,a,False)['score'],objective_and_grad(m,pre,z-eps*d,b,False)['score'],c)['contrastive_loss']
   num=(lp-lm)/(2*eps);ana=float(g.double()@d.double());err=abs(ana-num);fds.append({'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':err/max(abs(ana),1e-30),'absolute_error':err,'primary':eps in [.003,.01],'passed':err<=T['abs'] or err/max(abs(ana),1e-30)<=T['fd']})
  try:
   _,tan=torch.autograd.functional.jvp(lambda q:full_objective(m,pre,q,a,b,c),(z.detach(),),(d,),strict=True);ana=float(g.double()@d.double());num=float(tan);err=abs(ana-num);j={'status':'PASS' if err<=T['abs'] or err/max(abs(ana),1e-30)<=T['jvp'] else 'FAIL','analytic':ana,'jvp':num,'relative_error':err/max(abs(ana),1e-30),'absolute_error':err}
  except Exception as e:j={'status':'UNSUPPORTED_OR_FAILED','exception_type':type(e).__name__,'exception':str(e),'traceback':traceback.format_exc(limit=3)}
  rows[name]={'orientation':c,'memory_gradient_norm':float(g.double().norm()),'fd':fds,'jvp':j,'passed':all(x['passed'] and (not x['primary'] or x['analytic']*x['numeric']>0) for x in fds) and j['status']=='PASS'}
 out={'schema':'LITE-008-G4-CORRECTED-MEMORY-JVP','operating_point_hashes':{k:hashlib.sha256((p['eos'].float()+p['W'].float()@v).numpy().tobytes()).hexdigest() for k,v in xs.items()},'rows':rows,'passed':all(x['passed'] for x in rows.values()),'optimizer_updates':0};OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'memory-jvp.json',out);print(json.dumps(out));assert out['passed']
if __name__=='__main__':main()
