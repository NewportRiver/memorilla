"""One-orientation full-depth independent JVP G4 check."""
import json,sys,traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_contrastive_worker import load_model,gradient
from experiments.lite008z_gradient_gate import PROJ
from experiments.lite_g4_contrastive_projected import full_objective
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected';NAME=sys.argv[1] if len(sys.argv)>1 else 'projected_A'
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 m,pre,native,(a,b)=load_model();cal=json.loads((OUT/'calibration.json').read_text());x=torch.tensor(cal['vectors'][0 if NAME.endswith('A') else 1]);p=torch.load(PROJ,map_location='cpu',weights_only=True);z=p['eos'].float()+p['W'].float()@x;c='A' if NAME.endswith('A') else 'B';ra=objective_and_grad(m,pre,z,a);rb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rb['score'],ra['grad'][0,0],rb['grad'][0,0],c);d=g/g.norm()
 try:
  _,tan=torch.autograd.functional.jvp(lambda q:full_objective(m,pre,q,a,b,c),(z.detach(),),(d,),strict=True);ana=float(g.double()@d.double());num=float(tan);err=abs(ana-num);out={'schema':'LITE-008-G4-CORRECTED-JVP','orientation':c,'status':'PASS' if err<=1e-4 or err/max(abs(ana),1e-30)<=.001 else 'FAIL','analytic':ana,'jvp':num,'relative_error':err/max(abs(ana),1e-30),'absolute_error':err,'method':'torch.autograd.functional.jvp','optimizer_updates':0}
 except Exception as e:out={'schema':'LITE-008-G4-CORRECTED-JVP','orientation':c,'status':'UNSUPPORTED_OR_FAILED','exception_type':type(e).__name__,'exception':str(e),'traceback':traceback.format_exc(limit=5),'optimizer_updates':0}
 atomic_json(OUT/f'jvp-{c}.json',out);print(json.dumps(out));assert out['status']=='PASS'
if __name__=='__main__':main()
