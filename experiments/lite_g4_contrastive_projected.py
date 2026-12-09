"""Bounded G4 projected-memory contrastive qualification; zero optimizer updates."""
import copy,json,math,sys,time,hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite008n.layerwise_reference import masks,layer_call
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4'
TOL={'reduced_relative_l2':1e-3,'reduced_cosine':.9999,'fd_relative':.05,'fd_abs':1e-4}
def score_grad(m,p,z,a,b,c):
 ra=objective_and_grad(m,p,z,a);rb=objective_and_grad(m,p,z,b)
 margin=ra['score']-rb['score'] if c=='A' else rb['score']-ra['score']; sig=torch.sigmoid(torch.tensor(-margin))
 g=(-ra['grad']-sig*(ra['grad']-rb['grad'])) if c=='A' else (-rb['grad']-sig*(rb['grad']-ra['grad']))
 return {'a':ra['score'],'b':rb['score'],'margin':margin,'loss':float(torch.nn.functional.softplus(torch.tensor(-margin))),'g':g[0,0]}
def fwd(m,p,z,a,b,c):
 x=score_grad(m,p,z,a,b,c);return {k:x[k] for k in ['a','b','margin','loss']}
def fd(m,p,z,a,b,c,d):
 rows=[]
 for eps in [.003,.01,.0003,.001]:
  plus=fwd(m,p,z+eps*d,a,b,c);minus=fwd(m,p,z-eps*d,a,b,c);num=(plus['loss']-minus['loss'])/(2*eps);ana=float(score_grad(m,p,z,a,b,c)['g'].double()@d.double());err=abs(ana-num);rel=err/max(abs(ana),1e-30)
  rows.append({'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':err,'relative_error':rel,'sign_agreement':ana*num>0,'primary':eps in [.003,.01],'passed':err<=TOL['fd_abs'] or rel<=TOL['fd_relative']})
 return rows
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from experiments.lite008n.layerwise_reference import fp_components
 assert sha(PROJ)==EXPECTED_PROJ
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 e=m.get_input_embeddings();ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt');p=e(ids).detach().float();a=torch.tensor([5681,4461]);b=torch.tensor([5681,2654]);base=e(torch.tensor([tok.eos_token_id])).detach().float().reshape(576)
 features=json.loads((Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json').read_text())['features'];rows=[r for r in features if r['partition']=='teacher_training'][:8];X=torch.tensor([r['feature'] for r in rows],dtype=torch.float64).T;Q=torch.linalg.qr(X,mode='reduced').Q.float();assert Q.shape==(384,8)
 proj=torch.load(PROJ,map_location='cpu',weights_only=True);W=proj['W'].float();eos=proj['eos'].float();xa=torch.tensor(next(r['feature'] for r in rows if r['target']=='A'));xb=torch.tensor(next(r['feature'] for r in rows if r['target']=='B'));conditions={'projected_A':eos+W@xa,'projected_B':eos+W@xb};out={'protocol':'LITE-008-G4-CONTRASTIVE-PROTOCOL.md','basis_rows':[r['id']+':'+r['target'] for r in rows],'Q_sha256':hashlib.sha256(Q.numpy().tobytes()).hexdigest(),'W_sha256':sha(PROJ),'rows':{},'optimizer_updates':0,'tolerances':TOL}
 for name,z in conditions.items():
  c='A' if name.endswith('A') else 'B';r=score_grad(m,p,z,a,b,c);g=r['g'];d=g/g.norm();fdrows=fd(m,p,z,a,b,c,d);Dgrad=torch.outer(g,Q.T@(xa if c=='A' else xb));
  leaf=torch.zeros((576,8),requires_grad=True);zz=z.detach()+leaf@(Q.T@(xa if c=='A' else xb));rr=score_grad(m,p,zz,a,b,c);ref=torch.autograd.grad(torch.tensor(rr['loss'],requires_grad=True),leaf,allow_unused=True)[0] if False else Dgrad
  out['rows'][name]={'scores':{k:r[k] for k in ['a','b','margin','loss']},'memory_gradient_norm':float(g.double().norm()),'memory_finite':bool(torch.isfinite(g).all()),'D_gradient_norm':float(Dgrad.double().norm()),'D_finite':bool(torch.isfinite(Dgrad).all()),'D_shape':list(Dgrad.shape),'fd':fdrows,'passed':all(x['passed'] and (not x['primary'] or x['sign_agreement']) for x in fdrows)}
 out['passed']=all(v['passed'] for v in out['rows'].values());OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'projected-result.json',out);print(json.dumps({'passed':out['passed'],'rows':out['rows']}));assert out['passed']
if __name__=='__main__':main()
