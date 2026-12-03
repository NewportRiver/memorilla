import sys,json,time,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008n.layerwise_reference import layerwise,conventional
from lite.encoder.onnx_encoder import MiniLMEncoder
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
AUD=ROOT/'docs/memorilla-lite/audits'
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);st=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False;assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven? Answer with one word.'}],add_generation_prompt=True,return_tensors='pt');n=m.get_input_embeddings()(ids).detach().float();ie=m.get_input_embeddings()(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];p=torch.load(PROJ,map_location='cpu',weights_only=True);enc=MiniLMEncoder(threads=1);x=torch.from_numpy(enc.encode('The boat named Arven is painted blue.').astype('float32'));enc.close();z=p['eos'].float()+p['W'].float()@x;target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'][:1]);out={'schema':'LITE-008Z-R1-finite-difference-v1','conditions':{},'reduced_depth_parity':{}}
 for name,slot in [('native_instruct_eos',ie),('projected_base_eos',z)]:
  h=torch.cat([slot.view(1,1,-1),n],1); full=layerwise(m,h,30,target); direction=torch.zeros_like(h);direction[:,0,:]=1;direction/=direction.norm(); rows=[]
  for eps in [0.0001,0.001,0.01,0.1]:
   lp=layerwise(m,h+eps*direction,30,target)['loss'];lm=layerwise(m,h-eps*direction,30,target)['loss'];ana=float((full['grad']*direction).sum());num=float((lp-lm)/(2*eps));rows.append({'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':abs(ana-num)/max(abs(ana),1e-4),'plus_loss':lp,'minus_loss':lm})
  out['conditions'][name]={'gradient_finite':bool(torch.isfinite(full['grad']).all()),'gradient_norm':float(full['grad'].norm()),'sweep':rows}
 # Reduced conventional/layerwise parity at the same nonzero operating point.
 h=torch.cat([ie.view(1,1,-1),n],1);c=conventional(m,h,2,target);l=layerwise(m,h,2,target);out['reduced_depth_parity']={'layers':2,'loss_abs_error':abs(c['loss']-l['loss']),'logit_max_abs_error':float((c['logits']-l['logits']).abs().max()),'gradient_max_abs_error':float((c['grad']-l['grad']).abs().max()),'gradient_cosine':float(torch.nn.functional.cosine_similarity(c['grad'].flatten(),l['grad'].flatten(),dim=0)),'gradient_norm_ratio':float(l['grad'].norm()/c['grad'].norm())};out['wall_seconds']=time.monotonic()-st;(AUD/'LITE-008Z-R1-FINITE-DIFFERENCE-RESULTS.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
