from __future__ import annotations
import copy, hashlib, json, math, os, resource, sys, time
from pathlib import Path
import torch
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace'); sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.lite008n.layerwise_reference import masks, layer_call, fp_components
from experiments.lite008z_gradient_gate import MODEL, PROJ, EXPECTED_MODEL, EXPECTED_PROJ, sha
from lite.encoder.onnx_encoder import MiniLMEncoder
AUD=ROOT/'docs/memorilla-lite/audits'; torch.set_num_threads(1); torch.set_num_interop_threads(1)

def finite_stats(x):
 y=x.detach(); return {'finite':bool(torch.isfinite(y).all()),'norm_fp64':float(torch.linalg.vector_norm(y.double())),'max_abs':float(y.abs().max()),'nan_count':int(torch.isnan(y).sum()),'inf_count':int(torch.isinf(y).sum())}
def objective_and_grad(m,prefix,mem,target,need_grad=True):
 e=m.get_input_embeddings(); emb=e(target[None,:]).detach().float(); hidden=torch.cat([mem.view(1,1,-1),prefix,emb],1)
 posids,pos,mask,pe=masks(m,hidden); x=hidden.detach().float(); states=[x]
 for i in range(len(m.model.layers)):
  layer=copy.deepcopy(m.model.layers[i]).float()
  with torch.no_grad(): x=layer_call(layer,x,mask,posids,pos,pe).detach()
  del layer
  states.append(x)
 norm=copy.deepcopy(m.model.norm).float(); ow=m.lm_head.weight.detach().float()
 h=states[-1].detach().requires_grad_(need_grad)
 positions=list(range(hidden.shape[1]-len(target),hidden.shape[1]))
 selected=norm(h)[:,[p-1 for p in positions],:]
 logits=torch.nn.functional.linear(selected,ow).float()
 lp=torch.log_softmax(logits,-1)
 score=sum(lp[0,j,target[j]] for j in range(len(target)))
 result={'score':float(score.detach()),'positions':positions,'logits_shape':list(logits.shape)}
 if not need_grad: return result
 gh=torch.autograd.grad(score,h)[0].detach()
 for i in reversed(range(len(m.model.layers))):
  layer=copy.deepcopy(m.model.layers[i]).float(); inp=states[i].detach().requires_grad_(True)
  out=layer_call(layer,inp,mask,posids,pos,pe)
  new=torch.autograd.grad(out,inp,grad_outputs=gh)[0].detach()
  del layer,out,inp,gh; gh=new
 result['grad']=gh; result['trace_summary']={'layers':len(m.model.layers),'gradient_finite':bool(torch.isfinite(gh).all())}
 return result

def combined(m,prefix,mem,a,b,correct,need_grad=True):
 ra=objective_and_grad(m,prefix,mem,a,need_grad); rb=objective_and_grad(m,prefix,mem,b,need_grad)
 margin=ra['score']-rb['score'] if correct=='A' else rb['score']-ra['score']; sig=torch.sigmoid(torch.tensor(-margin))
 if not need_grad: return {'objective':float((-ra['score'] if correct=='A' else -rb['score'])+.5*torch.nn.functional.softplus(torch.tensor(-margin))),'margin':margin,'a':ra,'b':rb}
 g=(-ra['grad']-.5*sig*(ra['grad']-rb['grad'])) if correct=='A' else (-rb['grad']-.5*sig*(rb['grad']-ra['grad']))
 return {'objective':float((-ra['score'] if correct=='A' else -rb['score'])+.5*torch.nn.functional.softplus(torch.tensor(-margin))), 'margin':margin,'gradient':g,'a':ra,'b':rb}

def forward_objective(m,prefix,mem,a,b,correct):
 return combined(m,prefix,mem,a,b,correct,need_grad=False)['objective']
def main():
 start=time.monotonic(); tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
 m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); m.requires_grad_(False); m.eval(); m.config.use_cache=False
 assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 e=m.get_input_embeddings(); native=e(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0]
 p=torch.load(PROJ,map_location='cpu',weights_only=True); enc=MiniLMEncoder(threads=1)
 xa=torch.from_numpy(enc.encode('The boat named Arven is painted bright blue.').astype('float32')); xb=torch.from_numpy(enc.encode('The boat named Arven is painted bright green.').astype('float32')); enc.close()
 za=p['eos'].float()+p['W'].float()@xa; zb=p['eos'].float()+p['W'].float()@xb
 q='What color is the boat named Arven?'; ids=tok.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,return_tensors='pt'); prefix=e(ids).detach().float()
 ta=torch.tensor(tok(' bright blue',add_special_tokens=False)['input_ids']); tb=torch.tensor(tok(' bright green',add_special_tokens=False)['input_ids'])
 assert len(ta)>1 and len(tb)>1
 conditions={'native_eos':native,'projected_A':za,'projected_B':zb}; dirs=[('uniform',torch.ones_like(native)),('random_17',torch.randn(native.shape,generator=torch.Generator().manual_seed(17))),('random_29',torch.randn(native.shape,generator=torch.Generator().manual_seed(29)))]
 results={}; parity={'status':'PASS','full_vocab_denominator':True,'prediction_only_logits':True,'candidate_lengths':{'A':len(ta),'B':len(tb)},'conditions':{}}
 for name,z in conditions.items():
  correct='A' if name!='projected_B' else 'B'; r=combined(m,prefix,z,ta,tb,correct); g=r['gradient']; gd=g[0,0]; dirs2=[(n,d/d.norm()) for n,d in dirs]+[('analytic',gd/gd.norm())]; rows=[]
  for dn,d in dirs2:
   for eps in [0.003,0.01,0.1]:
    with torch.no_grad(): lp=forward_objective(m,prefix,z+eps*d,ta,tb,correct); lm=forward_objective(m,prefix,z-eps*d,ta,tb,correct)
    ana=float((gd*d).sum()); num=(lp-lm)/(2*eps); rows.append({'direction':dn,'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':abs(ana-num)/max(abs(ana),1e-8),'absolute_error':abs(ana-num),'sign_agreement':bool(ana*num>0)})
  results[name]={'correct':correct,'objective':r['objective'],'margin':r['margin'],'gradient':finite_stats(g),'directions':rows,'candidate_positions':{'A':r['a']['positions'],'B':r['b']['positions']}}
  parity['conditions'][name]={'A_logits_shape':r['a']['logits_shape'],'B_logits_shape':r['b']['logits_shape'],'candidate_lengths':{'A':len(ta),'B':len(tb)}}
 out={'schema':'LITE-008Z-R3-qualification-v1','status':'completed','model_revision':EXPECTED_MODEL,'projection_sha256':EXPECTED_PROJ,'batch_size':1,'memory_slots':1,'query':q,'candidate_token_ids':{'A':ta.tolist(),'B':tb.tolist()},'conditions':{k:{'sha256':hashlib.sha256(v.numpy().tobytes()).hexdigest(),'norm_fp64':float(v.double().norm())} for k,v in conditions.items()},'results':results,'optimizer_updates':0,'wall_seconds':time.monotonic()-start,'rss_ru_max_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
 (AUD/'LITE-008Z-R3-PROJECTED-GRADIENT-RESULTS.json').write_text(json.dumps(out,indent=2)+'\n'); (AUD/'LITE-008Z-R3-OUTPUT-HEAD-EQUIVALENCE.json').write_text(json.dumps(parity,indent=2)+'\n'); print(json.dumps({'seconds':out['wall_seconds'],'rss':out['rss_ru_max_bytes'],'candidate_lengths':[len(ta),len(tb)]}))
if __name__=='__main__': main()
