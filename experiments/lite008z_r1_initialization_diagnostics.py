from __future__ import annotations
import copy,hashlib,json,math,resource,sys,time
from pathlib import Path
import torch
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.models.llama.modeling_llama import create_causal_mask
from lite.encoder.onnx_encoder import MiniLMEncoder
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
AUD=ROOT/'docs/memorilla-lite/audits'; BASE=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def finite_stats(x):
 y=x.float();return {'norm':float(torch.linalg.vector_norm(y).double()),'max_abs':float(y.abs().max()),'finite':bool(torch.isfinite(y).all()),'nan_count':int(torch.isnan(y).sum()),'inf_count':int(torch.isinf(y).sum()),'element_count':y.numel()}
def safe(v):
 if isinstance(v,float) and not math.isfinite(v): return 'NaN' if math.isnan(v) else ('Infinity' if v>0 else '-Infinity')
 if isinstance(v,dict): return {k:safe(x) for k,x in v.items()}
 if isinstance(v,list): return [safe(x) for x in v]
 return v
def setup_masks(m,h):
 n=h.shape[1];pos=torch.arange(n);posids=pos[None,:];mask=create_causal_mask(config=m.config,input_embeds=h,attention_mask=torch.ones((1,n),dtype=torch.long),cache_position=pos,past_key_values=None,position_ids=posids);pe=m.model.rotary_emb(h,posids);return posids,pos,mask,pe
def layer_call(l,h,mask,posids,pos,pe):return l(h,attention_mask=mask,position_ids=posids,position_embeddings=pe,use_cache=False,cache_position=pos)
def trace_forward(m,h):
 posids,pos,mask,pe=setup_masks(m,h);states=[h];rows=[];x=h
 for i in range(len(m.model.layers)):
  l=copy.deepcopy(m.model.layers[i]).float(); before=x
  with torch.no_grad(): x=layer_call(l,x,mask,posids,pos,pe).detach()
  rmsden=float(torch.sqrt(torch.mean(before[:,0,:].float()**2)+m.config.rms_norm_eps))
  rows.append({'layer':i+1,'input_memory':finite_stats(before[:,0,:]),'rmsnorm_denominator':rmsden,'residual_norm':float(torch.linalg.vector_norm((x-before).float()).double()),'post_memory':finite_stats(x[:,0,:])});states.append(x);del l
 return states,rows,(mask,posids,pos,pe)
def loss_from(m,h,target):
 norm=copy.deepcopy(m.model.norm).float();ow=m.lm_head.weight.detach().float(); logits=torch.nn.functional.linear(norm(h)[:,-1,:],ow).float();return torch.nn.functional.cross_entropy(logits,target),logits
def vjp_trace(m,states,ctx,target):
 mask,posids,pos,pe=ctx;loss,logits=loss_from(m,states[-1],target);gh=torch.autograd.grad(loss,states[-1].detach().requires_grad_(True),allow_unused=False)[0] if False else None
 # Recreate final state leaf for valid final-loss VJP.
 final=states[-1].detach().requires_grad_(True);loss,logits=loss_from(m,final,target);gh=torch.autograd.grad(loss,final)[0].detach(); rows=[]
 for i in reversed(range(len(m.model.layers))):
  l=copy.deepcopy(m.model.layers[i]).float(); inp=states[i].detach().requires_grad_(True); out=layer_call(l,inp,mask,posids,pos,pe); incoming=finite_stats(gh); outg=torch.autograd.grad(out,inp,grad_outputs=gh,allow_unused=False)[0].detach(); outgoing=finite_stats(outg); ratio=float(outg.float().double().norm()/max(gh.float().double().norm(),1e-300)); rows.append({'layer':i+1,'incoming_vjp':incoming,'outgoing_vjp':outgoing,'memory_gradient_norm':float(torch.linalg.vector_norm(outg[:,0,:].float()).double()),'amplification_ratio':ratio});gh=outg;del l,inp,out
 rows.reverse();return {'loss':float(loss),'target_probability':float(torch.softmax(logits,dim=-1)[0,target[0]]),'rows':rows,'gradient':finite_stats(gh)}
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.monotonic();assert sha(PROJ)==EXPECTED_PROJ and json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 # Capture Base EOS separately; decoder weights under test remain Instruct.
 bm=AutoModelForCausalLM.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);bm.requires_grad_(False);be=bm.get_input_embeddings()(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];del bm
 question='What color is the boat named Arven? Answer with one word.';ids=tok.apply_chat_template([{'role':'user','content':question}],add_generation_prompt=True,return_tensors='pt');native=m.get_input_embeddings()(ids).detach().float();ie=m.get_input_embeddings()(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];p=torch.load(PROJ,map_location='cpu',weights_only=True);W=p['W'].float();bx=p['eos'].float();enc=MiniLMEncoder(threads=1);x=torch.from_numpy(enc.encode('The boat named Arven is painted blue.').astype('float32'));enc.close();zbase=bx+W@x;zinstr=ie+W@x;rand=torch.randn_like(ie,generator=torch.Generator().manual_seed(8191));rand=rand/rand.norm()*ie.norm();conds={'zero':torch.zeros_like(ie),'native_instruct_eos':ie,'base_eos':be,'norm_matched_random':rand,'projected_base_eos':zbase,'projected_instruct_eos':zinstr};target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'][:1]); allf={};allv={}
 for name,slot in conds.items():
  h=torch.cat([slot.view(1,1,-1),native],1);states,fr,ctx=trace_forward(m,h);allf[name]=fr;allv[name]=vjp_trace(m,states,ctx,target)
 out={'schema':'LITE-008Z-R1-initialization-diagnostics-v1','status':'completed','model_revision':EXPECTED_MODEL,'projection_sha256':EXPECTED_PROJ,'question':question,'prompt_token_ids':ids[0].tolist(),'prompt_contains_evidence':False,'batch_size':1,'memory_slots':1,'conditions':{k:{'input':finite_stats(v),'sha256':hashlib.sha256(v.numpy().tobytes()).hexdigest()} for k,v in conds.items()},'forward':allf,'vjp':allv,'decoder_parameters_frozen':all(not p.requires_grad for p in m.parameters()),'optimizer_updates':0,'rss_ru_max_bytes':rss(),'wall_seconds':time.monotonic()-start};(AUD/'LITE-008Z-R1-INITIALIZATION-COMPARISON.json').write_text(json.dumps(safe(out),indent=2,allow_nan=False)+'\n');(AUD/'LITE-008Z-R1-FORWARD-STATE-DIAGNOSTICS.json').write_text(json.dumps(safe({'schema':'LITE-008Z-R1-forward-state-v1','conditions':allf,'status':'completed'}),indent=2,allow_nan=False)+'\n');(AUD/'LITE-008Z-R1-FULL-DEPTH-VJP-TRACE.json').write_text(json.dumps(safe({'schema':'LITE-008Z-R1-full-depth-vjp-v1','conditions':allv,'status':'completed'}),indent=2,allow_nan=False)+'\n');print(json.dumps({'seconds':out['wall_seconds'],'rss':out['rss_ru_max_bytes'],'conditions':list(conds)}))
if __name__=='__main__':main()
