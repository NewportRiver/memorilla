from __future__ import annotations
import json,os,resource,time,hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]; AUD=ROOT/'docs/memorilla-lite/audits'; HOME=Path.home()
MODEL=HOME/'.cache/memorilla-lite/LITE-008Y/model'; PROJ=HOME/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'
EXPECTED_MODEL='12fd25f77366fa6b3b4b768ec3050bf629380bac'; EXPECTED_PROJ='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1); start=time.monotonic()
 meta=json.load(open(MODEL/'download-complete.json')); assert meta['revision']==EXPECTED_MODEL
 assert sha(PROJ)==EXPECTED_PROJ
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
 model.requires_grad_(False); model.eval(); model.config.use_cache=False
 assert all(not p.requires_grad for p in model.parameters())
 question='What color is the boat named Arven? Answer with one word.'
 ids=tok.apply_chat_template([{'role':'user','content':question}],add_generation_prompt=True,return_tensors='pt')
 assert ids.shape[0]==1
 emb=model.get_input_embeddings(); native=emb(ids)
 # True native-token-ID path and equivalent inputs_embeds path, no memory slot.
 with torch.no_grad():
  a=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
  b=model(inputs_embeds=native,attention_mask=torch.ones_like(ids),use_cache=False).logits
 parity={'mode_a':'input_ids','mode_b':'inputs_embeds','batch_size':1,'sequence_length':int(ids.shape[1]),'max_abs_logit_difference':float((a.float()-b.float()).abs().max()),'tolerance':0.02}
 parity['passed']=parity['max_abs_logit_difference']<=parity['tolerance']; assert parity['passed']
 # Dedicated prefix slot; answer target is teacher-forced only and never encoder/query input.
 memory=torch.zeros((1,1,native.shape[-1]),dtype=torch.float32,requires_grad=True)
 prefix=torch.cat([memory,native.float()],dim=1)
 mask=torch.ones((1,prefix.shape[1]),dtype=torch.long)
 target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'],dtype=torch.long); assert target.numel()>0 and target.numel()<=2
 out=model(inputs_embeds=prefix.to(torch.bfloat16),attention_mask=mask,use_cache=False)
 logits=out.logits[:,-1,:].float(); loss=torch.nn.functional.cross_entropy(logits,target[:1])
 grad=torch.autograd.grad(loss,memory,allow_unused=False)[0]
 assert torch.isfinite(grad).all() and float(grad.float().norm())>0
 # bounded directional finite difference in FP32 external master with BF16 decoder boundary.
 direction=torch.ones_like(memory); direction/=direction.norm(); eps=0.5
 with torch.no_grad():
  lp=torch.nn.functional.cross_entropy(model(inputs_embeds=torch.cat([memory.detach()+eps*direction,native.float()],1).to(torch.bfloat16),attention_mask=mask,use_cache=False).logits[:,-1,:].float(),target[:1])
  lm=torch.nn.functional.cross_entropy(model(inputs_embeds=torch.cat([memory.detach()-eps*direction,native.float()],1).to(torch.bfloat16),attention_mask=mask,use_cache=False).logits[:,-1,:].float(),target[:1])
 analytic=float((grad.float()*direction).sum()); numeric=float((lp-lm)/(2*eps)); rel=abs(analytic-numeric)/max(abs(analytic),1e-4)
 result={'schema':'LITE-008Z-gradient-gate-v1','status':'PASS' if rel<=0.25 else 'FAIL','model_revision':EXPECTED_MODEL,'projection_sha256':EXPECTED_PROJ,'parity':parity,'batch_size':1,'memory_slots':1,'sequence_length':int(prefix.shape[1]),'target_length':int(target.numel()),'answer_loss':float(loss),'gradient_shape':list(grad.shape),'gradient_norm':float(grad.float().norm()),'gradient_finite':bool(torch.isfinite(grad).all()),'decoder_parameters_frozen':all(not p.requires_grad for p in model.parameters()),'decoder_grads_absent':all(p.grad is None for p in model.parameters()),'finite_difference':{'epsilon':eps,'analytic':analytic,'numeric':numeric,'relative_error':rel,'tolerance':0.25},'optimizer_updates':0,'wall_seconds':time.monotonic()-start,'rss_ru_max_bytes':rss()}
 assert result['status']=='PASS'
 (AUD/'LITE-008Z-NUMERICAL-GRADIENT-QUALIFICATION.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
if __name__=='__main__': main()
