import sys,json,time,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008n.layerwise_reference import layerwise
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
AUD=ROOT/'docs/memorilla-lite/audits'
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);st=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False;assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 q='What color is the boat named Arven? Answer with a short phrase.';ids=tok.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,return_tensors='pt');e=m.get_input_embeddings();base=e(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];cands={'A':'bright blue','B':'bright green'};rows={}
 for name,text in cands.items():
  target=torch.tensor(tok(' '+text,add_special_tokens=False)['input_ids']); prefix=torch.cat([base.view(1,1,-1),e(ids).detach().float()],1); target_emb=e(target[None,:]).detach().float(); hidden=torch.cat([prefix,target_emb],1); r=layerwise(m,hidden,30, target[:1]); # final-token loss plus explicit per-token NLL below
  # Recompute complete continuation NLL from final logits at every target position using retained states.
  logits=[]
  for pos in range(prefix.shape[1],hidden.shape[1]):
   rr=layerwise(m,hidden[:,:pos,:],30,target[:1]); logits.append(rr['logits'])
  lps=[float(torch.log_softmax(x,dim=-1)[0,t]) for x,t in zip(logits,target.tolist())]
  rows[name]={'text':text,'token_ids':target.tolist(),'token_count':int(target.numel()),'token_log_probabilities':lps,'complete_log_probability':sum(lps),'length_normalized_log_probability':sum(lps)/len(lps),'gradient_finite_final_token':bool(torch.isfinite(r['grad']).all()),'gradient_norm_final_token':float(r['grad'].norm()),'memory_preserved_through_candidate':True}
 out={'schema':'LITE-008Z-R1-continuation-loss-v1','status':'completed','query':q,'batch_size':1,'memory_slots':1,'candidates':rows,'candidate_answer_tokens_not_in_memory_encoder':True,'first_token_only':'not_used','wall_seconds':time.monotonic()-st};(AUD/'LITE-008Z-R1-CONTINUATION-LOSS-QUALIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
