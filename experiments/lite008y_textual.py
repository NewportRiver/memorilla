import json,re,sys,time,os
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
M=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'; MAN=Path('/data/data/com.termux/files/home/memorilla-lite-workspace/docs/memorilla-lite/audits/LITE-008Y-DATASET-MANIFEST.json')
def prompt(entity,evidence,query_only=False):
 s=(f'Record {entity} stores value {evidence}. ' if evidence else '')+f'What value does {entity} store? Answer with the value only.'
 return [{'role':'user','content':s}]
def run(model,tok,messages,target,do_gen=True):
 ids=tok.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt')
 if ids.shape[1]+8>64:raise RuntimeError(('overlength',int(ids.shape[1])))
 with torch.no_grad():
  logits=model(input_ids=ids,use_cache=False).logits[0,-1].float(); lp=torch.log_softmax(logits,dim=-1)
  ta=tok(' '+target,add_special_tokens=False)['input_ids'];tb=[]
  def first(ids):return ids[0]
  a=first(ta);rank=int((logits>logits[a]).sum());
  if do_gen:
   out=model.generate(input_ids=ids,max_new_tokens=8,do_sample=False,eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
   text=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip(); words=re.findall(r'[A-Za-z]+',text.lower());
   valid=bool(words and words[0]==target.lower() and not any(w in words[1:] for w in ['not','unknown','cannot']))
  else: out=ids; text='';valid=False
  return {'input_text':tok.decode(ids[0],skip_special_tokens=False),'input_tokens':int(ids.shape[1]),'target_token_id':int(a),'target_logprob':float(lp[a]),'target_rank':rank,'generated_text':text,'generated_tokens':int(out.shape[1]-ids.shape[1]) if do_gen else 0,'correct_generation':valid,'generation_executed':do_gen}
def main():
 torch.set_num_threads(1); torch.set_num_interop_threads(1);tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,use_fast=True);model=AutoModelForCausalLM.from_pretrained(str(M),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);model.eval();model.requires_grad_(False);d=json.load(open(MAN));phase=os.environ.get('Y_PHASE','full')
 def collect(row):
  out=[]
  for direction,target,other in [('A',row['a'],row['b']),('B',row['b'],row['a'])]:
   rel=run(model,tok,prompt(row['entity'],target),target);cf=run(model,tok,prompt(row['entity'],other),target);q=run(model,tok,prompt(row['entity'],None,True),target,False);same=run(model,tok,prompt(row['entity']+'other',target),target,False);opp=run(model,tok,prompt(row['entity']+'other',other),target,False);none=run(model,tok,prompt(row['entity']+'other',None,True),target,False)
   out.append({'id':row['id'],'direction':direction,'target':target,'other':other,'relevant':rel,'counterfactual':cf,'query_only':q,'unrelated_same':same,'unrelated_opposite':opp,'unrelated_none':none})
  return out
 calrows=d['calibration'][int(os.environ['Y_INDEX']) : int(os.environ['Y_INDEX'])+1] if 'Y_INDEX' in os.environ else d['calibration']
 cal=[x for r in calrows for x in collect(r)] if phase in ('full','cal') else []
 evrows=d['evaluation'][int(os.environ['Y_INDEX']) : int(os.environ['Y_INDEX'])+1] if 'Y_INDEX' in os.environ else d['evaluation']
 ev=[x for r in evrows for x in collect(r)] if phase in ('full','eval') else []
 print(json.dumps({'schema':'LITE-008Y-textual-v1','status':'PASS','phase':phase,'calibration':cal,'evaluation':ev,'optimizer_updates':0,'model_path':str(M),'max_total_tokens':64,'max_new_tokens':8}))
if __name__=='__main__':main()
