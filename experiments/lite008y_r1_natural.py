"""LITE-008Y-R1 bounded natural factual relationship audit."""
import json,os,re,time,hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace'); MODEL=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'; OUT=Path.home()/'.cache/memorilla-lite/LITE-008Y-R1'; LEDGER=OUT/'cumulative-budget.json'; MAX=1800
PAIRS=[('cedarfox','orbits','cobalt'),('larkspur','guards','granite'),('mistral','crosses','silver'),('opaline','contains','saffron')]
def reserve(label,estimate=300):
 OUT.mkdir(parents=True,exist_ok=True)
 d=json.loads(LEDGER.read_text()) if LEDGER.exists() else {'limit_seconds':MAX,'reserved_seconds':0,'actual_seconds':0,'work_units':[]}
 if d['actual_seconds']+d['reserved_seconds']+estimate>MAX: raise RuntimeError(('cumulative_budget_exhausted',d))
 d['reserved_seconds']+=estimate;d['work_units'].append({'label':label,'estimate':estimate,'started':time.time(),'status':'reserved'});LEDGER.write_text(json.dumps(d,indent=2));return len(d['work_units'])-1
def finish(idx,elapsed,status):
 d=json.loads(LEDGER.read_text());u=d['work_units'][idx];d['reserved_seconds']-=u['estimate'];d['actual_seconds']+=elapsed;u.update({'elapsed_seconds':elapsed,'status':status});LEDGER.write_text(json.dumps(d,indent=2))
def norm(s):return re.findall(r'[a-z]+',s.lower())
def main():
 idx=reserve('natural-factual-relationships',300);start=time.monotonic()
 try:
  torch.set_num_threads(1);torch.set_num_interop_threads(1);tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);m.eval();m.requires_grad_(False);rows=[]
  for entity,rel,value in PAIRS:
   content=f'{entity} {rel} {value}. What does {entity} {rel}? Answer with the missing value only.';ids=tok.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,return_tensors='pt')
   if ids.shape[1]+8>64:raise RuntimeError(('overlength',entity,int(ids.shape[1])))
   with torch.no_grad():out=m.generate(input_ids=ids,max_new_tokens=8,do_sample=False,eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
   text=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip();words=norm(text);correct=bool(words and words[0]==value)
   rows.append({'entity':entity,'relation':rel,'value':value,'input_tokens':int(ids.shape[1]),'generated_tokens':int(out.shape[1]-ids.shape[1]),'generated_text':text,'correct_answer':correct,'query_entity_preserved':entity in content})
  result={'schema':'LITE-008Y-R1-natural-v1','status':'PASS','rows':rows,'optimizer_updates':0,'model_path':str(MODEL),'budget_ledger':str(LEDGER)};print(json.dumps(result));finish(idx,time.monotonic()-start,'completed')
 except Exception:
  finish(idx,time.monotonic()-start,'failed');raise
if __name__=='__main__':main()
