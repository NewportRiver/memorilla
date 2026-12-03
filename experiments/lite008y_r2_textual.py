import json,re,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from experiments.lite008y_r2_scoring import Fact,score_answer,score_continuation
M=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'; OUT=Path.home()/'.cache/memorilla-lite/LITE-008Y-R2'; DATA=Path('/data/data/com.termux/files/home/memorilla-lite-workspace/docs/memorilla-lite/audits/LITE-008Y-R2-DATASET-MANIFEST.json')
def messages(row,value=None,query_only=False,wrong_entity=None):
 e=wrong_entity or row['entity']; c='' if query_only else f"The {row['subject']} named {row['entity']} {row['relation']} {value}. "
 return [{'role':'user','content':c+row['question'].format(entity=e)}]
def run(m,t,row,value,query_only=False,wrong_entity=None,generate=False):
 ids=t.apply_chat_template(messages(row,value,query_only,wrong_entity),add_generation_prompt=True,return_tensors='pt')
 if ids.shape[1]+8>64: raise RuntimeError(('overlength',row['id'],int(ids.shape[1])))
 fact=Fact(row['entity'],row['relation'],value or row['a'])
 ca=t(' '+row['a'],add_special_tokens=False)['input_ids'];cb=t(' '+row['b'],add_special_tokens=False)['input_ids']
 with torch.no_grad():
  la=score_continuation(m,t,ids,ca);lb=score_continuation(m,t,ids,cb)
  out={'input_tokens':int(ids.shape[1]),'candidate_a':la,'candidate_b':lb,'margin_a_minus_b':la['log_probability']-lb['log_probability'],'query_entity':row['entity'],'wrong_entity':wrong_entity}
  if generate:
   gen=m.generate(input_ids=ids,max_new_tokens=8,do_sample=False,eos_token_id=t.eos_token_id,pad_token_id=t.eos_token_id)
   text=t.decode(gen[0,ids.shape[1]:],skip_special_tokens=True).strip();out.update({'generated_text':text,'generated_tokens':int(gen.shape[1]-ids.shape[1]),'scored_answer':score_answer(text,fact)})
 return out
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);t=AutoTokenizer.from_pretrained(str(M),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(M),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);m.eval();m.requires_grad_(False);d=json.load(open(DATA));rows=[]
 for r in d['evaluation']:
  dirs=[]
  for target,other,di in [(r['a'],r['b'],'A'),(r['b'],r['a'],'B')]:
   rel=run(m,t,r,target,generate=True);cf=run(m,t,r,other,generate=True);q=run(m,t,r,None,query_only=True);same=run(m,t,r,target,wrong_entity=r['wrong_entity']);opp=run(m,t,r,other,wrong_entity=r['wrong_entity'])
   dirs.append({'direction':di,'target':target,'other':other,'relevant':rel,'counterfactual':cf,'query_only':q,'unrelated_same':same,'unrelated_opposite':opp})
  rows.append({'id':r['id'],'entity':r['entity'],'relation':r['relation'],'directions':dirs})
 print(json.dumps({'schema':'LITE-008Y-R2-textual-v1','status':'PASS','evaluation':rows,'optimizer_updates':0,'model_path':str(M),'max_total_tokens':64,'max_new_tokens':8}))
if __name__=='__main__':main()
