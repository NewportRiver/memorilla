import json, math, hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'
torch.set_num_threads(1); torch.set_num_interop_threads(1)
pairs=[
 {'id':'r4_cal_01','query':'Which value belongs to record amber_01?','a':'cedar','b':'marble','relevant':'Record amber_01 stores value cedar.','counterfactual':'Record amber_01 stores value marble.','unrelated_a':'Record cobalt_07 stores value cedar.','unrelated_b':'Record cobalt_07 stores value marble.','unrelated_neither':'Record cobalt_07 stores value birch.'},
 {'id':'r4_cal_02','query':'Which value belongs to record bronze_02?','a':'marble','b':'cedar','relevant':'Record bronze_02 stores value marble.','counterfactual':'Record bronze_02 stores value cedar.','unrelated_a':'Record delta_08 stores value marble.','unrelated_b':'Record delta_08 stores value cedar.','unrelated_neither':'Record delta_08 stores value birch.'},
 {'id':'r4_cal_03','query':'Which value belongs to record ivory_03?','a':'birch','b':'cedar','relevant':'Record ivory_03 stores value birch.','counterfactual':'Record ivory_03 stores value cedar.','unrelated_a':'Record slate_09 stores value birch.','unrelated_b':'Record slate_09 stores value cedar.','unrelated_neither':'Record slate_09 stores value marble.'},
 {'id':'r4_cal_04','query':'Which value belongs to record jade_04?','a':'cedar','b':'birch','relevant':'Record jade_04 stores value cedar.','counterfactual':'Record jade_04 stores value birch.','unrelated_a':'Record pearl_10 stores value cedar.','unrelated_b':'Record pearl_10 stores value birch.','unrelated_neither':'Record pearl_10 stores value marble.'},
]
tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
model.eval(); model.requires_grad_(False)
def score(text,a,b):
 enc=tok(text+' Answer:',return_tensors='pt',truncation=True,max_length=32)
 ia=tok(' '+a,add_special_tokens=False)['input_ids']; ib=tok(' '+b,add_special_tokens=False)['input_ids']
 if len(ia)!=1 or len(ib)!=1: raise RuntimeError(('candidate_not_single_token',a,ia,b,ib))
 with torch.no_grad(): logits=model(**enc,use_cache=False).logits.float()[0,-1]
 lse=torch.logsumexp(logits,dim=0); ca,cb=float(logits[ia[0]]),float(logits[ib[0]])
 return {'input_ids':enc['input_ids'][0].tolist(),'attention_mask':enc['attention_mask'][0].tolist(),'prediction_position':int(enc['input_ids'].shape[1]-1),'a_token_id':ia[0],'b_token_id':ib[0],'a_logit':ca,'b_logit':cb,'margin_a_minus_b':ca-cb,'a_nll':float(lse-ca),'b_nll':float(lse-cb),'greedy_id':int(logits.argmax()),'greedy_a':int(logits.argmax())==ia[0],'greedy_b':int(logits.argmax())==ib[0]}
rows=[]
for p in pairs:
 variants={'query_only':p['query'],'relevant':p['query']+' '+p['relevant'],'counterfactual':p['query']+' '+p['counterfactual'],'unrelated_a':p['query']+' '+p['unrelated_a'],'unrelated_b':p['query']+' '+p['unrelated_b'],'unrelated_neither':p['query']+' '+p['unrelated_neither']}
 rows.append({'id':p['id'],'a':p['a'],'b':p['b'],'scores':{k:score(v,p['a'],p['b']) for k,v in variants.items()}})
print(json.dumps({'status':'PASS','pairs':rows,'pair_count':len(rows),'forward_count':len(rows)*6,'optimizer_updates':0,'parameters_frozen':all(not p.requires_grad for p in model.parameters()),'protected_final_holdout_accessed':False}))
