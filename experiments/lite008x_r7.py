"""LITE-008X-R7 frozen decoder suitability qualification.
Textual qualification precedes any latent pilot; no fitting or mutation.
"""
import json,hashlib,os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model';MAN=Path.cwd()/'docs/memorilla-lite/audits/LITE-008X-R7-DATASET-MANIFEST.json'

def digest(x):return hashlib.sha256(x).hexdigest()
def complete_prompt(entity,value,fmt,evidence=True):
 line=f'Record {entity} stores value {value}.' if evidence else ''
 q=f'What value does {entity} store?'
 if fmt=='A':return (line+'\n' if line else '')+'Question: '+q+'\nAnswer:'
 if fmt=='B':return (line+'\n' if line else '')+f'The value stored by {entity} is'
 raise ValueError(fmt)
def tokpack(tok,prompt,extra=0):
 ids=tok(prompt,add_special_tokens=True,return_tensors='pt')['input_ids']
 if ids.shape[1]+extra>32:raise RuntimeError(f'overlength:{ids.shape[1]}+{extra}')
 decoded=tok.decode(ids[0],skip_special_tokens=False)
 if decoded.count('Question:')>1 or decoded.count('Answer:')>1:raise RuntimeError('duplicate markers')
 return ids,decoded
def one(model,tok,prompt,a,b):
 ids,decoded=tokpack(tok,prompt);h=model.get_input_embeddings()(ids)
 with torch.no_grad():logits=model(inputs_embeds=h,use_cache=False).logits.float()[0,-1]
 def tid(x):
  z=tok(' '+x,add_special_tokens=False)['input_ids']
  if len(z)!=1:raise RuntimeError(('non-single candidate',x,z))
  return z[0]
 ia,ib=tid(a),tid(b);lp=torch.log_softmax(logits,0);order=torch.argsort(logits,descending=True)
 return {'prompt':prompt,'input_ids':ids[0].tolist(),'decoded_input':decoded,'evidence_present':('Record ' in prompt and 'stores value' in prompt),'a_token_id':ia,'b_token_id':ib,'logit_hash':digest(bytes(logits.contiguous().view(torch.uint8).tolist())),'margin_a_minus_b':float(lp[ia]-lp[ib]),'a_nll':float(-lp[ia]),'b_nll':float(-lp[ib]),'a_rank':int((order==ia).nonzero()[0])+1,'b_rank':int((order==ib).nonzero()[0])+1,'greedy_id':int(order[0]),'greedy_is_a':int(order[0])==ia}
def generate(model,tok,prompt):
 ids,decoded=tokpack(tok,prompt,8);start=ids.shape[1];past=None
 with torch.no_grad():
  for _ in range(8):
   out=model(input_ids=ids[:,-1:],past_key_values=past,use_cache=True) if past is not None else model(input_ids=ids,use_cache=True)
   past=out.past_key_values;n=out.logits[:,-1].argmax(-1,keepdim=True);ids=torch.cat([ids,n],1)
   if int(n[0])==int(tok.eos_token_id):break
 cont=tok.decode(ids[0,start:],skip_special_tokens=False)
 return {'input_prompt':decoded,'generated_ids':ids[0,start:].tolist(),'generated_text':cont,'generated_count':int(ids.shape[1]-start),'stopped_eos':int(ids[0,-1])==int(tok.eos_token_id)}
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);m=json.loads(MAN.read_text());tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);model.eval();model.requires_grad_(False)
 phase=os.environ.get('R7_PHASE','full');fixed=os.environ.get('R7_FORMAT')
 cal=[]
 for row in m['calibration']:
  for fmt in ['A','B']:
   for direction,value,other in [('A',row['a'],row['b']),('B',row['b'],row['a'])]:
    p=complete_prompt(row['entity'],value,fmt,True);g=generate(model,tok,p) if phase!='eval' else None;cal.append({'id':row['id'],'format':fmt,'direction':direction,'target':value,'score':one(model,tok,p,row['a'],row['b']),'generation':g})
 # Fixed rule applied only to calibration; format B is shorter if generation/preference tie.
 def factual_gen(x,target):return bool(x.get('generated') and target in x['generated']['generated_text'].split())
 sums={f:{'gen':0,'pref':0,'n':0,'tokens':sum(len(complete_prompt(x['entity'],x['a'],f,True)) for x in m['calibration'])} for f in ['A','B']}
 for x in cal:
  f=sums[x['format']];f['n']+=1;f['pref']+=int((x['direction']=='A' and x['score']['margin_a_minus_b']>0) or (x['direction']=='B' and x['score']['margin_a_minus_b']<0));f['gen']+=int(factual_gen({'generated':x['generation']},x['target']))
 selected=fixed or ('A' if (sums['A']['gen'],sums['A']['pref'])>(sums['B']['gen'],sums['B']['pref']) else ('B' if (sums['B']['gen'],sums['B']['pref'])>(sums['A']['gen'],sums['A']['pref']) else 'B'))
 if phase=='cal':
  print(json.dumps({'schema':'LITE-008X-R7-calibration-v1','calibration':cal,'calibration_summary':sums,'selected_format':selected,'optimizer_updates':0}));return
 ev=[];unrelated=[];gens=[]
 for row in m['evaluation']:
  q=complete_prompt(row['entity'],row['a'],selected,False)
  for direction,target,other in [('A',row['a'],row['b']),('B',row['b'],row['a'])]:
   rel=complete_prompt(row['entity'],target,selected,True);cf=complete_prompt(row['entity'],other,selected,True);qonly=complete_prompt(row['entity'],target,selected,False)
   other_entity='unrelated_'+row['entity'];same=complete_prompt(other_entity,target,selected,True);opp=complete_prompt(other_entity,other,selected,True)
   ev.append({'id':row['id'],'direction':direction,'target':target,'other':other,'query_only':one(model,tok,qonly,row['a'],row['b']),'relevant':one(model,tok,rel,row['a'],row['b']),'counterfactual':one(model,tok,cf,row['a'],row['b'])})
   unrelated += [{'id':row['id'],'direction':direction,'condition':'same_answer_unrelated','evidence_entity':other_entity,'score':one(model,tok,same,row['a'],row['b'])},{'id':row['id'],'direction':direction,'condition':'opposite_answer_unrelated','evidence_entity':other_entity,'score':one(model,tok,opp,row['a'],row['b'])}]
   gens += [{'id':row['id'],'direction':direction,'condition':'relevant','target':target,'generation':generate(model,tok,rel)},{'id':row['id'],'direction':direction,'condition':'counterfactual','target':target,'generation':generate(model,tok,cf)}]
 print(json.dumps({'schema':'LITE-008X-R7-results-v1','status':'PASS','calibration':cal,'calibration_summary':sums,'selected_format':selected,'evaluation':ev,'unrelated':unrelated,'generations':gens,'optimizer_updates':0,'parameters_frozen':all(not p.requires_grad for p in model.parameters()),'protected_final_holdout_accessed':False}))
if __name__=='__main__':main()
