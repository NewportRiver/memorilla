import json, hashlib, math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lite.encoder.onnx_encoder import MiniLMEncoder
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'; PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'; MAN=Path.cwd()/'docs/memorilla-lite/audits/LITE-008W-R2-DATASET-MANIFEST.json'
torch.set_num_threads(1); torch.set_num_interop_threads(1)
tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.eval(); model.requires_grad_(False)
obj=torch.load(PROJ,weights_only=True,map_location='cpu'); enc=MiniLMEncoder(threads=1)
rows=[r for r in json.loads(MAN.read_text())['rows'] if r['partition']=='independent_development']
def shat(a): return hashlib.sha256(a).hexdigest()
def score(q,a,b,external=None):
 e=tok(q+' Answer:',return_tensors='pt',truncation=True,max_length=32); ids=e['input_ids']; hidden=model.get_input_embeddings()(ids).float()
 if external is not None: hidden[:,0,:]=external
 with torch.no_grad(): logits=model(inputs_embeds=hidden.to(model.dtype),attention_mask=e['attention_mask'],use_cache=False).logits.float()[0,-1]
 ia=tok(' '+a,add_special_tokens=False)['input_ids']; ib=tok(' '+b,add_special_tokens=False)['input_ids']
 if len(ia)!=1 or len(ib)!=1: raise RuntimeError('candidate tokenization')
 lse=torch.logsumexp(logits,dim=0); return {'input_ids':ids[0].tolist(),'prediction_position':int(ids.shape[1]-1),'a_token_id':ia[0],'b_token_id':ib[0],'a_logit':float(logits[ia[0]]),'b_logit':float(logits[ib[0]]),'margin_a_minus_b':float(logits[ia[0]]-logits[ib[0]]),'a_nll':float(lse-logits[ia[0]]),'b_nll':float(lse-logits[ib[0]]),'greedy_id':int(logits.argmax()),'finite':bool(torch.isfinite(logits).all())}
recs=[]
for r in rows:
 a,b=r['answer_a'],r['answer_b']; fa,fb=r['evidence_a'],r['evidence_b']; xa=enc.encode(fa); xb=enc.encode(fb); za=obj['eos']+obj['W']@torch.tensor(xa,dtype=torch.float32); zb=obj['eos']+obj['W']@torch.tensor(xb,dtype=torch.float32); zero=torch.zeros_like(za)
 variants={'relevant_a':score(r['query'],a,b,za),'counterfactual_b':score(r['query'],a,b,zb),'query_only':score(r['query'],a,b,None),'genuine_zero':score(r['query'],a,b,zero),'same_answer_wrong_entity':score(r['query']+' Record unrelated_wdev stores value '+a+'.',a,b,None)}
 recs.append({'id':r['id'],'query_sha256':shat(r['query'].encode()),'evidence_a_sha256':shat(fa.encode()),'evidence_b_sha256':shat(fb.encode()),'feature_a_sha256':shat(xa.astype('<f4').tobytes()),'feature_b_sha256':shat(xb.astype('<f4').tobytes()),'latent_a_norm':float(za.norm()),'latent_b_norm':float(zb.norm()),'variants':variants,'soft_prompt':'UNAVAILABLE'})
enc.close(); print(json.dumps({'status':'PASS','case_count':len(recs),'rows':recs,'optimizer_updates':0,'protected_final_holdout_accessed':False,'projection_fits':0}))
