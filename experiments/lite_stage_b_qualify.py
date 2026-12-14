"""Bounded prospective Stage B ordinary-text qualification and feature capture."""
from __future__ import annotations
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
MAN=ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-DATASET-MANIFEST.json'
OUT=ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-QUALIFICATION.json'
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'

def sha_bytes(x): return hashlib.sha256(x).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())
def atomic(p,obj):
 p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); os.replace(tmp,p)
def token_ids(tok,text): return tok(text,add_special_tokens=False)['input_ids']
def score(model,tok,prompt,candidate):
 ids=token_ids(tok,prompt); cand=token_ids(tok,candidate)
 if not cand: raise ValueError('empty candidate')
 full=ids+cand
 inp=torch.tensor([full[:-1]],dtype=torch.long)
 with torch.no_grad(): logits=model(input_ids=inp).logits.float()[0]
 lp=torch.log_softmax(logits,dim=-1)
 vals=[float(lp[len(ids)-1+i,tid]) for i,tid in enumerate(cand)]
 return {'logprob':sum(vals),'token_ids':cand,'prefix_token_ids':ids,'positions':list(range(len(ids),len(full))),'sequence_length':len(full),'finite':all(math.isfinite(v) for v in vals)}
def main():
 torch.set_num_threads(1); torch.set_num_interop_threads(1)
 man=json.loads(MAN.read_text()); tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.requires_grad_(False); model.eval()
 rows=[]; rejects=[]; start=time.monotonic()
 for row in man['rows']:
  evidence_results=[]; ok=True
  for side in ('a','b'):
   prompt='Evidence: '+row['evidence_'+side]+'\nQuestion: '+row['query']+'\nAnswer:'
   answers={row['answer_a']:score(model,tok,prompt,' '+row['answer_a']),row['answer_b']:score(model,tok,prompt,' '+row['answer_b'])}
   chosen=row['answer_'+side]; other=row['answer_b' if side=='a' else 'answer_a']
   result={'orientation':side,'prompt':prompt,'prompt_sha256':sha_bytes(prompt.encode()),'correct_answer':chosen,'incorrect_answer':other,'correct':answers[chosen],'incorrect':answers[other],'margin':answers[chosen]['logprob']-answers[other]['logprob'],'passed':answers[chosen]['finite'] and answers[other]['finite'] and answers[chosen]['logprob']>answers[other]['logprob']}
   evidence_results.append(result); ok &= result['passed'] and result['correct']['sequence_length']<=64 and result['incorrect']['sequence_length']<=64
  if not ok: rejects.append({'id':row['id'],'reason':'ordinary_text_competence_or_sequence_limit','results':evidence_results})
  row['candidate_token_ids']={'ordinary_text':{r['orientation']:{'correct':r['correct']['token_ids'],'incorrect':r['incorrect']['token_ids'],'correct_positions':r['correct']['positions'],'incorrect_positions':r['incorrect']['positions']} for r in evidence_results}}
  row['text_competence']={'status':'PASS' if ok else 'REJECTED','results':evidence_results}
  rows.append(row)
 # Encode accepted candidates' factual evidence individually using the pinned ONNX encoder.
 sys.path.insert(0,str(ROOT)); from lite.encoder.onnx_encoder import MiniLMEncoder
 enc=MiniLMEncoder(threads=1); feats={}; encid=enc.identity()
 for row in rows:
  if row['text_competence']['status']!='PASS': continue
  for side in ('a','b'):
   text=row['evidence_'+side]; x=enc.encode(text); h=sha_bytes(x.tobytes())
   feats[row['id']+'_'+side]={'text':text,'feature':x.tolist(),'feature_hash':h,'encoder':encid,'mode':'individual','finite':bool(np.isfinite(x).all()),'dimension':int(x.shape[0]),'norm':float(np.linalg.norm(x))}
   if row.get('feature_hashes') is None: row['feature_hashes']={}
   row['feature_hashes'][side]=h
 enc.close()
 result={'schema':'LITE-008-STAGE-B-QUALIFICATION-v1','status':'COMPLETED','manifest_input_sha256':sha_file(MAN),'rows':rows,'rejections':rejects,'features':feats,'encoder_identity':encid,'optimizer_updates':0,'protected_final_holdout_accessed':False,'resource_receipt':{'runtime_seconds':time.monotonic()-start,'threads':1},'accepted_counts':{'training':sum(r['text_competence']['status']=='PASS' and r['partition']=='training' for r in rows),'independent_development':sum(r['text_competence']['status']=='PASS' and r['partition']=='independent_development' for r in rows)}}
 atomic(OUT,result); atomic(MAN,{**man,'status':'QUALIFIED_CANDIDATE_PENDING_OVERLAP_SEAL','qualification_artifact':str(OUT),'qualification_artifact_sha256':sha_file(OUT),'rows':rows,'rejections':rejects})
 print(json.dumps({'status':result['status'],'accepted_counts':result['accepted_counts'],'rejections':len(rejects),'seconds':result['resource_receipt']['runtime_seconds']}))
if __name__=='__main__': main()
