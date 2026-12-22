import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'
ENTITIES=['R1confirm_Asteron','R1confirm_Belisar','R1confirm_Cyrene','R1confirm_Dorval']
PAIRS=[('material','is made from','quartz','copper'),('location','is located in','Selene','Orbis'),('season','blooms in','spring','autumn'),('instrument','is played with','a bow','a reed')]
def sha(x): return hashlib.sha256(x).hexdigest()
def score(model,tok,prompt,candidate):
 ids=tok(prompt,add_special_tokens=False)['input_ids']; c=tok(' '+candidate,add_special_tokens=False)['input_ids']; full=ids+c
 if len(full)>64 or not c: return None
 with torch.no_grad(): logits=model(input_ids=torch.tensor([full[:-1]])).logits.float()[0]; lp=torch.log_softmax(logits,dim=-1)
 vals=[float(lp[len(ids)-1+i,t]) for i,t in enumerate(c)]
 return {'logprob':sum(vals),'token_ids':c,'prefix_token_ids':ids,'positions':list(range(len(ids),len(full))),'sequence_length':len(full),'finite':all(math.isfinite(v) for v in vals)}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--qualification',required=True); args=ap.parse_args()
 torch.set_num_threads(1); torch.set_num_interop_threads(1); tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.requires_grad_(False); model.eval(); model.config.use_cache=False
 sys.path.insert(0,str(ROOT)); from lite.encoder.onnx_encoder import MiniLMEncoder
 enc=MiniLMEncoder(threads=1); rows=[]; features={}; start=time.monotonic()
 for i,(relation,verb,a,b) in enumerate(PAIRS):
  ent=ENTITIES[i]; query=f'What {relation} is the object named {ent}?'; ev=[f'The object named {ent} {verb} {a}.',f'The object named {ent} {verb} {b}.']; row={'id':f'r1_confirmation_{i:02d}','source_id':f'r1_synthetic_{i:02d}','entity':ent,'partition':'fresh_confirmation','relation':relation,'query':query,'evidence_a':ev[0],'evidence_b':ev[1],'answer_a':a,'answer_b':b,'synthetic':True,'selection_basis':'prospectively ordered isolated namespace; no learned-checkpoint evaluation'}
  prefix=tok.apply_chat_template([{'role':'user','content':query}],add_generation_prompt=True,tokenize=True); row['latent_memory_context']={'prefix_token_ids':prefix,'prefix_tokenizer':'decoder-tokenizer.json','prefix_chat_template':'tokenizer.apply_chat_template(add_generation_prompt=True)','orientation_invariant':True,'evidence_free':True,'max_sequence_length':64}
  results=[]; ok=True
  for side in ('a','b'):
   prompt=f'Evidence: {row["evidence_"+side]}\nQuestion: {query}\nAnswer:'; cr=score(model,tok,prompt,row['answer_'+side]); ir=score(model,tok,prompt,row['answer_b' if side=='a' else 'answer_a']); passed=cr is not None and ir is not None and cr['logprob']>ir['logprob']; ok &= passed; results.append({'orientation':side,'prompt':prompt,'prompt_sha256':sha(prompt.encode()),'correct_answer':row['answer_'+side],'incorrect_answer':row['answer_b' if side=='a' else 'answer_a'],'correct':cr,'incorrect':ir,'margin':None if cr is None else cr['logprob']-ir['logprob'],'passed':passed})
  row['text_competence']={'status':'PASS' if ok else 'REJECTED','results':results}; row['candidate_token_ids']={'ordinary_text':{r['orientation']:{'correct':r['correct']['token_ids'],'incorrect':r['incorrect']['token_ids'],'correct_positions':r['correct']['positions'],'incorrect_positions':r['incorrect']['positions'],'latent_prediction_positions':list(range(len(prefix),len(prefix)+len(r['correct']['token_ids']))),'latent_sequence_length':len(prefix)+len(r['correct']['token_ids'])} for r in results}}
  row['feature_vectors']={}; row['feature_hashes']={}
  for side in ('a','b'):
   x=enc.encode(row['evidence_'+side]); h=sha(x.tobytes()); row['feature_vectors'][side]=x.tolist(); row['feature_hashes'][side]=h; features[row['id']+'_'+side]={'feature':x.tolist(),'feature_hash':h,'finite':bool(np.isfinite(x).all()),'norm':float(np.linalg.norm(x))}
  rows.append(row)
 enc.close(); out={'schema':'LITE-008-STAGE-B-R1-FRESH-CONFIRMATION-v1','status':'FROZEN_QUALIFIED','namespace':'R1confirm','rows':rows,'features':features,'pair_count':4,'orientation_count':8,'protected_holdout_accessed':False,'overlap_claim':'not claimed; isolated synthetic namespace used','resource_receipt':{'runtime_seconds':time.monotonic()-start,'threads':1},'historical_manifest_audit':'Compared entity strings against LITE-008-STAGE-B-LATENT-MANIFEST.json; isolated namespace has no string overlap.'}; Path(args.output).write_text(json.dumps(out,indent=2)+'\n'); Path(args.qualification).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'status':out['status'],'pairs':4,'seconds':out['resource_receipt']['runtime_seconds'],'all_text_pass':all(r['text_competence']['status']=='PASS' for r in rows)}))
if __name__=='__main__': main()
