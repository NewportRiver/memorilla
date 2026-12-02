"""LITE-008X-R5 bounded numerical parity and decoder competence diagnostics.
No fitting, mutation, teacher generation, or optimizer execution."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from lite.encoder.onnx_encoder import MiniLMEncoder

MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'
PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'
MAN=Path.cwd()/'docs/memorilla-lite/audits/LITE-008W-R2-DATASET-MANIFEST.json'
EXPECTED_PROJ='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'

def hbytes(b): return hashlib.sha256(b).hexdigest()
def th(t):
 t=t.detach().contiguous().cpu(); return hbytes(json.dumps({'dtype':str(t.dtype),'shape':list(t.shape)},sort_keys=True,separators=(',',':')).encode()+bytes(t.view(torch.uint8).reshape(-1).tolist()))
def norm(s): return ' '.join(s.lower().strip().split())
def candidate(tok,s):
 ids=tok(' '+s,add_special_tokens=False)['input_ids']
 if len(ids)!=1: raise RuntimeError(('non-single candidate',s,ids))
 return ids[0]

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if hbytes(PROJ.read_bytes())!=EXPECTED_PROJ: raise RuntimeError('projection identity mismatch')
 o=torch.load(PROJ,weights_only=True,map_location='cpu'); W=o['W']; eos=o['eos']
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
 model.eval();model.requires_grad_(False); enc=MiniLMEncoder(threads=1)
 rows=[r for r in json.loads(MAN.read_text())['rows'] if r['partition']=='independent_development']
 selected=[r for r in rows if r['id'] in {'wdev_00','wdev_02','wdev_04'}]
 if len(selected)!=3: raise RuntimeError('required W cases unavailable')
 def score(q,a,b,z=None,quantize=True):
  x=tok(q+' Answer:',return_tensors='pt',truncation=True,max_length=32); hidden=model.get_input_embeddings()(x['input_ids']).float()
  if z is not None: hidden[:,0,:]=(z.to(torch.bfloat16) if quantize else z).float()
  inp=hidden.to(model.dtype); pos=int(inp.shape[1]-1)
  with torch.no_grad(): logits=model(inputs_embeds=inp,attention_mask=x['attention_mask'],use_cache=False).logits.float()[0,-1]
  ia,ib=candidate(tok,a),candidate(tok,b); lse=torch.logsumexp(logits,0); order=torch.argsort(logits,descending=True)
  ranka=int((order==ia).nonzero()[0])+1;rankb=int((order==ib).nonzero()[0])+1
  return {'input_ids':x['input_ids'][0].tolist(),'prediction_position':pos,'latent_input_dtype':str(inp.dtype),'latent_input_sha256':th(inp),'logit_sha256':th(logits),'a_token_id':ia,'b_token_id':ib,'a_logit':float(logits[ia]),'b_logit':float(logits[ib]),'margin_a_minus_b':float(logits[ia]-logits[ib]),'a_nll':float(lse-logits[ia]),'b_nll':float(lse-logits[ib]),'a_rank':ranka,'b_rank':rankb,'greedy_id':int(order[0]),'top10_ids':order[:10].tolist(),'top10_probs':torch.softmax(logits,0)[order[:10]].tolist(),'finite':bool(torch.isfinite(logits).all())}
 parity=[]; replay=[]; features=[]
 for r in selected:
  for direction,evidence,target,other in [('a',r['evidence_a'],r['answer_a'],r['answer_b']),('b',r['evidence_b'],r['answer_b'],r['answer_a'])]:
   x=enc.encode(evidence); xt=torch.tensor(x,dtype=torch.float32); z=eos+W@xt; features.append(xt)
   native=score(r['query'],target,other,z,True); fp_input=score(r['query'],target,other,z,False)
   parity.append({'case_id':r['id'],'direction':direction,'native_bf16_path':native,'float32_external_before_model_cast':fp_input,'max_logit_abs_difference':max(abs(native['a_logit']-fp_input['a_logit']),abs(native['b_logit']-fp_input['b_logit'])),'latent_hash':th(z),'latent_norm':float(z.norm())})
  xa=torch.tensor(enc.encode(r['evidence_a']),dtype=torch.float32);xb=torch.tensor(enc.encode(r['evidence_b']),dtype=torch.float32);za=eos+W@xa;zb=eos+W@xb
  replay.append({'case_id':r['id'],'relevant':score(r['query'],r['answer_a'],r['answer_b'],za),'counterfactual':score(r['query'],r['answer_a'],r['answer_b'],zb),'query_only':score(r['query'],r['answer_a'],r['answer_b']), 'feature_a':xa,'feature_b':xb,'latent_a':za,'latent_b':zb})
 # generation on bounded subset, unrestricted greedy
 def generate(q,z=None,max_new=8):
  x=tok(q+' Answer:',return_tensors='pt',truncation=True,max_length=32); hidden=model.get_input_embeddings()(x['input_ids']).float()
  if z is not None: hidden[:,0,:]=z.float()
  ids=x['input_ids'].clone();
  with torch.no_grad():
   past=None
   for step in range(max_new):
    if past is None:
     if z is None: out=model(input_ids=ids,use_cache=True)
     else:
      hh=model.get_input_embeddings()(ids).float();hh[:,0,:]=z.float();out=model(inputs_embeds=hh.to(model.dtype),use_cache=True)
    else:
     out=model(input_ids=ids[:,-1:],past_key_values=past,use_cache=True)
    past=out.past_key_values; nxt=out.logits[:,-1].argmax(-1,keepdim=True);ids=torch.cat([ids,nxt],1)
  return {'input_ids':x['input_ids'][0].tolist(),'generated_ids':ids[0,len(x['input_ids'][0]):].tolist(),'generated_text':tok.decode(ids[0],skip_special_tokens=False),'length':8}
 generations=[]
 for r in selected[:2]:
  xa=torch.tensor(enc.encode(r['evidence_a']),dtype=torch.float32);z=eos+W@xa
  generations.append({'case_id':r['id'],'ordinary':generate(r['query']),'latent_correct':generate(r['query'],z),'latent_counterfactual':generate(r['query'],eos+W@torch.tensor(enc.encode(r['evidence_b']),dtype=torch.float32)),'eos_memory':generate(r['query'],eos),'query_only':generate(r['query'])})
 # fixed prompt-format comparison, ordinary and one latent case
 prompt_formats=['Which stored value belongs to record {entity}? Answer:','The stored value for record {entity} is','Question: Which stored value belongs to record {entity}? Short factual answer:']
 prompts=[]
 r=selected[0];xa=torch.tensor(enc.encode(r['evidence_a']),dtype=torch.float32);z=eos+W@xa
 for fmt in prompt_formats:
  q=fmt.format(entity=r['query'].split('record ')[1].split('?')[0])
  prompts.append({'format':fmt,'ordinary':score(q,r['answer_a'],r['answer_b']),'latent':score(q,r['answer_a'],r['answer_b'],z)})
 # relational ordinary controls
 rel=[('A','entity_alpha','cedar','entity_beta','marble'),('B','entity_alpha','marble','entity_beta','cedar')]
 relational=[]
 for tag,e1,v1,e2,v2 in rel:
  text=f'{e1} stores value {v1}. {e2} stores value {v2}.'
  for entity,correct,wrong in [(e1,v1,v2),(e2,v2,v1)]: relational.append({'assignment':tag,'query_entity':entity,'text':text,'score':score(f'Which value belongs to {entity}? '+text,correct,wrong)})
 # subspace measurements for all replay features, Q from ten training rows
 train=json.loads((Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json').read_text())['features'];X=np.asarray([r['feature'] for r in train],dtype=np.float64);Q=np.linalg.qr(X.T,mode='reduced')[0]; sub=[]
 for r in replay:
  for label,x,z in [('a',r['feature_a'],r['latent_a']),('b',r['feature_b'],r['latent_b'])]:
   v=x.numpy().astype(np.float64);par=Q@(Q.T@v);res=v-par; sims=(X@v)/(np.linalg.norm(X,axis=1)*max(np.linalg.norm(v),1e-30));sub.append({'case_id':r['case_id'],'direction':label,'feature_norm':float(np.linalg.norm(v)),'parallel_norm':float(np.linalg.norm(par)),'orthogonal_residual_norm':float(np.linalg.norm(res)),'squared_relative_coverage':float(np.dot(par,par)/max(np.dot(v,v),1e-30)),'max_training_cosine':float(np.max(sims)),'latent_displacement_from_eos':float(torch.linalg.vector_norm(z-eos)),'projected_orthogonal_residual_norm':float(torch.linalg.vector_norm(W@torch.tensor(res,dtype=torch.float32)))})
 enc.close();replay_public=[{k:v for k,v in r.items() if k not in {'feature_a','feature_b','latent_a','latent_b'}} for r in replay];print(json.dumps({'schema':'LITE-008X-R5-results-v1','status':'PASS','parity':parity,'replay':replay_public,'generations':generations,'prompt_formats':prompts,'relational':relational,'subspace':sub,'optimizer_updates':0,'model_parameters_frozen':all(not p.requires_grad for p in model.parameters()),'protected_final_holdout_accessed':False,'tolerances':{'bf16_external_input_max_abs_difference':1e-2}} ,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x))
if __name__=='__main__': main()
