"""LITE-008X-R6 corrected scoring/injection qualification; no fitting or mutation."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from lite.encoder.onnx_encoder import MiniLMEncoder
from experiments.lite008n.layerwise_reference import masks,layer_call,fp_components

MODEL=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model';PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'
MAN=Path.cwd()/'docs/memorilla-lite/audits/LITE-008W-R2-DATASET-MANIFEST.json';FEAT=Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json'
P_SHA='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'; SOFT=Path.home()/'.cache/memorilla-lite/LITE-008W-R4/dd5bf13863707936678b156c4a94b8f08b479979ac2441592214d26aefa2abcb.soft_prompt.pt';SOFT_SHA='b5b34ea7fa9d68659753f94ab9465d9df2c5835dd2a8f2b60c5fa114d8e736b7'

def fh(b):return hashlib.sha256(b).hexdigest()
def tensor_hash(t):
 t=t.detach().contiguous().cpu();return fh(json.dumps({'dtype':str(t.dtype),'shape':list(t.shape)},sort_keys=True,separators=(',',':')).encode()+bytes(t.view(torch.uint8).reshape(-1).tolist()))
def ids_for(tok,q,reserve=True):
 return torch.tensor([[int(tok.eos_token_id)] if reserve else [],],dtype=torch.long) if False else torch.tensor([([int(tok.eos_token_id)] if reserve else [])+tok('Question: '+q+' Answer:',add_special_tokens=True)['input_ids']])
def candidate(tok,s):
 x=tok(' '+s,add_special_tokens=False)['input_ids']
 if len(x)!=1:raise RuntimeError(('candidate_not_single_token',s,x))
 return x[0]
def validate_len(ids,extra=0):
 if ids.shape[1]+extra>32:raise RuntimeError(f'overlength input {ids.shape[1]} + {extra}')
def fp_logits(model,hidden):
 posids,pos,mask,pe=masks(model,hidden);h=hidden.detach().float()
 for i in range(30):
  layer=__import__('copy').deepcopy(model.model.layers[i]).float()
  with torch.no_grad():h=layer_call(layer,h,mask,posids,pos,pe).detach()
  del layer
 norm,ow=fp_components(model);return torch.nn.functional.linear(norm(h)[:,-1,:],ow).float(),posids,mask

def score_native(model,tok,prompt,a,b,latent=None,reserve=False):
 ids=ids_for(tok,prompt,reserve);validate_len(ids)
 h=model.get_input_embeddings()(ids).float();raw_hash=None;inj_hash=None;slot=0 if reserve else None
 if latent is not None:
  if slot is None:raise RuntimeError('latent requires reserved slot')
  raw_hash=tensor_hash(latent);h[:,slot,:]=latent.float();inj_hash=tensor_hash(h[:,slot,:])
 with torch.no_grad(): logits=model(inputs_embeds=h.to(model.dtype),use_cache=False).logits.float()[0,-1]
 ia,ib=candidate(tok,a),candidate(tok,b);lp=torch.log_softmax(logits,0);order=torch.argsort(logits,descending=True)
 return {'input_ids':ids[0].tolist(),'decoded_input':tok.decode(ids[0],skip_special_tokens=False),'reserved_memory_position':slot,'latent_hash_before_cast':raw_hash,'injected_hash':inj_hash,'injected_dtype':str(h.dtype),'attention_mask':[1]*ids.shape[1],'position_ids':list(range(ids.shape[1])),'logit_hash':tensor_hash(logits),'a_token_id':ia,'b_token_id':ib,'margin':float(lp[ia]-lp[ib]),'a_nll':float(-lp[ia]),'b_nll':float(-lp[ib]),'a_rank':int((order==ia).nonzero()[0])+1,'b_rank':int((order==ib).nonzero()[0])+1,'greedy_id':int(order[0]),'greedy_correct_a':int(order[0])==ia,'finite':bool(torch.isfinite(logits).all())}
def generate(model,tok,prompt,latent=None,reserve=False):
 ids=ids_for(tok,prompt,reserve);validate_len(ids,8);h=model.get_input_embeddings()(ids).float()
 if latent is not None:h[:,0,:]=latent.float()
 with torch.no_grad():
  past=None;start=ids.shape[1]
  for _ in range(8):
   if past is None:
    out=model(inputs_embeds=h.to(model.dtype),use_cache=True)
   else: out=model(input_ids=ids[:,-1:],past_key_values=past,use_cache=True)
   past=out.past_key_values;n=out.logits[:,-1].argmax(-1,keepdim=True);ids=torch.cat([ids,n],1)
   if int(n[0])==int(tok.eos_token_id):break
 return {'input_ids':ids[0,:start].tolist(),'generated_ids':ids[0,start:].tolist(),'generated_text':tok.decode(ids[0,start:],skip_special_tokens=False),'generated_count':int(ids.shape[1]-start),'stopped_eos':bool(ids[0,-1]==tok.eos_token_id)}
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if fh(PROJ.read_bytes())!=P_SHA:raise RuntimeError('projection file identity mismatch')
 o=torch.load(PROJ,weights_only=True,map_location='cpu');W,eos=o['W'],o['eos']; assert W.shape==(576,384) and eos.shape==(576,)
 soft=torch.load(SOFT,weights_only=True,map_location='cpu');
 if fh(SOFT.read_bytes())!=SOFT_SHA:raise RuntimeError('soft prompt digest mismatch')
 if set(soft)!={'identity','config','prompt','trajectory','completed_updates'} or soft['prompt'].shape!=(1,576) or not torch.isfinite(soft['prompt']).all():raise RuntimeError('soft prompt schema')
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);model.eval();model.requires_grad_(False)
 enc=MiniLMEncoder(threads=1); manifest=json.loads(MAN.read_text()); feats=json.loads(FEAT.read_text())['features']; by={(r['id'],r['target']):r for r in feats}; assoc=[]
 for k in o['teacher_keys']:
  if k not in by:raise RuntimeError(f'missing selected association {k}')
  assoc.append(by[k])
 if len(assoc)!=10 or len({(r['id'],r['target']) for r in assoc})!=10:raise RuntimeError('ambiguous selected ten')
 X=np.asarray([r['feature'] for r in assoc],dtype=np.float64);Q=np.linalg.qr(X.T,mode='reduced')[0];rank=int(np.linalg.matrix_rank(X))
 wrows={r['id']:r for r in manifest['rows'] if r['partition']=='independent_development'}; parity=[];replay=[]
 for cid in ['wdev_00','wdev_04']:
  r=wrows[cid]
  for direction,evidence,target,other in [('A',r['evidence_a'],r['answer_a'],r['answer_b']),('B',r['evidence_b'],r['answer_b'],r['answer_a'])]:
   feat=torch.tensor(enc.encode(evidence),dtype=torch.float32);z=eos+W@feat
   q=score_native(model,tok,r['query'],target,other,z,True);q['condition']='D_R5_native_reserved'
   ids_old=ids_for(tok,r['query'],False);h=model.get_input_embeddings()(ids_old).float();h[:,0,:]=z
   with torch.no_grad():old_native=model(inputs_embeds=h.to(model.dtype),use_cache=False).logits.float()[0,-1]
   old_fp,_,_=fp_logits(model,h)
   ia,ib=candidate(tok,target),candidate(tok,other);lp=torch.log_softmax(old_native,0);oorder=torch.argsort(old_native,descending=True)
   old={'input_ids':ids_old[0].tolist(),'decoded_input':tok.decode(ids_old[0],skip_special_tokens=False),'reserved_memory_position':None,'latent_hash_before_cast':tensor_hash(z),'injected_hash':tensor_hash(h[:,0,:]),'injected_dtype':str(h.dtype),'logit_hash':tensor_hash(old_native),'margin':float(lp[ia]-lp[ib]),'a_nll':float(-lp[ia]),'b_nll':float(-lp[ib]),'a_rank':int((oorder==ia).nonzero()[0])+1,'b_rank':int((oorder==ib).nonzero()[0])+1,'greedy_id':int(oorder[0])}
   oldfp_lp=torch.log_softmax(old_fp[0],0);oldfp_order=torch.argsort(old_fp[0],descending=True)
   old_fp_result={'input_ids':ids_old[0].tolist(),'decoded_input':tok.decode(ids_old[0],skip_special_tokens=False),'reserved_memory_position':None,'latent_hash_before_cast':tensor_hash(z),'injected_hash':tensor_hash(h[:,0,:]),'injected_dtype':str(h.dtype),'logit_hash':tensor_hash(old_fp[0]),'margin':float(oldfp_lp[ia]-oldfp_lp[ib]),'a_nll':float(-oldfp_lp[ia]),'b_nll':float(-oldfp_lp[ib]),'a_rank':int((oldfp_order==ia).nonzero()[0])+1,'b_rank':int((oldfp_order==ib).nonzero()[0])+1,'greedy_id':int(oldfp_order[0])}
   # A/C are full FP32 layerwise reference with same hidden input, B/D native.
   ids_ref=ids_for(tok,r['query'],True);href=model.get_input_embeddings()(ids_ref).float();href[:,0,:]=z;fl,pi,am=fp_logits(model,href);lp=torch.log_softmax(fl[0],0);order=torch.argsort(fl[0],descending=True)
   ref={'input_ids':ids_ref[0].tolist(),'decoded_input':tok.decode(ids_ref[0],skip_special_tokens=False),'reserved_memory_position':0,'latent_hash_before_cast':tensor_hash(z),'injected_hash':tensor_hash(href[:,0,:]),'injected_dtype':str(href.dtype),'logit_hash':tensor_hash(fl[0]),'margin':float(lp[ia]-lp[ib]),'a_nll':float(-lp[ia]),'b_nll':float(-lp[ib]),'a_rank':int((order==ia).nonzero()[0])+1,'b_rank':int((order==ib).nonzero()[0])+1,'greedy_id':int(order[0])}
   for _x in (old,old_fp_result,ref):_x.update({'a_token_id':ia,'b_token_id':ib})
   parity.append({'case_id':cid,'direction':direction,'A_original_FP32':ref,'B_original_BF16':q,'C_R5_FP32':old_fp_result,'D_R5_BF16':old,'prompt_effect_A_vs_C':'compare A/C; precision_effect_B/D; interaction requires all four'})
  # canonical replay uses original slot + FP32 reference
  for direction,evidence,target,other in [('A',r['evidence_a'],r['answer_a'],r['answer_b']),('B',r['evidence_b'],r['answer_b'],r['answer_a'])]:
   f=torch.tensor(enc.encode(evidence),dtype=torch.float32);z=eos+W@f;ids=ids_for(tok,r['query'],True);h=model.get_input_embeddings()(ids).float();h[:,0,:]=z;logits,_,_=fp_logits(model,h);lp=torch.log_softmax(logits[0],0);ia,ib=candidate(tok,target),candidate(tok,other);order=torch.argsort(logits[0],descending=True);replay.append({'case_id':cid,'direction':direction,'margin':float(lp[ia]-lp[ib]),'target_nll':float(-lp[ia]),'target_rank':int((order==ia).nonzero()[0])+1,'greedy_id':int(order[0]),'feature_hash':tensor_hash(f),'latent_hash':tensor_hash(z)})
 # Complete canonical prospective replay for all eight retained W development pairs.
 for cid,r in wrows.items():
  for direction,evidence,target,other in [('A',r['evidence_a'],r['answer_a'],r['answer_b']),('B',r['evidence_b'],r['answer_b'],r['answer_a'])]:
   f=torch.tensor(enc.encode(evidence),dtype=torch.float32);z=eos+W@f;ids=ids_for(tok,r['query'],True);h=model.get_input_embeddings()(ids).float();h[:,0,:]=z;logits,_,_=fp_logits(model,h);lp=torch.log_softmax(logits[0],0);ia,ib=candidate(tok,target),candidate(tok,other);order=torch.argsort(logits[0],descending=True);replay.append({'case_id':cid,'direction':direction,'margin':float(lp[ia]-lp[ib]),'target_nll':float(-lp[ia]),'target_rank':int((order==ia).nonzero()[0])+1,'greedy_id':int(order[0]),'feature_hash':tensor_hash(f),'latent_hash':tensor_hash(z),'a_token_id':ia,'b_token_id':ib})
 # two fresh pairs; evidence is explicitly in ordinary prompts
 fresh=[('r6_fresh_01','amber_01','cedar','marble'),('r6_fresh_02','bronze_02','marble','cedar')];ordinary=[];latent=[];generations=[];prompts=[]
 for cid,e,a,b in fresh:
  q=f'Which value belongs to record {e}?';ea=f'Record {e} stores value {a}.';eb=f'Record {e} stores value {b}.';fa=torch.tensor(enc.encode(ea),dtype=torch.float32);fb=torch.tensor(enc.encode(eb),dtype=torch.float32);za=eos+W@fa;zb=eos+W@fb
  ordinary += [{'id':cid,'condition':'relevant_text','evidence':ea,'score':score_native(model,tok,q+' '+ea,a,b,None,False)},{'id':cid,'condition':'counterfactual_text','evidence':eb,'score':score_native(model,tok,q+' '+eb,a,b,None,False)}]
  latent += [{'id':cid,'condition':'relevant_latent','score':score_native(model,tok,q,a,b,za,True)},{'id':cid,'condition':'counterfactual_latent','score':score_native(model,tok,q,a,b,zb,True)},{'id':cid,'condition':'query_only','score':score_native(model,tok,q,a,b,None,True)},{'id':cid,'condition':'zero_slot','score':score_native(model,tok,q,a,b,torch.zeros_like(eos),True)}]
  generations += [{'id':cid,'condition':'text_relevant','input_evidence':ea,'generation':generate(model,tok,q+' '+ea)},{'id':cid,'condition':'text_counterfactual','input_evidence':eb,'generation':generate(model,tok,q+' '+eb)},{'id':cid,'condition':'latent_relevant','generation':generate(model,tok,q,za,True)},{'id':cid,'condition':'latent_counterfactual','generation':generate(model,tok,q,zb,True)},{'id':cid,'condition':'query_only','generation':generate(model,tok,q)}]
  for fmt in ['Question: '+q+' Context: '+ea+' Answer:','The value stored for '+e+' is']:
   validate_len(tok(fmt,return_tensors='pt')['input_ids'],0);prompts.append({'id':cid,'format':fmt,'score':score_native(model,tok,fmt,a,b,None,False)})
 sub=[]
 for cid,evidence,target in [('wdev_00',wrows['wdev_00']['evidence_a'],wrows['wdev_00']['answer_a']),('wdev_00',wrows['wdev_00']['evidence_b'],wrows['wdev_00']['answer_b']),('wdev_04',wrows['wdev_04']['evidence_a'],wrows['wdev_04']['answer_a']),('wdev_04',wrows['wdev_04']['evidence_b'],wrows['wdev_04']['answer_b'])]:
  f=np.asarray(enc.encode(evidence),dtype=np.float64);par=Q@(Q.T@f);res=f-par;z=eos+W@torch.tensor(f,dtype=torch.float32);sim=(X@f)/(np.linalg.norm(X,axis=1)*max(np.linalg.norm(f),1e-30));sub.append({'case_id':cid,'evidence_hash':fh(evidence.encode()),'feature_norm':float(np.linalg.norm(f)),'coverage_squared':float(par@par/max(f@f,1e-30)),'orthogonal_residual':float(np.linalg.norm(res)),'nearest_training_cosine':float(np.max(sim)),'latent_displacement':float(torch.linalg.vector_norm(z-eos)),'projected_orthogonal_residual':float(torch.linalg.vector_norm(W@torch.tensor(res,dtype=torch.float32)))})
 soft_eval=[]
 for cid,r in wrows.items():
  for direction,target,other in [('A',r['answer_a'],r['answer_b']),('B',r['answer_b'],r['answer_a'])]:
   s=score_native(model,tok,r['query'],target,other,soft['prompt'][0],True);s.update({'case_id':cid,'direction':direction,'fixed_soft_prompt':True});soft_eval.append(s)
 enc.close();print(json.dumps({'schema':'LITE-008X-R6-results-v1','status':'PASS','parity':parity,'replay':replay,'soft_prompt_replay':soft_eval,'ordinary':ordinary,'latent':latent,'generations':generations,'prompts':prompts,'subspace':sub,'selected_association_count':len(assoc),'measured_rank':rank,'optimizer_updates':0,'parameters_frozen':all(not p.requires_grad for p in model.parameters()),'protected_final_holdout_accessed':False,'soft_prompt_sha256':fh(SOFT.read_bytes())}))
if __name__=='__main__':main()
