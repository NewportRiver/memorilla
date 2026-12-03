import hashlib,json,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from transformers import AutoTokenizer,AutoModelForCausalLM
from lite.encoder.onnx_encoder import MiniLMEncoder
from experiments.lite008y_r3_core import sha_tensor,prompt_contract,reserved,score_embedded_candidates,score_plain,parity
ROOT=Path(__file__).resolve().parents[1];AUD=ROOT/'docs/memorilla-lite/audits'; HOME=Path.home(); MODEL=HOME/'.cache/memorilla-lite/LITE-008Y/model'; PROJ=HOME/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'; P_SHA='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'; SOFT=HOME/'.cache/memorilla-lite/LITE-008W-R4/dd5bf13863707936678b156c4a94b8f08b479979ac2441592214d26aefa2abcb.soft_prompt.pt'; SOFT_SHA='b5b34ea7fa9d68659753f94ab9465d9df2c5835dd2a8f2b60c5fa114d8e736b7'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 st=time.monotonic(); assert sha(PROJ)==P_SHA and sha(SOFT)==SOFT_SHA
 D=json.load(open(AUD/'LITE-008Y-R3-DATASET-MANIFEST.json')); cases=D['replay']+D['prospective']; sl=__import__('os').environ.get('R3_SLICE'); cases=cases[int(sl.split(':')[0]):int(sl.split(':')[1])] if sl else cases; torch.set_num_threads(1);torch.set_num_interop_threads(1)
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);model.eval();model.requires_grad_(False); emb=model.get_input_embeddings(); native=emb(torch.tensor([tok.eos_token_id])).detach().float(); p=torch.load(PROJ,map_location='cpu',weights_only=True);W=p['W'].float();base=p['eos'].float();soft=torch.load(SOFT,map_location='cpu',weights_only=True)['prompt'].reshape(-1).float(); enc=MiniLMEncoder(threads=1); gen=torch.Generator().manual_seed(83003); rows=[]
 # Qualify parity before any semantic rows.
 _,par_ids=prompt_contract(tok,cases[0]['entity']); par=parity(model,tok,emb,par_ids,native,model.dtype)
 if not par['passed']: raise RuntimeError('native-vs-injected parity contract failed')
 for r in cases:
  _,ids=prompt_contract(tok,r['entity']); prompt_ids=ids[0].tolist(); prompt_text=tok.decode(ids[0],skip_special_tokens=False); assert r['entity'] in prompt_text and all(v not in prompt_text for v in [r['a'],r['b'],r['evidence_a'],r['evidence_b']])
  qemb=emb(ids); dirs=[]
  wrongsame=r['wrong_same'];wrongopp=r['wrong_opposite']
  # Fixed controls are constructed once per case and reused for both directions.
  rand=torch.randn(native.shape,generator=gen);rand=rand/rand.norm()*native.norm()
  controls={'query_no_memory':None,'reserved_native_eos':native,'reserved_base_eos':base,'zero':torch.zeros_like(native),'fixed_random':rand,'fixed_soft_prompt':soft}
  for val,ev,di in [(r['a'],r['evidence_a'],'A'),(r['b'],r['evidence_b'],'B')]:
   xs={k:torch.from_numpy(enc.encode(t).astype('float32')) for k,t in [('relevant',ev),('counterfactual',r['evidence_b' if di=='A' else 'evidence_a']),('wrong_same',wrongsame),('wrong_opposite',wrongopp)]}
   z={k:(None if k=='query_no_memory' else v) for k,v in controls.items()};z.update({'relevant_base':base+W@xs['relevant'],'relevant_instruct':native+W@xs['relevant'],'counterfactual_base':base+W@xs['counterfactual'],'counterfactual_instruct':native+W@xs['counterfactual'],'wrong_same_base':base+W@xs['wrong_same'],'wrong_opposite_base':base+W@xs['wrong_opposite']})
   cands={r['a']:tok(' '+r['a'],add_special_tokens=False)['input_ids'],r['b']:tok(' '+r['b'],add_special_tokens=False)['input_ids']}; scores={}
   for name,memory in z.items():
    if memory is None:
     aa=score_plain(model,emb,ids,cands[r['a']],model.dtype);bb=score_plain(model,emb,ids,cands[r['b']],model.dtype);scores[name]={'candidate_a':aa,'candidate_b':bb,'margin_a_minus_b':aa['log_probability']-bb['log_probability'],'memory_tensor_sha256':None,'latent_norm':0.0,'sequence_length':aa['prefix_length'],'slot_position':None,'attention_mask':[1]*aa['prefix_length'],'position_ids':list(range(aa['prefix_length']))}
    else:
     pair=score_embedded_candidates(model,emb,ids,memory,cands,model.dtype);aa=pair[r['a']];bb=pair[r['b']];scores[name]={'candidate_a':aa,'candidate_b':bb,'margin_a_minus_b':aa['log_probability']-bb['log_probability'],'memory_tensor_sha256':sha_tensor(memory),'latent_norm':float(memory.norm()),'sequence_length':aa['prefix_length'],'slot_position':0,'attention_mask':[1]*aa['prefix_length'],'position_ids':list(range(aa['prefix_length']))}
   dirs.append({'direction':di,'evidence_hash':hashlib.sha256(ev.encode()).hexdigest(),'query_entity':r['entity'],'prompt_token_ids':prompt_ids,'prompt_decoded':prompt_text,'conditions':scores})
  rows.append({'id':r['id'],'entity':r['entity'],'directions':dirs})
 enc.close();out={'schema':'LITE-008Y-R3-isolated-projection-v1','status':'PASS_FORWARD_ONLY','projection_sha256':P_SHA,'soft_prompt_sha256':SOFT_SHA,'parity':par,'rows':rows,'parameters_frozen':all(not x.requires_grad for x in model.parameters()),'optimizer_updates':0,'protected_holdout_accessed':False,'wall_seconds':time.monotonic()-st,'evidence_in_decoder_prompt':False,'prefix_memory_slot':True,'unrestricted_generation':'NOT AUTHORIZED'};print(json.dumps(out))
if __name__=='__main__':main()
