import json,hashlib,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from lite.encoder.onnx_encoder import MiniLMEncoder
M=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'; ROOT=Path(__file__).resolve().parents[1]; AUD=ROOT/'docs/memorilla-lite/audits'; PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'; P_SHA='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'
PAIRS=[{'id':'r2eval00','entity':'brel','subject':'kite','relation':'is colored','a':'coral','b':'indigo','evidence_a':'The kite named brel is colored coral.','evidence_b':'The kite named brel is colored indigo.'},{'id':'r2eval01','entity':'dorin','subject':'tile','relation':'is made of','a':'granite','b':'copper','evidence_a':'The tile named dorin is made of granite.','evidence_b':'The tile named dorin is made of copper.'}]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if sha(PROJ)!=P_SHA: raise RuntimeError('projection identity mismatch')
 st=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1);tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(M),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);m.eval();m.requires_grad_(False);emb=m.get_input_embeddings();native=emb(torch.tensor([tok.eos_token_id])).detach().float();p=torch.load(PROJ,map_location='cpu',weights_only=True);W=p['W'].float();base=p['eos'].float();enc=MiniLMEncoder(threads=1);rows=[];g=torch.Generator().manual_seed(8027)
 for r in PAIRS:
  dirs=[]
  for val,ev,di in [(r['a'],r['evidence_a'],'A'),(r['b'],r['evidence_b'],'B')]:
   msg=[{'role':'user','content':f'{ev} What value does {r["entity"]} have? Answer with the value only.'}];ids=tok.apply_chat_template(msg,add_generation_prompt=True,return_tensors='pt');x=torch.from_numpy(enc.encode(ev).astype('float32'));res=W@x;rand=torch.randn(native.shape,generator=g);rand=rand/rand.norm()*native.norm();zs={'native_eos':native,'zero':torch.zeros_like(native),'random':rand,'A_base_eos':base+res,'B_native_eos':native+res};cands={r['a']:tok(' '+r['a'],add_special_tokens=False)['input_ids'],r['b']:tok(' '+r['b'],add_special_tokens=False)['input_ids']};scores={}
   for name,z in zs.items():
    ie=emb(ids).detach().clone();ie[0,-1,:]=z.to(ie.dtype)
    with torch.no_grad(): logits=m(inputs_embeds=ie,use_cache=False).logits[0,-1].float();lp=torch.log_softmax(logits,dim=-1)
    scores[name]={'candidate_token_ids':{k:v for k,v in cands.items()},'candidate_logprobs':{k:float(lp[v[0]]) for k,v in cands.items()},'margin_a_minus_b':float(lp[cands[r['a']][0]]-lp[cands[r['b']][0]]),'slot_position':int(ids.shape[1]-1),'input_tokens':int(ids.shape[1]),'latent_norm':float(z.norm()),'dtype':str(ie.dtype)}
   dirs.append({'direction':di,'evidence_hash':hashlib.sha256(ev.encode()).hexdigest(),'candidate_scores':scores})
  rows.append({'id':r['id'],'directions':dirs})
 enc.close();out={'schema':'LITE-008Y-R2-projection-compatibility-v1','status':'PASS_FORWARD_ONLY','projection_sha256':P_SHA,'rows':rows,'optimizer_updates':0,'parameters_frozen':all(not q.requires_grad for q in m.parameters()),'generation':'NOT_EXECUTED: semantic generation gate failed','protected_holdout_accessed':False,'wall_seconds':time.monotonic()-st,'condition_A':'EOS_base + W*x','condition_B':'EOS_instruct + W*x','slot_contract':'last official assistant-boundary input embedding replaced; all query tokens preserved'};print(json.dumps(out))
if __name__=='__main__':main()
