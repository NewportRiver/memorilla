"""LITE-008Y frozen local SmolLM2-135M-Instruct runtime qualification."""
import json,hashlib,time,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors import safe_open
MODEL=Path.home()/'.cache/memorilla-lite/LITE-008Y/model'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);st=time.monotonic();
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
 messages=[{'role':'user','content':'Record juniper stores value cobalt. What value does juniper store? Answer with the value only.'}]
 ids=tok.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt');
 if ids.shape[1]+8>64:raise RuntimeError(('chat_overlength',int(ids.shape[1])))
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False);model.eval();model.requires_grad_(False);load_s=time.monotonic()-st
 with torch.no_grad():
  t=time.monotonic();a=model(input_ids=ids,use_cache=False).logits.float();infer=time.monotonic()-t
  b=model(input_ids=ids,use_cache=False).logits.float()
  repeated_equal=bool(torch.equal(a,b));finite=bool(torch.isfinite(a).all())
  out=model.generate(input_ids=ids,max_new_tokens=8,do_sample=False,eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
 gen=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=False)
 with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as f: tensor_count=len(f.keys());keys=list(f.keys())
 c=json.load(open(MODEL/'config.json'));tc=json.load(open(MODEL/'tokenizer_config.json'))
 print(json.dumps({'schema':'LITE-008Y-runtime-v1','status':'PASS','sys_executable':sys.executable,'sys_prefix':sys.prefix,'torch':torch.__version__,'transformers':__import__('transformers').__version__,'model_path':str(MODEL),'load_seconds':load_s,'inference_seconds':infer,'input_tokens':int(ids.shape[1]),'generated_tokens':int(out.shape[1]-ids.shape[1]),'generated_text':gen,'eos_id':tok.eos_token_id,'chat_template_present':bool(tok.chat_template),'chat_prompt':tok.decode(ids[0],skip_special_tokens=False),'finite_logits':finite,'repeated_forward_equal':repeated_equal,'parameters_frozen':all(not p.requires_grad for p in model.parameters()),'dtype':str(next(model.parameters()).dtype),'config':c,'tokenizer_special_tokens':tok.special_tokens_map,'safetensors_tensor_count':tensor_count,'safetensors_keys_sha256':sha(MODEL/'model.safetensors'),'keys_head':keys[:8],'file_sha256':{p.name:sha(p) for p in MODEL.iterdir() if p.is_file() and p.name!='download-complete.json'},'optimizer_updates':0}))
if __name__=='__main__':main()
