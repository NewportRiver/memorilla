import json,time,torch,sys
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
AUD=ROOT/'docs/memorilla-lite/audits'
def stats(x):
 g=x.grad
 return {'present':g is not None,'finite':bool(g is not None and torch.isfinite(g).all()),'norm':float(g.float().norm()) if g is not None else None,'dtype':str(g.dtype) if g is not None else None,'zero':bool(g is not None and torch.count_nonzero(g)==0)}
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);st=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False;assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven? Answer with one word.'}],add_generation_prompt=True,return_tensors='pt');native=m.get_input_embeddings()(ids).detach().float();eos=m.get_input_embeddings()(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'][:1]);rows={}
 for name,init in [('zero',torch.zeros_like(eos)),('native_instruct_eos',eos)]:
  mem=init.view(1,1,-1).clone().requires_grad_(True);assembled=torch.cat([mem,native],1);assembled.retain_grad();rounded=assembled.to(torch.bfloat16);rounded.retain_grad();out=m(inputs_embeds=rounded,attention_mask=torch.ones(rounded.shape[:2],dtype=torch.long),use_cache=False);loss=torch.nn.functional.cross_entropy(out.logits[:,-1,:].float(),target);loss.backward();rows[name]={'loss':float(loss),'memory_leaf':stats(mem),'assembled_fp32':stats(assembled),'bf16_converted':stats(rounded),'decoder_parameter_grads_absent':all(p.grad is None for p in m.parameters())}
 out={'schema':'LITE-008Z-R1-bf16-gradient-audit-v1','status':'completed','rows':rows,'cast_operation':'Tensor.to(torch.bfloat16)','optimizer_updates':0,'wall_seconds':time.monotonic()-st};(AUD/'LITE-008Z-R1-BF16-GRADIENT-AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
