import json,time,torch,sys
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008n.layerwise_reference import layerwise
from experiments.lite008z_gradient_gate import MODEL,AUD,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha,rss

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven? Answer with one word.'}],add_generation_prompt=True,return_tensors='pt'); native=m.get_input_embeddings()(ids).detach().float(); hidden=torch.cat([torch.zeros((1,1,native.shape[-1])),native],1); target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'][:1]); rows=[]
 for depth in [1,2,4,8,12,16,20,24,28,30]:
  r=layerwise(m,hidden,depth,target); rows.append({'depth':depth,'loss':r['loss'],'gradient_finite':bool(torch.isfinite(r['grad']).all()),'gradient_norm':float(r['grad'].norm()),'state_finite':bool(all(torch.isfinite(s).all() for s in r['states']))})
  print(rows[-1],flush=True)
 out={'schema':'LITE-008Z-layer-depth-gradient-diagnostic-v1','status':'completed','rows':rows,'model_revision':EXPECTED_MODEL,'projection_sha256':EXPECTED_PROJ,'optimizer_updates':0,'rss_ru_max_bytes':rss(),'wall_seconds':time.monotonic()-start};(AUD/'LITE-008Z-LAYER-DEPTH-DIAGNOSTIC.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
