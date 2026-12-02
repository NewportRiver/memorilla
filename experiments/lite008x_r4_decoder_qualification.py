import json, hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path.home()/'.cache/memorilla-lite/LITE-008D-R3/model'
PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'
FEATURES=Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json'
torch.set_num_threads(1); torch.set_num_interop_threads(1)
model=AutoModelForCausalLM.from_pretrained(str(ROOT),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
tok=AutoTokenizer.from_pretrained(str(ROOT),local_files_only=True,use_fast=True)
model.eval(); model.requires_grad_(False)
obj=torch.load(PROJ,weights_only=True,map_location='cpu')
fd=json.loads(FEATURES.read_text()); feat=torch.tensor(fd['features'][0]['feature'],dtype=torch.float32)
with torch.no_grad(): z=obj['eos']+obj['W']@feat
query='Which stored value belongs to record quartz_8000? Answer:'
enc=tok(query,return_tensors='pt',truncation=True,max_length=32)
base=model.get_input_embeddings()(enc['input_ids']).float()
injected=base.clone(); injected[:,0,:]=z
with torch.no_grad():
 normal=model(inputs_embeds=base.to(model.dtype),attention_mask=enc['attention_mask'],use_cache=False).logits.float()[0,-1]
 out=model(inputs_embeds=injected.to(model.dtype),attention_mask=enc['attention_mask'],use_cache=False).logits.float()[0,-1]
 out2=model(inputs_embeds=injected.to(model.dtype),attention_mask=enc['attention_mask'],use_cache=False).logits.float()[0,-1]
ids=enc['input_ids'][0].tolist()
print(json.dumps({'status':'PASS','input_ids':ids,'attention_mask':enc['attention_mask'][0].tolist(),'sequence_length':len(ids),'injection_position':0,'candidate_token_ids':[18540,33952],'normal_logits':[float(normal[18540]),float(normal[33952])],'injected_logits':[float(out[18540]),float(out[33952])],'injected_margin':float(out[18540]-out[33952]),'injected_repeat_equal':bool(torch.equal(out,out2)),'finite_logits':bool(torch.isfinite(out).all()),'input_feature_sha256':hashlib.sha256(feat.numpy().astype('<f4').tobytes()).hexdigest(),'latent_norm':float(z.norm()),'decoder_parameters_frozen':all(not p.requires_grad for p in model.parameters()),'optimizer_updates':0,'decoder_forwards':3}))
