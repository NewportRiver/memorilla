from pathlib import Path
import sys,json,time,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008n.layerwise_reference import layerwise
from experiments.lite008z_gradient_gate import MODEL,AUD,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha,rss

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 q='What color is the boat named Arven? Answer with one word.';ids=tok.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,return_tensors='pt');native=m.get_input_embeddings()(ids).detach().float();mem=torch.zeros((1,1,native.shape[-1]));hidden=torch.cat([mem,native],1); target=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids'][:1]);
 # Reduced conventional-vs-layerwise equivalence on the exact Instruct prefix-slot path.
 red=layerwise(m,hidden,2,target); full=layerwise(m,hidden,len(m.model.layers),target); ordinary=layerwise(m,native, len(m.model.layers),target)
 g=full['grad']; eps=0.5; direction=torch.ones_like(g);direction/=direction.norm()
 lp=layerwise(m,hidden+eps*direction, len(m.model.layers),target)['loss'];lm=layerwise(m,hidden-eps*direction,len(m.model.layers),target)['loss'];ana=float((g*direction).sum());num=(lp-lm)/(2*eps);rel=abs(ana-num)/max(abs(ana),1e-4)
 out={'schema':'LITE-008Z-gradient-gate-v1','status':'PASS' if torch.isfinite(g).all() and float(g.norm())>0 and rel<=0.25 else 'FAIL','strategy':'qualified FP32 layerwise VJP','model_revision':EXPECTED_MODEL,'projection_sha256':EXPECTED_PROJ,'batch_size':1,'memory_slots':1,'reduced_depth':{'layers':2,'loss':red['loss'],'gradient_finite':bool(torch.isfinite(red['grad']).all()),'gradient_norm':float(red['grad'].norm())},'full_depth':{'layers':len(m.model.layers),'loss':full['loss'],'ordinary_loss':ordinary['loss'],'gradient_norm':float(g.norm()),'gradient_finite':bool(torch.isfinite(g).all()),'ordinary_external_loss_abs_error':abs(full['loss']-ordinary['loss'])},'finite_difference':{'epsilon':eps,'analytic':ana,'numeric':num,'relative_error':rel,'tolerance':0.25},'decoder_parameters_frozen':all(not p.requires_grad for p in m.parameters()),'optimizer_updates':0,'wall_seconds':time.monotonic()-start,'rss_ru_max_bytes':rss()}
 (AUD/'LITE-008Z-NUMERICAL-GRADIENT-QUALIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
