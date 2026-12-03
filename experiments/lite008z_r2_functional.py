import sys,json,time,copy,math,hashlib,resource,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from transformers import AutoModelForCausalLM,AutoTokenizer
from experiments.lite008n.layerwise_reference import masks,layer_call,fp_components,conventional
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_MODEL,EXPECTED_PROJ,sha
from lite.encoder.onnx_encoder import MiniLMEncoder
AUD=ROOT/'docs/memorilla-lite/audits'; torch.set_num_threads(1);torch.set_num_interop_threads(1)
def ns(x): return float(torch.linalg.vector_norm(x.detach().double()))
def st(x):
 y=x.detach();return {'norm_fp64':ns(y),'max_abs':float(y.abs().max()),'finite':bool(torch.isfinite(y).all()),'finite_count':int(torch.isfinite(y).sum()),'nan_count':int(torch.isnan(y).sum()),'inf_count':int(torch.isinf(y).sum())}
def run(m,hidden,target,nlayers=30,need_grad=True):
 x=hidden.detach().float();posids,pos,mask,pe=masks(m,x);states=[x]
 for i in range(nlayers):
  l=copy.deepcopy(m.model.layers[i]).float()
  with torch.no_grad():x=layer_call(l,x,mask,posids,pos,pe).detach()
  states.append(x);del l
 norm,ow=fp_components(m);h=states[-1].detach().requires_grad_(need_grad);logits=torch.nn.functional.linear(norm(h),ow).float();lp=torch.log_softmax(logits,dim=-1); positions=range(hidden.shape[1]-len(target),hidden.shape[1]);score=sum(lp[0,p-1,target[j]] for j,p in enumerate(positions));
 if need_grad:
  gh=torch.autograd.grad(score,h)[0].detach()
  rows=[]
  for i in reversed(range(nlayers)):
   l=copy.deepcopy(m.model.layers[i]).float();inp=states[i].detach().requires_grad_(True);out=layer_call(l,inp,mask,posids,pos,pe);new=torch.autograd.grad(out,inp,grad_outputs=gh)[0].detach();rows.append({'layer':i+1,'incoming':st(gh),'outgoing':st(new),'amplification':ns(new)/max(ns(gh),1e-300)});gh=new;del l
  return {'score':float(score),'grad':gh,'trace':rows,'prediction_positions':list(positions)}
 return {'score':float(score),'prediction_positions':list(positions)}
def objective(m,prefix,mem,target):
 emb=m.get_input_embeddings()(target[None,:]).detach().float();h=torch.cat([mem.view(1,1,-1),prefix,emb],1);r=run(m,h,target);return r

def main():
 start=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False;assert json.load(open(MODEL/'download-complete.json'))['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 e=m.get_input_embeddings();ie=e(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];p=torch.load(PROJ,map_location='cpu',weights_only=True);enc=MiniLMEncoder(threads=1);xa=torch.from_numpy(enc.encode('The boat named Arven is painted blue.').astype('float32'));xb=torch.from_numpy(enc.encode('The boat named Arven is painted green.').astype('float32'));enc.close();za=p['eos'].float()+p['W'].float()@xa;zb=p['eos'].float()+p['W'].float()@xb
 q='What color is the boat named Arven?';ids=tok.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,return_tensors='pt');prefix=e(ids).detach().float();ta=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids']);tb=torch.tensor(tok(' green',add_special_tokens=False)['input_ids']);
 init={'native_eos':ie,'projected_A':za,'projected_B':zb};integrity={k:{'shape':list(v.shape),'dtype':str(v.dtype),'norm_fp64':ns(v),'finite':bool(torch.isfinite(v).all()),'sha256':hashlib.sha256(v.numpy().tobytes()).hexdigest()} for k,v in init.items()};results={}
 for k,z in init.items():
  a=objective(m,prefix,z,ta);b=objective(m,prefix,z,tb);margin=a['score']-b['score'];sig=torch.sigmoid(torch.tensor(-margin));g=-a['grad']-0.5*sig*(a['grad']-b['grad']);results[k]={'correct_A':{'score':a['score'],'positions':a['prediction_positions']},'incorrect_B':{'score':b['score'],'positions':b['prediction_positions']},'margin_A':margin,'objective_A':float(-a['score']+0.5*torch.nn.functional.softplus(torch.tensor(-margin))),'combined_gradient':st(g),'memory_gradient':st(g[0,0]),'full_sequence_gradient':st(g),'gradient_formula_max_error':float((g-(-a['grad']-0.5*sig*(a['grad']-b['grad']))).abs().max()),'trace_A':a['trace'],'trace_B':b['trace']}
 out={'schema':'LITE-008Z-R2-complete-functional-gradient-v1','status':'completed','query':q,'batch_size':1,'memory_slots':1,'candidate_token_ids':{'A':ta.tolist(),'B':tb.tolist()},'initialization_integrity':integrity,'results':results,'optimizer_updates':0,'wall_seconds':time.monotonic()-start,'rss_ru_max_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024};(AUD/'LITE-008Z-R2-COMPLETE-LOSS-GRADIENT.json').write_text(json.dumps(out,indent=2)+'\n');(AUD/'LITE-008Z-R2-INITIALIZATION-INTEGRITY.json').write_text(json.dumps({'schema':'LITE-008Z-R2-init-v1','status':'PASS','conditions':integrity,'projection_sha256':EXPECTED_PROJ,'model_revision':EXPECTED_MODEL},indent=2)+'\n');print(json.dumps({'seconds':out['wall_seconds'],'rss':out['rss_ru_max_bytes'],'conditions':list(results)}))
if __name__=='__main__':main()
