"""Stage A remaining gates; frozen FD relative .10 / near-zero abs 1e-6.
Residual FP32 relative L2 <=1e-3, cosine >=.9999, forward max abs<=2e-5.
"""
import sys,json,copy,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from experiments.lite008z_r3_qualification import combined,forward_objective
from experiments.lite008n.layerwise_reference import masks,layer_call
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_PROJ,sha
from experiments.lite008z_r4_instruct_autograd import restricted_grad,compare
from experiments.lite008x_r2_supervisor import atomic_json
from transformers import AutoTokenizer,AutoModelForCausalLM
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission'
def main():
 mode=sys.argv[1]; t=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 assert sha(PROJ)==EXPECTED_PROJ
 e=m.get_input_embeddings();z=e(torch.tensor([t.eos_token_id])).detach().float().reshape(576)
 ids=t.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt');pre=e(ids).detach().float()
 a=torch.tensor([5681,4461]);b=torch.tensor([5681,2654])
 if mode=='native-b':
  with torch.autograd.set_multithreading_enabled(False):r=combined(m,pre,z,a,b,'B')
  g=r['gradient'][0,0];dirs=[('uniform',torch.ones_like(g)),('random_17',torch.randn(g.shape,generator=torch.Generator().manual_seed(17))),('random_29',torch.randn(g.shape,generator=torch.Generator().manual_seed(29))),('analytic',g)]
  rows=[]
  for name,d in dirs:
   d=d/d.norm()
   for eps in [.003,.01]:
    with torch.no_grad():plus=forward_objective(m,pre,z+eps*d,a,b,'B');minus=forward_objective(m,pre,z-eps*d,a,b,'B')
    ana=float((g*d).sum());num=(plus-minus)/(2*eps);err=abs(ana-num);rel=err/max(abs(ana),1e-8)
    rows.append({'direction':name,'epsilon':eps,'analytic':ana,'numeric':num,'positive':plus,'negative':minus,'absolute_error':err,'relative_error':rel,'passed':err<=1e-6 if abs(ana)<1e-5 else rel<=.1})
  out={'passed':all(x['passed'] for x in rows),'rows':rows,'objective':r['objective'],'margin':r['margin'],'gradient_norm':float(g.double().norm()),'gradient':g.tolist(),'depth':30,'optimizer_updates':0}
 elif mode=='residual':
  rows=[]
  for target in [a,b]:
   h=torch.cat([z.reshape(1,1,576),pre,e(target[None]).detach().float()],1);pi,p,mask,pe=masks(m,h);states=[h]
   for i in range(30):
    layer=copy.deepcopy(m.model.layers[i]).float()
    with torch.no_grad():h=layer_call(layer,h,mask,pi,p,pe).detach()
    states.append(h);del layer
   h=h.detach().requires_grad_(True);norm=copy.deepcopy(m.model.norm).float();ow=m.lm_head.weight.detach().float()
   logits=torch.nn.functional.linear(norm(h)[:,-3:-1],ow);score=torch.log_softmax(logits,-1)[0,torch.arange(2),target].sum();g=restricted_grad(score,h)[0].detach();del logits,score,norm,ow,h
   for i in reversed(range(30)):
    layer=copy.deepcopy(m.model.layers[i]).float();x=states[i].detach().requires_grad_(True);y=layer_call(layer,x,mask,pi,p,pe);ordinary=restricted_grad(y,x,g)[0].detach();del y
    if i in [0,15,29]:
     branch=layer.self_attn(hidden_states=layer.input_layernorm(x),attention_mask=mask,position_ids=pi,past_key_values=None,use_cache=False,cache_position=p,position_embeddings=pe)[0]
     mid=(x+branch).detach().requires_grad_(True);mlp=layer.mlp(layer.post_attention_layernorm(mid));mb=restricted_grad(mlp,mid,g)[0].detach();gm=g+mb;ab=restricted_grad(branch,x,gm)[0].detach();decomp=gm+ab
     with torch.no_grad():fo=layer_call(layer,x,mask,pi,p,pe);fd=mid+mlp
     cmp=compare(ordinary,decomp);fe=float((fo-fd).abs().max());row={'candidate':target.tolist(),'layer':i,'gradient_comparison':cmp,'forward_max_abs':fe,'attention_branch_norm':float(ab.double().norm()),'attention_identity_norm':float(gm.double().norm()),'mlp_branch_norm':float(mb.double().norm()),'mlp_identity_norm':float(g.double().norm()),'combined_norm':float(decomp.double().norm()),'passed':cmp['passed'] and fe<=2e-5};rows.append(row)
     del branch,mid,mlp,mb,gm,ab,decomp,fo,fd
    g=ordinary;del layer,x
  out={'passed':all(r['passed'] for r in rows),'rows':rows,'representative_layers':[0,15,29],'optimizer_updates':0}
 else:raise ValueError(mode)
 atomic_json(OUT/(mode+'.json'),out);print(json.dumps({k:v for k,v in out.items() if k not in ['rows','gradient']}));assert out['passed']
if __name__=='__main__':main()
