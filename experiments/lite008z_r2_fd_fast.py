import sys,json,time,copy,resource,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from experiments.lite008z_r2_functional import *
def main():
 stt=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();e=m.get_input_embeddings();ie=e(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];p=torch.load(PROJ,map_location='cpu',weights_only=True);enc=MiniLMEncoder(threads=1);xa=torch.from_numpy(enc.encode('The boat named Arven is painted blue.').astype('float32'));xb=torch.from_numpy(enc.encode('The boat named Arven is painted green.').astype('float32'));enc.close();za=p['eos'].float()+p['W'].float()@xa;zb=p['eos'].float()+p['W'].float()@xb;ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt');prefix=e(ids).detach().float();ta=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids']);tb=torch.tensor(tok(' green',add_special_tokens=False)['input_ids']);layers=[copy.deepcopy(x).float() for x in m.model.layers];norm,ow=fp_components(m)
 def scores(z):
  h=torch.cat([z.view(1,1,-1),prefix],1); ea=e(ta[None,:]).detach().float();eb=e(tb[None,:]).detach().float();vals=[]
  for target,emb in [(ta,ea),(tb,eb)]:
   hh=torch.cat([h,emb],1);posids,pos,mask,pe=masks(m,hh);x=hh
   for l in layers:x=layer_call(l,x,mask,posids,pos,pe)
   lp=torch.log_softmax(torch.nn.functional.linear(norm(x),ow).float(),-1);start=hh.shape[1]-len(target);vals.append(float(sum(lp[0,p-1,target[j]] for j,p in enumerate(range(start,hh.shape[1])))))
  return vals
 def obj(z,c):
  a,b=scores(z);margin=a-b if c=='A' else b-a;return (-a if c=='A' else -b)+.5*float(torch.nn.functional.softplus(torch.tensor(-margin)))
 def grad(z,c): return calc(m,prefix,z,ta,tb,c)
 def calc(mm,pr,z,aa,bb,c):
  ra=objective(mm,pr,z,aa);rb=objective(mm,pr,z,bb);margin=ra['score']-rb['score'] if c=='A' else rb['score']-ra['score'];s=torch.sigmoid(torch.tensor(-margin));g=(-ra['grad']-.5*s*(ra['grad']-rb['grad'])) if c=='A' else (-rb['grad']-.5*s*(rb['grad']-ra['grad']));return float((-ra['score'] if c=='A' else -rb['score'])+.5*float(torch.nn.functional.softplus(torch.tensor(-margin)))),g
 out={'schema':'LITE-008Z-R2-multidirection-fd-v1','status':'completed','scales':[0.01,0.1],'relative_tolerance':0.10,'rows':{}}
 for name,z,c in [('native_A',ie,'A'),('native_B',ie,'B'),('projected_A',za,'A'),('projected_B',zb,'B')]:
  base,g=grad(z,c);d0=torch.ones_like(z);d0/=d0.norm();ds=[('uniform',d0)];
  for seed in [17,29]:
   d=torch.randn(z.shape,generator=torch.Generator().manual_seed(seed));d/=d.norm();ds.append((f'random_{seed}',d))
  ds.append(('analytic',g[0,0]/g[0,0].norm()));rows=[]
  for label,d in ds:
   for eps in [.01,.1]:
    lp=obj(z+eps*d,c);lm=obj(z-eps*d,c);ana=float((g[0,0]*d).sum());num=(lp-lm)/(2*eps);rows.append({'direction':label,'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':abs(ana-num),'relative_error':abs(ana-num)/max(abs(ana),1e-8),'sign_agreement':ana*num>0,'perturbation_norm':float((eps*d).norm())})
  out['rows'][name]={'correct_target':c,'base_objective':base,'gradient_finite':bool(torch.isfinite(g).all()),'directions':rows}
 out['wall_seconds']=time.monotonic()-stt;out['rss_ru_max_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;(AUD/'LITE-008Z-R2-MULTIDIRECTION-FINITE-DIFFERENCES.json').write_text(json.dumps(out,indent=2)+'\n');(AUD/'LITE-008Z-R2-COUNTERFACTUAL-GRADIENT-QUALIFICATION.json').write_text(json.dumps({'schema':'LITE-008Z-R2-counterfactual-v1','status':'completed','rows':{k:{'correct_target':v['correct_target'],'gradient_finite':v['gradient_finite'],'base_objective':v['base_objective']} for k,v in out['rows'].items()}},indent=2)+'\n');print(json.dumps({'seconds':out['wall_seconds'],'rss':out['rss_ru_max_bytes']}))
if __name__=='__main__':main()
