import json,time,torch,resource,sys
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');sys.path.insert(0,str(ROOT))
from experiments.lite008z_r2_functional import *
def main():
 start=time.monotonic();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();e=m.get_input_embeddings();ie=e(torch.tensor([[tok.eos_token_id]])).detach().float()[0,0];p=torch.load(PROJ,map_location='cpu',weights_only=True);enc=MiniLMEncoder(threads=1);xa=torch.from_numpy(enc.encode('The boat named Arven is painted blue.').astype('float32'));xb=torch.from_numpy(enc.encode('The boat named Arven is painted green.').astype('float32'));enc.close();za=p['eos'].float()+p['W'].float()@xa;zb=p['eos'].float()+p['W'].float()@xb;ids=tok.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt');prefix=e(ids).detach().float();ta=torch.tensor(tok(' blue',add_special_tokens=False)['input_ids']);tb=torch.tensor(tok(' green',add_special_tokens=False)['input_ids']);
 def calc(z,correct):
  a=objective(m,prefix,z,ta);b=objective(m,prefix,z,tb); sc=a['score']-b['score'] if correct=='A' else b['score']-a['score']; loss=(-a['score'] if correct=='A' else -b['score'])+.5*float(torch.nn.functional.softplus(torch.tensor(-sc))); ga=a['grad'];gb=b['grad'];g=(-ga-.5*torch.sigmoid(torch.tensor(-sc))*(ga-gb)) if correct=='A' else (-gb-.5*torch.sigmoid(torch.tensor(-sc))*(gb-ga)); return loss,g
 out={'schema':'LITE-008Z-R2-multidirection-fd-v1','status':'completed','scales':[0.01,0.1],'relative_tolerance':0.10,'rows':{}}
 for name,z,correct in [('native_A',ie,'A'),('native_B',ie,'B'),('projected_A',za,'A'),('projected_B',zb,'B')]:
  base,g=calc(z,correct);d0=torch.ones_like(z);d0/=d0.norm();rows=[]
  for seed in [17,29]:
   d=torch.randn_like(z,generator=torch.Generator().manual_seed(seed));d/=d.norm();
   for label,direction in [('uniform',d0),(f'random_{seed}',d),('analytic',g[0,0]/g[0,0].norm())]:
    for eps in [0.01,0.1]:
     lp,_=calc(z+eps*direction,correct);lm,_=calc(z-eps*direction,correct);ana=float((g[0,0]*direction).sum());num=(lp-lm)/(2*eps);rows.append({'direction':label,'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':abs(ana-num),'relative_error':abs(ana-num)/max(abs(ana),1e-8),'sign_agreement':ana==0 or num==0 or ana*num>0,'perturbation_norm':float((eps*direction).norm())})
  out['rows'][name]={'correct_target':correct,'base_objective':base,'gradient_finite':bool(torch.isfinite(g).all()),'directions':rows}
 out['wall_seconds']=time.monotonic()-start;out['rss_ru_max_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;(AUD/'LITE-008Z-R2-MULTIDIRECTION-FINITE-DIFFERENCES.json').write_text(json.dumps(out,indent=2)+'\n');(AUD/'LITE-008Z-R2-COUNTERFACTUAL-GRADIENT-QUALIFICATION.json').write_text(json.dumps({'schema':'LITE-008Z-R2-counterfactual-v1','status':'completed','rows':{k:{'correct_target':v['correct_target'],'gradient_finite':v['gradient_finite'],'base_objective':v['base_objective']} for k,v in out['rows'].items()}},indent=2)+'\n');print(json.dumps({'seconds':out['wall_seconds'],'rss':out['rss_ru_max_bytes']}))
if __name__=='__main__':main()
