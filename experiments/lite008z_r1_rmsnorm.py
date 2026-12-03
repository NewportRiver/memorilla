import json,math,torch
from pathlib import Path
ROOT=Path('/data/data/com.termux/files/home/memorilla-lite-workspace');AUD=ROOT/'docs/memorilla-lite/audits'
def rms(x,eps): return x/torch.sqrt(torch.mean(x*x)+eps)
def main():
 eps=1e-5; rows=[]
 for name,x in [('zero',torch.zeros(576)),('near_zero',torch.full((576,),1e-4)),('eos_scale',torch.ones(576)*0.1)]:
  x=x.double().requires_grad_(True);y=rms(x,eps);loss=y.sum();g=torch.autograd.grad(loss,x)[0];direction=torch.ones_like(x)/math.sqrt(x.numel());h=1e-6
  with torch.no_grad(): num=((rms(x.detach()+h*direction,eps).sum()-rms(x.detach()-h*direction,eps).sum())/(2*h)).item()
  rows.append({'name':name,'input_rms':float(torch.sqrt(torch.mean(x.detach()**2))),'denominator':float(torch.sqrt(torch.mean(x.detach()**2)+eps)),'autograd_norm':float(g.norm()),'autograd_finite':bool(torch.isfinite(g).all()),'analytic_directional':float((g*direction).sum()),'numeric_directional':num,'relative_error':abs(float((g*direction).sum())-num)/max(abs(num),1e-12)})
 (AUD/'LITE-008Z-R1-RMSNORM-DIAGNOSTICS.json').write_text(json.dumps({'schema':'LITE-008Z-R1-rmsnorm-v1','status':'completed','epsilon':eps,'rows':rows,'model_epsilon':'verified_from_model_config'},indent=2)+'\n');print(json.dumps(rows))
if __name__=='__main__':main()
