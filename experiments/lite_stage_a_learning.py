"""Stage A functional calibration and recoverable EOS memory learning.
Prospective fixed LR=.005, Adam default betas/eps, clip finite gradients at 1.
Stop per direction on post-update correct margin >=.1; at most 16 attempts.
"""
import sys,json,copy,time,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from experiments.lite008z_r3_qualification import combined
from experiments.lite008n.layerwise_reference import masks,layer_call
from experiments.lite008z_gradient_gate import MODEL,PROJ,EXPECTED_PROJ,sha
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite008w.work_units import atomic_torch
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission'
SOFT=Path.home()/'.cache/memorilla-lite/LITE-008W-R4/dd5bf13863707936678b156c4a94b8f08b479979ac2441592214d26aefa2abcb.soft_prompt.pt'
SOFT_SHA='b5b34ea7fa9d68659753f94ab9465d9df2c5835dd2a8f2b60c5fa114d8e736b7'
Q='What color is the boat named Arven?'
def score(m,pre,z,target):
 h=torch.cat(([z.reshape(1,1,576)] if z is not None else [])+[pre,m.get_input_embeddings()(target[None]).detach().float()],1)
 assert h.shape[1]<=64
 pi,p,mask,pe=masks(m,h)
 with torch.no_grad():
  for original in m.model.layers:
   layer=copy.deepcopy(original).float();h=layer_call(layer,h,mask,pi,p,pe);del layer
  norm=copy.deepcopy(m.model.norm).float();w=m.lm_head.weight.detach().float();logits=torch.nn.functional.linear(norm(h)[:,-3:-1],w)
  return float(torch.log_softmax(logits,-1)[0,torch.arange(2),target].sum())
def main():
 start=time.monotonic();mode=sys.argv[1]
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 assert torch.get_num_threads()==torch.get_num_interop_threads()==1
 t=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True);m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 assert sha(PROJ)==EXPECTED_PROJ
 e=m.get_input_embeddings();native=e(torch.tensor([t.eos_token_id])).detach().float().reshape(576)
 def prefix(q):
  ids=t.apply_chat_template([{'role':'user','content':q}],add_generation_prompt=True,return_tensors='pt');return e(ids).detach().float()
 pre=prefix(Q);a=torch.tensor([5681,4461]);b=torch.tensor([5681,2654])
 if mode=='controls':
  assert sha(SOFT)==SOFT_SHA
  soft=torch.load(SOFT,map_location='cpu',weights_only=True)['prompt'].float().reshape(576)
  rnd=torch.randn(576,generator=torch.Generator().manual_seed(8008));rnd=rnd/rnd.norm()*native.norm()
  rows={}
  for name,z in [('native_eos',native),('fixed_random',rnd),('historical_soft',soft),('no_memory',None)]:
   sa=score(m,pre,z,a);sb=score(m,pre,z,b);rows[name]={'a':sa,'b':sb,'margin_A':sa-sb,'probability_A':float(torch.exp(torch.tensor(sa))),'probability_B':float(torch.exp(torch.tensor(sb)))}
  for c,color in [('A','blue'),('B','green')]:
   pp=prefix('The boat named Arven is painted bright '+color+'. '+Q)
   sa=score(m,pp,None,a);sb=score(m,pp,None,b);margin=sa-sb if c=='A' else sb-sa
   rows['text_'+c]={'a':sa,'b':sb,'correct_margin':margin,'passed':margin>0,'sequence_length':pp.shape[1]+2}
  out={'rows':rows,'passed':all(rows['text_'+c]['passed'] for c in ['A','B']),'optimizer_updates':0,'lr_frozen':.005,'stop_margin':.1}
  atomic_json(OUT/'stage-a-controls.json',out);print(json.dumps(out));assert out['passed'];return
 if mode=='confirm':
  with torch.autograd.set_multithreading_enabled(False):r=combined(m,pre,native,a,b,'B')
  assert torch.isfinite(r['gradient']).all()
  out={'objective':r['objective'],'margin':r['margin'],'optimizer_updates':0,'intraop':torch.get_num_threads(),'interop':torch.get_num_interop_threads(),'gradient_finite':True}
  atomic_json(OUT/'cpu-policy-r3-confirmation.json',out);print(json.dumps(out));return
 assert mode=='train'
 assert json.loads((OUT/'stage-a-gate.json').read_text())['passed']
 assert json.loads((OUT/'stage-a-controls.json').read_text())['passed']
 c=sys.argv[2];count=int(sys.argv[3]);token=sys.argv[4];ck=OUT/('stage-a-'+c+'.pt');trajectory=[]
 state=None
 if ck.exists():
  meta=json.loads((OUT/('stage-a-'+c+'-trajectory.json')).read_text())
  ck=Path(meta.get('checkpoint_path',str(ck)))
  import io
  from experiments.lite_checkpoint_integrity import verified_bytes
  state=torch.load(io.BytesIO(verified_bytes(ck,meta['checkpoint_sha256'])),map_location='cpu',weights_only=True)
 z=(state['memory'] if state else native).clone().requires_grad_(True)
 opt=torch.optim.Adam([z],lr=.005)
 if state: opt.load_state_dict(state['optimizer']);trajectory=state['trajectory']
 auth=json.loads((OUT/'optimizer-ledger.json').read_text());unit=next(u for u in auth['units'] if u['token']==token)
 assert unit['direction']==c and unit['attempts']==count and unit['status']=='reserved'
 assert unit['checkpoint_completed']==len(trajectory)
 pending=Path(os.environ['MEMORILLA_WORK_OUTPUT']);pending.mkdir(parents=True,exist_ok=False)
 ck=pending/('stage-a-'+c+'.pt')
 for j in range(count):
  assert len(trajectory)<16
  with torch.autograd.set_multithreading_enabled(False):r=combined(m,pre,z.detach(),a,b,c)
  g=r['gradient'][0,0];assert torch.isfinite(g).all() and torch.isfinite(z).all()
  before=z.detach().clone();gn=float(g.double().norm());z.grad=g.clone();torch.nn.utils.clip_grad_norm_([z],1.0)
  with torch.autograd.set_multithreading_enabled(False):opt.step()
  opt.zero_grad(set_to_none=True);assert torch.isfinite(z).all()
  with torch.no_grad():post=combined(m,pre,z.detach(),a,b,c,need_grad=False)
  assert all(torch.isfinite(torch.tensor(post[k])) for k in ['objective','margin'])
  row={'update':len(trajectory)+1,'token':token,'pre_objective':r['objective'],'pre_a':r['a']['score'],'pre_b':r['b']['score'],'pre_margin':r['margin'],'gradient_norm':gn,'clipped':gn>1,'displacement':float((z.detach()-before).double().norm()),'memory_norm':float(z.detach().double().norm()),'displacement_from_eos':float((z.detach()-native).double().norm()),'post_objective':post['objective'],'post_margin':post['margin'],'post_a':post['a']['score'],'post_b':post['b']['score'],'seconds':time.monotonic()-start}
  trajectory.append(row)
  atomic_torch(ck,{'memory':z.detach(),'optimizer':opt.state_dict(),'trajectory':trajectory,'lr':.005,'direction':c})
  import shutil
  archive=pending/('stage-a-'+c+'-update-'+str(len(trajectory))+'.pt')
  assert not archive.exists()
  shutil.copyfile(ck,archive)
  atomic_json(pending/('stage-a-'+c+'-trajectory.json'),{'rows':trajectory,'checkpoint_sha256':sha(ck),'passed':post['margin']>0,'reached_stop':post['margin']>=.1})
  print(json.dumps(row),flush=True)
  if post['margin']>=.1:break
 assert all(p.grad is None and not p.requires_grad for p in m.parameters())
if __name__=='__main__':main()
