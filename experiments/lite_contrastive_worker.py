"""Contrastive-v1 scientific worker. Invoked only by the ledger-owning parent."""
import copy,io,json,math,os,sys,time,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch

MODEL=Path.home()/'.cache/memorilla-lite/LITE-008Z-R3/model'
PROJ=Path.home()/'.cache/memorilla-lite/LITE-008W-R3/projection_selected.pt'
EXPECTED_MODEL=''
EXPECTED_PROJ=''
def sha(path):
 import hashlib
 h=hashlib.sha256(); h.update(Path(path).read_bytes()); return h.hexdigest()
# Optional model/runtime dependencies are imported only by execution paths.
O=Path.home()/'.cache/memorilla-lite/standalone-mission';N=O/'contrastive-v1'
ALPHAS=[.12,.06,.03,.015,.0075,.003]
def scalars(a,b,c):
 correct,wrong=(a,b) if c=='A' else (b,a);margin=correct-wrong
 loss=float(torch.nn.functional.softplus(torch.tensor(-margin,dtype=torch.float64)))
 return {'a':a,'b':b,'correct':correct,'incorrect':wrong,'margin':margin,'contrastive_loss':loss,'historical_combined_loss':-correct+.5*loss,'absolute_correct_probability':math.exp(correct)}
def gradient(a,b,ga,gb,c):
 margin=a-b if c=='A' else b-a
 return -torch.sigmoid(torch.tensor(-margin))*(ga-gb if c=='A' else gb-ga)
def pair(m,pre,z,targets,c,grad=True):
 from experiments.lite008z_r3_qualification import objective_and_grad
 with torch.autograd.set_multithreading_enabled(False):
  r=[objective_and_grad(m,pre,z,t,need_grad=grad) for t in targets]
 out=scalars(r[0]['score'],r[1]['score'],c)
 if grad:out['gradient']=gradient(r[0]['score'],r[1]['score'],r[0]['grad'][0,0],r[1]['grad'][0,0],c)
 return out

def token_component(m,pre,z,target,index):
 from experiments.lite008n.layerwise_reference import masks,layer_call
 """Same qualified layerwise VJP, selecting exactly one causal score position."""
 x=torch.cat([z.view(1,1,-1),pre,m.get_input_embeddings()(target[None]).detach().float()],1)
 assert x.shape[1]<=64
 pi,p,mask,pe=masks(m,x);states=[x.detach()]
 for original in m.model.layers:
  layer=copy.deepcopy(original).float()
  with torch.no_grad():x=layer_call(layer,states[-1],mask,pi,p,pe).detach()
  states.append(x);del layer
 h=states[-1].requires_grad_(True);norm=copy.deepcopy(m.model.norm).float();w=m.lm_head.weight.detach().float()
 selected=norm(h)[:,-3:-1];lp=torch.log_softmax(torch.nn.functional.linear(selected,w),-1)
 score=lp[0,index,target[index]]
 with torch.autograd.set_multithreading_enabled(False):g=torch.autograd.grad(score,h)[0].detach()
 value=float(score.detach());del h,norm,w,selected,lp,score
 for i in reversed(range(len(m.model.layers))):
  layer=copy.deepcopy(m.model.layers[i]).float();h=states[i].detach().requires_grad_(True);y=layer_call(layer,h,mask,pi,p,pe)
  with torch.autograd.set_multithreading_enabled(False):g=torch.autograd.grad(y,h,g)[0].detach()
  del layer,h,y
 return value,g[0,0]

def synthetic():
 cases=[]
 for c in ['A','B']:
  for offset in [-5.,0.,5.]:
   z=torch.tensor([.2,-.7],requires_grad=True);ga=torch.tensor([2.,3.]);gb=torch.tensor([-1.,4.]);a=z@ga+offset;b=z@gb
   loss=torch.nn.functional.softplus(b-a if c=='A' else a-b)
   with torch.autograd.set_multithreading_enabled(False):g=torch.autograd.grad(loss,z)[0]
   manual=gradient(float(a.detach()),float(b.detach()),ga,gb,c)
   assert torch.allclose(g,manual,rtol=1e-6,atol=1e-7)
   d=-manual/manual.norm();assert abs(float(d.norm())-1)<1e-6
   assert float(manual@d)<0
   cases.append({'orientation':c,'offset':offset,'max_error':float((g-manual).abs().max())})
 return {'passed':True,'cases':cases,'optimizer_updates':0}

def load_model():
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from experiments.lite008n.layerwise_reference import masks,layer_call,fp_components
 assert json.loads((MODEL/'download-complete.json').read_text())['revision']==EXPECTED_MODEL and sha(PROJ)==EXPECTED_PROJ
 t=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True);m.requires_grad_(False);m.eval();m.config.use_cache=False
 ids=t.apply_chat_template([{'role':'user','content':'What color is the boat named Arven?'}],add_generation_prompt=True,return_tensors='pt')
 targets=[torch.tensor([5681,4461]),torch.tensor([5681,2654])]
 for text,target in zip([' bright blue',' bright green'],targets):
  assert t(t.decode(ids[0],skip_special_tokens=False)+text,add_special_tokens=False)['input_ids']==ids[0].tolist()+target.tolist()
 e=m.get_input_embeddings();return m,e(ids).detach().float(),e(torch.tensor([t.eos_token_id])).detach().float().reshape(576),targets

def decompose(m,pre,z,targets,payload):
 from experiments.lite008z_r3_qualification import objective_and_grad
 from experiments.lite008n.layerwise_reference import masks,layer_call,fp_components
 with torch.autograd.set_multithreading_enabled(False):complete=[objective_and_grad(m,pre,z,t) for t in targets]
 parts=[[token_component(m,pre,z,t,i) for i in [0,1]] for t in targets]
 ga,gb=[r['grad'][0,0] for r in complete];a,b=[r['score'] for r in complete];new=gradient(a,b,ga,gb,'B');old=-gb+.5*new
 vectors={'A_shared':parts[0][0][1],'A_second':parts[0][1][1],'A_complete':ga,'B_shared':parts[1][0][1],'B_second':parts[1][1][1],'B_complete':gb,'B_NLL':-gb,'old_contrastive_component':.5*new,'new_contrastive':new,'old_objective':old,'B_margin':gb-ga}
 raw=payload/'gradients.pt';atomic_torch(raw,vectors)
 stats={name:{'norm':float(g.double().norm()),'finite':bool(torch.isfinite(g).all())} for name,g in vectors.items()}
 relations={}
 for x,y in itertools.combinations(vectors,2):
  u,v=vectors[x].double(),vectors[y].double();relations[x+'__'+y]={'dot':float(u@v),'cosine':float(torch.nn.functional.cosine_similarity(u,v,dim=0))}
 slopes={}
 for name,g in [('old_descent',old),('new_descent',new)]:
  direction=-g.double()/g.double().norm();slopes[name]={key:float(v.double()@direction) for key,v in vectors.items()}
 cancellation={'score_abs':abs(parts[0][0][0]-parts[1][0][0]),'gradient_relative':float((parts[0][0][1]-parts[1][0][1]).double().norm()/parts[0][0][1].double().norm())}
 sums=[{'score_abs':abs(sum(v[0] for v in part)-r['score']),'gradient_relative':float((part[0][1]+part[1][1]-r['grad'][0,0]).double().norm()/r['grad'][0,0].double().norm())} for part,r in zip(parts,complete)]
 passed=cancellation['score_abs']<=2e-5 and cancellation['gradient_relative']<=1e-3 and all(s['score_abs']<=2e-5 and s['gradient_relative']<=1e-3 for s in sums) and all(s['finite'] for s in stats.values())
 return {'passed':passed,'scores':{'A':{'shared':parts[0][0][0],'second':parts[0][1][0],'complete':a},'B':{'shared':parts[1][0][0],'second':parts[1][1][0],'complete':b}},'B_objectives':scalars(a,b,'B'),'gradient_stats':stats,'dot_cosines':relations,'directional_derivatives':slopes,'shared_cancellation':cancellation,'token_sum_checks':sums,'gradient_file':str(raw),'gradient_sha256':sha(raw),'optimizer_updates':0}

def reduced(m,pre,z,targets):
 seq=[reference.sequential_score(m,z,pre,t,2) for t in targets];rows={}
 for c in ['A','B']:
  leaf=z.clone().requires_grad_(True);a,_=reference.conventional_score(m,leaf,pre,targets[0],2);b,_=reference.conventional_score(m,leaf,pre,targets[1],2)
  loss=torch.nn.functional.softplus(b-a if c=='A' else a-b)
  g=reference.restricted_grad(loss,leaf)[0].detach();sg=gradient(seq[0][0],seq[1][0],seq[0][2],seq[1][2],c)
  comparison=reference.compare(g,sg);err=abs(float(loss.detach())-scalars(seq[0][0],seq[1][0],c)['contrastive_loss'])
  rows[c]={'gradient_comparison':comparison,'loss_error':err,'passed':comparison['passed'] and err<=2e-5};del leaf,a,b,loss,g
 return {'passed':all(r['passed'] for r in rows.values()),'depth':2,'rows':rows,'optimizer_updates':0}

def finite_difference(m,pre,z,targets):
 analytic={c:pair(m,pre,z,targets,c) for c in ['A','B']};g=analytic['B']['gradient'];rnd=torch.randn(576,generator=torch.Generator().manual_seed(17));directions={'B_gradient':g/g.norm(),'random17':rnd/rnd.norm()};rows=[]
 for name,d in directions.items():
  for eps in [.003,.01]:
   plus=pair(m,pre,z+eps*d,targets,'A',False);minus=pair(m,pre,z-eps*d,targets,'A',False)
   for c in ['A','B']:
    lp=scalars(plus['a'],plus['b'],c)['contrastive_loss'];lm=scalars(minus['a'],minus['b'],c)['contrastive_loss'];num=(lp-lm)/(2*eps);ana=float(analytic[c]['gradient'].double()@d.double());err=abs(ana-num);rel=err/max(abs(ana),1e-30)
    rows.append({'direction':name,'epsilon':eps,'orientation':c,'analytic':ana,'numeric':num,'absolute_error':err,'relative_error':rel,'passed':math.isfinite(num) and (err<=1e-4 or rel<=.05) and (abs(ana)<=1e-4 or ana*num>0)})
 return {'passed':all(r['passed'] for r in rows),'rows':rows,'optimizer_updates':0}

def train(m,pre,native,targets,c,token,payload):
 meta_path=N/('accepted-'+c+'.json');trajectory=[];z=native.clone();baseline=pair(m,pre,native,targets,c,False)
 if meta_path.exists():
  meta=json.loads(meta_path.read_text());state=torch.load(io.BytesIO(verified_bytes(Path(meta['checkpoint']),meta['sha256'])),map_location='cpu',weights_only=True)
  z=state['memory'];trajectory=state['trajectory'];baseline=state['baseline']
 pre_result=pair(m,pre,z,targets,c);g=pre_result.pop('gradient');norm=float(g.double().norm());assert torch.isfinite(g).all() and norm>0
 if trajectory:
  previous=trajectory[-1]['post'];assert all(pre_result[k]==previous[k] for k in ['a','b','margin','contrastive_loss','historical_combined_loss'])
 direction=-g/g.norm();trials=[];accepted=None;candidate=None
 for alpha in ALPHAS:
  trial={'alpha':alpha,'status':'reserved','started_monotonic':time.monotonic()};trials.append(trial);atomic_json(payload/'trials.json',trials)
  proposed=z+alpha*direction;distance=float((proposed-native).double().norm())
  if distance>3.36:trial.update(status='rejected_displacement',distance_from_eos=distance)
  else:
   result=pair(m,pre,proposed,targets,c,False);valid=all(math.isfinite(v) for v in result.values()) and result['margin']>=pre_result['margin']+.0001
   trial.update(status='accepted' if valid else 'rejected_margin_or_nonfinite',result=result,distance_from_eos=distance)
   if valid:accepted=result;candidate=proposed
  trial['elapsed_seconds']=time.monotonic()-trial['started_monotonic'];atomic_json(payload/'trials.json',trials)
  if accepted is not None:break
 row={'token':token,'orientation':c,'pre':pre_result,'gradient_norm':norm,'trials':trials,'accepted':accepted is not None,'post':accepted,'baseline':baseline}
 if accepted is not None:
  row.update(displacement=float((candidate-z).double().norm()),displacement_from_eos=float((candidate-native).double().norm()),memory_norm=float(candidate.double().norm()))
  trajectory.append(row);ck=payload/'memory.pt';atomic_torch(ck,{'memory':candidate,'trajectory':trajectory,'baseline':baseline,'optimizer':'normalized gradient, no momentum','orientation':c})
  row.update(checkpoint=str(ck),sha256=sha(ck))
  row['functional_pass']=accepted['margin']>=.1 and accepted['correct']>=baseline['correct'] and (c=='B' or accepted['margin']>=baseline['margin']+.1)
 else:row['functional_pass']=False
 return row

def main():
 mode=sys.argv[1];payload=Path(os.environ['CONTRASTIVE_OUTPUT']);payload.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 assert torch.get_num_interop_threads()==torch.get_num_threads()==1
 if mode=='synthetic':out=synthetic()
 else:
  m,pre,native,targets=load_model()
  if mode.startswith('decompose'):
   z=native
   if mode=='decompose-history':
    meta=json.loads((O/'stage-a-B-trajectory.json').read_text());assert meta['checkpoint_sha256']=='4f5be141609fd54d34c61821bb70d0dcd160e097cafb039d1f6ac25e50f99dc3'
    z=torch.load(io.BytesIO(verified_bytes(Path(meta['checkpoint_path']),meta['checkpoint_sha256'])),map_location='cpu',weights_only=True)['memory']
   out=decompose(m,pre,z,targets,payload)
  elif mode=='qualify-reduced':out=reduced(m,pre,native,targets)
  elif mode=='qualify-fd':out=finite_difference(m,pre,native,targets)
  elif mode=='train':out=train(m,pre,native,targets,sys.argv[2],sys.argv[3],payload)
  else:raise ValueError(mode)
  assert sha(PROJ)==EXPECTED_PROJ and all(not p.requires_grad and p.grad is None for p in m.parameters())
 out['mode']=mode;atomic_json(payload/'output.json',out);print(json.dumps({k:v for k,v in out.items() if k in ['passed','functional_pass','accepted','mode','post']}),flush=True)
if __name__=='__main__':main()
