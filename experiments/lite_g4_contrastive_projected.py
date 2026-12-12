"""Corrected bounded G4 projected-memory qualification; no optimizer updates."""
import copy,hashlib,json,math,sys,traceback,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008z_r3_qualification import objective_and_grad
from experiments.lite_contrastive_worker import scalars,gradient,load_model
from experiments.lite008n.layerwise_reference import masks,layer_call
from experiments.lite008z_gradient_gate import PROJ,sha
from experiments.lite008x_r2_supervisor import atomic_json
OUT=Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected'
TOL={'fd_relative':.05,'fd_abs':1e-4,'jvp_relative':1e-3,'jvp_abs':1e-4,'autograd_relative_l2':1e-3,'autograd_cosine':.9999,'autograd_norm_ratio_error':1e-3}
EXPECTED={'projected_A':'1d977706c4db069697070d1137f45d06e0071700c544ec99230f5b6b527f0dc3','projected_B':'7341fbdd4a76a351e5e5186ceed605a62305641f850e129c46f721a2cacb4a27'}
def objective_forward(m,pre,z,a,b,c):
    ra=objective_and_grad(m,pre,z,a,need_grad=False);rb=objective_and_grad(m,pre,z,b,need_grad=False)
    return scalars(ra['score'],rb['score'],c)['contrastive_loss']
def causal_prediction_slice(sequence_length, candidate_length):
    """Return hidden positions that causally predict a T-token continuation.

    The final hidden position is the prediction context for the token after the
    sequence, not the hidden state for the final candidate token itself.
    """
    if candidate_length < 1 or sequence_length <= candidate_length:
        raise ValueError('candidate must have a preceding prediction position')
    return slice(sequence_length - candidate_length - 1, sequence_length - 1)
def full_objective(m,pre,z,a,b,c,depth=None):
    # Differentiable forward path used only by official JVP/autograd checks.
    ea=m.get_input_embeddings();h=torch.cat([z.reshape(1,1,-1),pre,ea(a[None]).detach().float()],1);hb=torch.cat([z.reshape(1,1,-1),pre,ea(b[None]).detach().float()],1)
    if depth is None: depth=len(m.model.layers)
    def run(x):
        pi,p,mask,pe=masks(m,x)
        for original in m.model.layers[:depth]:
            x=layer_call(copy.deepcopy(original).float(),x,mask,pi,p,pe)
        norm=copy.deepcopy(m.model.norm).float();w=m.lm_head.weight.detach().float();return norm(x)
    ha,hb=run(h),run(hb);w=m.lm_head.weight.detach().float();
    sa=causal_prediction_slice(ha.shape[1],len(a)); sb=causal_prediction_slice(hb.shape[1],len(b))
    lga=torch.log_softmax(torch.nn.functional.linear(ha[:,sa,:],w),-1);lgb=torch.log_softmax(torch.nn.functional.linear(hb[:,sb,:],w),-1)
    la=lga[0,torch.arange(len(a)),a].sum();lb=lgb[0,torch.arange(len(b)),b].sum();return torch.nn.functional.softplus((lb-la) if c=='A' else (la-lb))
def fd_rows(m,pre,z,a,b,c,d,gradient_value,space):
 rows=[]
 for eps in [.003,.01,.0003,.001]:
  with torch.no_grad(): plus=objective_forward(m,pre,z+eps*d,a,b,c);minus=objective_forward(m,pre,z-eps*d,a,b,c)
  num=(plus-minus)/(2*eps);ana=float(gradient_value.double()@d.double());err=abs(ana-num);rel=err/max(abs(ana),1e-30);primary=eps in [.003,.01]
  rows.append({'space':space,'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':err,'relative_error':rel,'sign_agreement':bool(ana*num>0) if abs(ana)>1e-4 else True,'primary':primary,'passed':err<=TOL['fd_abs'] or rel<=TOL['fd_relative']})
 return rows
def compare(x,y):
 x=x.double().flatten();y=y.double().flatten();cos=float(torch.nn.functional.cosine_similarity(x,y,dim=0));rel=float((x-y).norm()/max(x.norm(),torch.tensor(1e-30)));ratio=float(y.norm()/max(x.norm(),torch.tensor(1e-30)));return {'relative_l2':rel,'max_abs':float((x-y).abs().max()),'cosine':cos,'norm_ratio':ratio,'norm_ratio_error':abs(ratio-1),'passed':rel<=TOL['autograd_relative_l2'] and cos>=TOL['autograd_cosine'] and abs(ratio-1)<=TOL['autograd_norm_ratio_error']}
def main():
 torch.set_num_threads(1)
 if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
 # Calibration vectors were encoded and sealed by the preceding supervised work unit.
 cal=json.loads((Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/calibration.json').read_text());xa=torch.tensor(cal['vectors'][0],dtype=torch.float32);xb=torch.tensor(cal['vectors'][1],dtype=torch.float32)
 m,pre,native,targets=load_model();a,b=targets
 features_path=Path.home()/'.cache/memorilla-lite/LITE-008W-R2/features.json';features=json.loads(features_path.read_text())['features'];train=[r for r in features if r.get('partition')=='teacher_training'][:8];ids=[r['id'] for r in train];X=torch.tensor([r['feature'] for r in train],dtype=torch.float64).T;rank=int(torch.linalg.matrix_rank(X).item());Q=torch.linalg.qr(X,mode='reduced').Q.float();qorth=float((Q.T@Q-torch.eye(Q.shape[1])).abs().max());proj=torch.load(PROJ,map_location='cpu',weights_only=True);W=proj['W'].float();eos=proj['eos'].float();
 # Exact R3 calibration evidence, not historical feature rows.
 xs={'projected_A':xa,'projected_B':xb};conditions={k:eos+W@x for k,x in xs.items()};integrity={'feature_file':str(features_path),'feature_file_sha256':sha(features_path),'training_row_ids':ids,'training_feature_rank':rank,'Q_shape':list(Q.shape),'Q_sha256':hashlib.sha256(Q.numpy().tobytes()).hexdigest(),'Q_max_orthogonality_error':qorth,'projection_sha256':sha(PROJ),'operating_points':{k:{'sha256':hashlib.sha256(v.numpy().tobytes()).hexdigest(),'norm_fp64':float(v.double().norm())} for k,v in conditions.items()},'expected_operating_point_hashes':EXPECTED}
 out={'schema':'LITE-008-G4-CONTRASTIVE-CORRECTED','tolerances':TOL,'integrity':integrity,'rows':{},'optimizer_updates':0}
 for name,z in conditions.items():
  c='A' if name.endswith('A') else 'B';r=objective_and_grad(m,pre,z,a if c=='A' else b);rb=objective_and_grad(m,pre,z,b if c=='A' else a);# scores in A/B order for authoritative gradient
  ra=objective_and_grad(m,pre,z,a);rbb=objective_and_grad(m,pre,z,b);g=gradient(ra['score'],rbb['score'],ra['grad'][0,0],rbb['grad'][0,0],c);d=g/g.norm();memfd=fd_rows(m,pre,z,a,b,c,d,g,'memory')
  # Actual D autograd through differentiable parameter; no detached scalar substitution.
  x=xs[name];u=Q.T@x;D=torch.zeros((576,8),requires_grad=True);zd=eos+W@x+D@u;loss=full_objective(m,pre,zd,a,b,c,depth=2);gd=torch.autograd.grad(loss,D)[0];outer=torch.outer(g,u);auto=compare(outer,gd)
  H=gd/gd.norm();paramfd=[]
  for eps in [.003,.01,.0003,.001]:
   with torch.no_grad():lp=full_objective(m,pre,eos+W@x+(D+eps*H)@u,a,b,c);lm=full_objective(m,pre,eos+W@x+(D-eps*H)@u,a,b,c)
   num=float((lp-lm)/(2*eps));ana=float((gd*H).sum());err=abs(ana-num);rel=err/max(abs(ana),1e-30);paramfd.append({'epsilon':eps,'analytic':ana,'numeric':num,'absolute_error':err,'relative_error':rel,'primary':eps in [.003,.01],'passed':err<=TOL['fd_abs'] or rel<=TOL['fd_relative']})
  # Official forward-mode JVP, with actual exception retained if unsupported.
  jvp={'status':'NOT_RUN'}
  try:
   tangent=d;val,tan=torch.autograd.functional.jvp(lambda q:full_objective(m,pre,q,a,b,c),(z.detach(),),(tangent,),create_graph=False,strict=True);ana=float(g.double()@tangent.double());num=float(tan);err=abs(ana-num);jvp={'status':'PASS' if err<=TOL['jvp_abs'] or err/max(abs(ana),1e-30)<=TOL['jvp_relative'] else 'FAIL','analytic':ana,'jvp':num,'absolute_error':err,'relative_error':err/max(abs(ana),1e-30),'method':'torch.autograd.functional.jvp'}
  except Exception as e:jvp={'status':'UNSUPPORTED_OR_FAILED','exception_type':type(e).__name__,'exception':str(e),'traceback':traceback.format_exc(limit=3)}
  out['rows'][name]={'orientation':c,'scores':{'A':ra['score'],'B':rbb['score']},'margin':scalars(ra['score'],rbb['score'],c)['margin'],'gradient_norm':float(g.double().norm()),'memory_fd':memfd,'parameter_autograd':auto,'parameter_gradient_connected':gd.grad_fn is not None,'parameter_fd':paramfd,'independent_jvp':jvp,'passed':all(q['passed'] and (not q['primary'] or q['sign_agreement']) for q in memfd+paramfd) and auto['passed'] and jvp.get('status')=='PASS'}
 out['passed']=all(v['passed'] for v in out['rows'].values()) and integrity['training_feature_rank']==8 and integrity['Q_max_orthogonality_error']<1e-5 and all(integrity['operating_points'][k]['sha256']==EXPECTED[k] for k in EXPECTED)
 OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'corrected-result.json',out);print(json.dumps({'passed':out['passed'],'integrity':integrity,'rows':out['rows']}));assert out['passed']
if __name__=='__main__':main()
