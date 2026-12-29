"""R1 norm-balanced direct-update candidate worker.

This worker never imports or instantiates an optimizer and never promotes a checkpoint.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite_stage_b_authorized_worker import load as load_authorized, contrastive, sha
from experiments.lite_stage_b_worker import latent_slot, parameter_gradient
from experiments.lite_stage_b_gradient_methods import norm_balanced_direct_update, effective_displacement
from memorilla_lite_runtime import DECODER, PROJECTION, BASIS, MANIFEST, OPTIMIZER_PROTOCOL

def verify_persisted_authorization(transaction, authorization):
 required=('attempt_id','candidate_step','predecessor_sha256','protocol_sha256','manifest_sha256','basis_sha256','projection_sha256','decoder_sha256','target_effective_displacement','output')
 if transaction.get('state')!='RUNNING' or not transaction.get('authorization_consumed'): raise RuntimeError('worker authorization is not active')
 if any(k not in authorization for k in required): raise RuntimeError('incomplete persisted authorization')
 if any(k not in transaction for k in required): raise RuntimeError('incomplete transaction identity binding')
 for key in required:
  if key=='target_effective_displacement':
   if abs(float(transaction.get(key,authorization[key]))-float(authorization[key]))>1e-12: raise RuntimeError('authorization displacement mismatch')
  elif str(transaction.get(key,authorization[key])) != str(authorization[key]): raise RuntimeError(f'authorization binding mismatch: {key}')
 return True


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); ap.add_argument('--step',type=int,required=True); ap.add_argument('--target-displacement',type=float,required=True); ap.add_argument('--transaction',required=True); ap.add_argument('--authorization',required=True); args=ap.parse_args()
 transaction=json.loads(Path(args.transaction).read_text()); authorization=json.loads(Path(args.authorization).read_text()); verify_persisted_authorization(transaction,authorization)
 if float(args.target_displacement)!=float(authorization['target_effective_displacement']): raise RuntimeError('CLI displacement differs from persisted authorization')
 torch.set_num_threads(1)
 state=torch.load(args.checkpoint,map_location='cpu',weights_only=True); before=sha(args.checkpoint); D=state['D'].float().detach().clone()
 if tuple(D.shape)!=(576,8) or not torch.isfinite(D).all(): raise ValueError('invalid predecessor D')
 man,basis=load_authorized(); rows=[r for r in man['rows'] if r['partition']=='training'];
 if len(rows)!=4: raise ValueError('training pair contract requires 4 rows')
 from transformers import AutoTokenizer, AutoModelForCausalLM
 tok=AutoTokenizer.from_pretrained(str(DECODER),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(DECODER),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.requires_grad_(False); model.eval(); model.config.use_cache=False; emb=model.get_input_embeddings(); p=torch.load(PROJECTION,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float(); Q=torch.tensor(basis['basis'],dtype=torch.float32)
 grads=[]; feats=[]; pre=[]
 for row in rows:
  for side in ('a','b'):
   ids=torch.tensor(row['latent_memory_context']['prefix_token_ids'],dtype=torch.long).unsqueeze(0); prefix=emb(ids).detach().float(); frozen=row['candidate_token_ids']['ordinary_text'][side]; a=torch.tensor(frozen['correct'] if side=='a' else frozen['incorrect']); b=torch.tensor(frozen['incorrect'] if side=='a' else frozen['correct']); feature=torch.tensor(row['feature_vectors'][side],dtype=torch.float32); z=latent_slot(eos,W,Q,feature,D); r=contrastive(model,prefix,z,a,b,side.upper()); gz=r['gradient'].detach().float(); gd=parameter_gradient(gz,Q,feature).detach().float(); grads.append(gd); feats.append(Q.T@feature); pre.append({'id':row['id'],'orientation':side,'loss':r['loss'],'margin':float(r['margin']),'gradient_norm':float(gd.norm())})
 F=torch.stack(feats); candidate,delta=norm_balanced_direct_update(D,grads,F,args.target_displacement,max_cumulative_displacement=4.0); post=[]
 for row in rows:
  for side in ('a','b'):
   ids=torch.tensor(row['latent_memory_context']['prefix_token_ids'],dtype=torch.long).unsqueeze(0); prefix=emb(ids).detach().float(); frozen=row['candidate_token_ids']['ordinary_text'][side]; a=torch.tensor(frozen['correct'] if side=='a' else frozen['incorrect']); b=torch.tensor(frozen['incorrect'] if side=='a' else frozen['correct']); feature=torch.tensor(row['feature_vectors'][side],dtype=torch.float32); z=latent_slot(eos,W,Q,feature,candidate); r=contrastive(model,prefix,z,a,b,side.upper(),need_grad=False); post.append({'id':row['id'],'orientation':side,'loss':r['loss'],'margin':float(r['margin'])})
 payload={'schema':'LITE-008-STAGE-B-R1-CANDIDATE-v1','candidate_step':args.step,'predecessor_sha256':before,'manifest_sha256':hashlib.sha256((ROOT/MANIFEST).read_bytes()).hexdigest(),'optimizer_protocol_sha256':hashlib.sha256((ROOT/OPTIMIZER_PROTOCOL).read_bytes()).hexdigest(),'basis_sha256':basis['basis_sha256'],'method':'NORM_BALANCED_DIRECT_UPDATE','target_effective_displacement':args.target_displacement,'actual_effective_displacement':float(effective_displacement(delta,F)),'pre':pre,'post':post,'training_metrics':{'orientations':[{'pre_loss':float(x['loss']),'post_loss':float(y['loss']),'pre_correct':float(x['margin'])>0,'post_correct':float(y['margin'])>0} for x,y in zip(pre,post)],'mean_pre_loss':float(sum(x['loss'] for x in pre)/len(pre)),'mean_post_loss':float(sum(x['loss'] for x in post)/len(post))},'D':candidate,'optimizer_instantiated':False,'optimizer_updates':0,'source_checkpoint_immutable':True}
 out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); tmp=out.with_suffix('.tmp'); torch.save(payload,tmp); tmp.replace(out); print(json.dumps({k:payload[k] for k in ('schema','candidate_step','predecessor_sha256','target_effective_displacement','actual_effective_displacement','optimizer_instantiated','optimizer_updates')}))
if __name__=='__main__': main()
