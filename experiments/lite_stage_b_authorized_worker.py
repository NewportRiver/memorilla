"""One authorized Stage B shared-D optimizer step."""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite_stage_b_worker import latent_slot, parameter_gradient, zero_D, atomic_torch, checkpoint_payload, verify_checkpoint
from memorilla_lite_runtime import DECODER as MODEL, PROJECTION as PROJ, DECODER_REVISION, DECODER_HASHES, BASIS, MANIFEST, OPTIMIZER_PROTOCOL

def contrastive_from_scores(score_correct, score_incorrect):
 margin=score_correct-score_incorrect
 return float(torch.nn.functional.softplus(torch.tensor(-margin))), float(-torch.sigmoid(torch.tensor(-margin)))

def contrastive(model, prefix, mem, a, b, correct, need_grad=True):
    # Stage B contract: loss=softplus(-(score_correct-score_incorrect)).
    # This deliberately does not call the historical combined() objective.
    from experiments.lite008z_r3_qualification import objective_and_grad
    ra=objective_and_grad(model,prefix,mem,a,need_grad); rb=objective_and_grad(model,prefix,mem,b,need_grad)
    margin=ra['score']-rb['score'] if correct=='A' else rb['score']-ra['score']
    coeff=-torch.sigmoid(torch.tensor(-margin,dtype=torch.float32))
    if need_grad:
        gz=coeff*(ra['grad'][0,0]-rb['grad'][0,0]) if correct=='A' else coeff*(rb['grad'][0,0]-ra['grad'][0,0])
    else:
        gz=None
    loss=float(torch.nn.functional.softplus(torch.tensor(-margin,dtype=torch.float32)))
    return {'loss':loss,'margin':margin,'score_correct':ra['score'] if correct=='A' else rb['score'],'score_incorrect':rb['score'] if correct=='A' else ra['score'],'gradient':gz,'a':ra,'b':rb}
def sha(path):
 h=hashlib.sha256();
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''): h.update(block)
 return h.hexdigest()
def load():
 man_path=ROOT/MANIFEST
 man=json.loads(man_path.read_text())
 if man['status']!='FROZEN_STAGE_B_LATENT_AUTHORIZED': raise RuntimeError('latent manifest not frozen')
 basis_path=BASIS
 basis=json.loads(basis_path.read_text())
 qual=json.loads((ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-QUALIFICATION.json').read_text())
 meta=json.loads((MODEL/'download-complete.json').read_text())
 if meta.get('revision') != DECODER_REVISION: raise RuntimeError('decoder revision mismatch')
 for name,expected in DECODER_HASHES.items():
  if sha(MODEL/name) != expected: raise RuntimeError('decoder artifact mismatch: '+name)
 features=qual['features']
 for row in man['rows']:
  if row['id']+'_a' in features:
   row['feature_vectors']={'a':features[row['id']+'_a']['feature'],'b':features[row['id']+'_b']['feature']}
   for orientation in ('a','b'):
    ids=row['candidate_token_ids']['ordinary_text'][orientation]
    qr=next(x for x in qual['rows'] if x['id']==row['id'])
    # The frozen qualification is the sole source of contextual/candidate IDs.
    expected=qr['text_competence']['results'][0 if orientation=='a' else 1]
    if ids['correct']!=expected['correct']['token_ids'] or ids['incorrect']!=expected['incorrect']['token_ids']:
     raise RuntimeError('frozen candidate token identity mismatch: '+row['id'])
    if ids['correct_positions']!=expected['correct']['positions'] or ids['incorrect_positions']!=expected['incorrect']['positions']:
     raise RuntimeError('frozen causal position mismatch: '+row['id'])
  row['_basis_path']=str(basis_path); row['_manifest_path']=str(man_path)
 return man,basis

def main():
 from transformers import AutoTokenizer, AutoModelForCausalLM
 ap=argparse.ArgumentParser(); ap.add_argument('--record',required=True); ap.add_argument('--orientation',choices=['a','b'],required=True); ap.add_argument('--checkpoint',default=''); ap.add_argument('--output',required=True); ap.add_argument('--step',type=int,default=1); ap.add_argument('--zero-update',action='store_true'); ap.add_argument('--authorization',default=''); args=ap.parse_args()
 if not args.zero_update:
  if not args.authorization: raise PermissionError('charged Stage B execution requires parent authorization')
  auth=json.loads(Path(args.authorization).read_text())
  required={'attempt_id','work_unit_id','record','orientation','expected_optimizer_step','expected_predecessor_checkpoint','manifest_sha256','optimizer_config','output','transaction_path'}
  if not required.issubset(auth): raise PermissionError('incomplete parent authorization')
  if auth['record']!=args.record or auth['orientation']!=args.orientation or auth['expected_optimizer_step']!=args.step: raise PermissionError('stale authorization binding')
  if str(Path(auth['output']).resolve())!=str(Path(args.output).resolve()): raise PermissionError('unauthorized output location')
  tx=json.loads(Path(auth['transaction_path']).read_text())
  if tx.get('attempt_id') != auth['attempt_id'] or tx.get('state') != 'RUNNING': raise PermissionError('reservation is not active')
  if tx.get('authorization_consumed'): raise PermissionError('authorization already consumed')
  if auth['manifest_sha256'] != tx.get('manifest_sha256') or auth['optimizer_protocol_sha256'] != tx.get('optimizer_protocol_sha256'): raise PermissionError('authorization identity mismatch')
 man,basis=load(); row=next(r for r in man['rows'] if r['id']==args.record)
 if row['partition']!='training': raise PermissionError('Stage B worker accepts training records only')
 manifest_sha=hashlib.sha256((ROOT/MANIFEST).read_bytes()).hexdigest()
 protocol=json.loads((ROOT/OPTIMIZER_PROTOCOL).read_text())
 protocol_sha=hashlib.sha256((ROOT/OPTIMIZER_PROTOCOL).read_bytes()).hexdigest()
 if not args.zero_update and auth['optimizer_protocol_sha256'] != protocol_sha: raise PermissionError('optimizer protocol mismatch')
 Q=torch.tensor(basis['basis'],dtype=torch.float32); p=torch.load(PROJ,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float(); D=zero_D(); opt=torch.optim.Adam([D],lr=protocol['learning_rate'],betas=tuple(protocol['betas']),eps=protocol['eps'])
 predecessor='GENESIS_ZERO_D'
 if args.checkpoint:
  state=verify_checkpoint(args.checkpoint,manifest_sha,basis['basis_sha256']); D=state['D'].float().requires_grad_(True); opt=torch.optim.Adam([D],lr=protocol['learning_rate'],betas=tuple(protocol['betas']),eps=protocol['eps']); opt.load_state_dict(state['optimizer']); predecessor=sha(args.checkpoint)
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.requires_grad_(False); model.eval(); model.config.use_cache=False; emb=model.get_input_embeddings()
 # Consume and verify the frozen contextual contract; never re-tokenize standalone answers.
 qids=torch.tensor(row['latent_memory_context']['prefix_token_ids'],dtype=torch.long).unsqueeze(0)
 if not row['latent_memory_context'].get('orientation_invariant'): raise ValueError('latent prefix is not orientation invariant')
 if qids.shape[1] + 1 > 64: raise ValueError('frozen latent prefix exceeds maximum sequence length')
 prefix=emb(qids).detach().float()
 frozen=row['candidate_token_ids']['ordinary_text'][args.orientation]
 a=torch.tensor(frozen['correct'] if args.orientation=='a' else frozen['incorrect'],dtype=torch.long)
 b=torch.tensor(frozen['incorrect'] if args.orientation=='a' else frozen['correct'],dtype=torch.long)
 if a.numel()==0 or b.numel()==0: raise ValueError('empty frozen continuation')
 expected_positions=list(range(1+qids.shape[1]+a.numel()-a.numel()-1,1+qids.shape[1]+a.numel()-1))
 if frozen.get('latent_prediction_positions') != expected_positions: raise ValueError('frozen latent causal position mismatch')
 if 1 + qids.shape[1] + a.numel() > 64 or 1 + qids.shape[1] + b.numel() > 64: raise ValueError('latent sequence exceeds maximum sequence length')
 feature=torch.tensor(row['feature_vectors'][args.orientation],dtype=torch.float32); z=latent_slot(eos,W,Q,feature,D); res=contrastive(model,prefix,z,a,b,args.orientation.upper()); gz=res['gradient'].detach(); gd=parameter_gradient(gz,Q,feature); pre={'loss':res['loss'],'margin':res['margin'],'score_correct':res['score_correct'],'score_incorrect':res['score_incorrect'],'gradient_z_norm':float(gz.norm()),'gradient_D_norm':float(gd.norm()),'D_norm':float(D.norm()),'optimizer_step':args.step-1}
 if not args.zero_update:
  D.grad=gd; torch.nn.utils.clip_grad_norm_([D],protocol['gradient_clip_norm']); opt.step(); opt.zero_grad(set_to_none=True)
 z2=latent_slot(eos,W,Q,feature,D); post=contrastive(model,prefix,z2,a,b,args.orientation.upper(),need_grad=False); payload=checkpoint_payload(D,opt.state_dict(),args.step if not args.zero_update else 0,manifest_sha,basis['basis_sha256'],basis['encoder_identity'],{'model':str(MODEL)},{'path':str(PROJ),'sha256':sha(PROJ)},predecessor,'stage-b-worker',0); payload['metrics']={'record':args.record,'orientation':args.orientation,'pre':pre,'post':{'loss':post['loss'],'margin':post['margin'],'score_correct':post['score_correct'],'score_incorrect':post['score_incorrect'],'D_norm':float(D.norm()),'z_displacement':float((z2-(eos+W@feature)).norm())},'zero_update':args.zero_update}; atomic_torch(args.output,payload); print(json.dumps(payload['metrics']))
if __name__=='__main__': main()
