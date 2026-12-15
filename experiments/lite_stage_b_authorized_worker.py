"""One authorized Stage B shared-D optimizer step."""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite_stage_b_worker import latent_slot, parameter_gradient, zero_D, atomic_torch, checkpoint_payload, verify_checkpoint
from experiments.lite008z_r3_qualification import objective_and_grad, MODEL, PROJ

def contrastive_from_scores(score_correct, score_incorrect):
 margin=score_correct-score_incorrect
 return float(torch.nn.functional.softplus(torch.tensor(-margin))), float(-torch.sigmoid(torch.tensor(-margin)))

def contrastive(model, prefix, mem, a, b, correct):
 ra=objective_and_grad(model,prefix,mem,a,True); rb=objective_and_grad(model,prefix,mem,b,True)
 margin=ra['score']-rb['score'] if correct=='A' else rb['score']-ra['score']
 coeff=-torch.sigmoid(torch.tensor(-margin,dtype=torch.float32))
 gz=coeff*(ra['grad'][0,0]-rb['grad'][0,0]) if correct=='A' else coeff*(rb['grad'][0,0]-ra['grad'][0,0])
 loss=float(torch.nn.functional.softplus(torch.tensor(-margin,dtype=torch.float32)))
 return {'loss':loss,'margin':margin,'score_correct':ra['score'] if correct=='A' else rb['score'],'score_incorrect':rb['score'] if correct=='A' else ra['score'],'gradient':gz,'a':ra,'b':rb}
def sha(path):
 h=hashlib.sha256();
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''): h.update(block)
 return h.hexdigest()
from transformers import AutoTokenizer, AutoModelForCausalLM

def load():
 man=json.loads((ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-DATASET-MANIFEST.json').read_text())
 if man['status']!='FROZEN_STAGE_B_AUTHORIZED': raise RuntimeError('manifest not frozen')
 basis=json.loads((Path.home()/'.cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/training-basis-individual.json').read_text())
 qual=json.loads((ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-QUALIFICATION.json').read_text())
 features=qual['features']
 for row in man['rows']:
  if row['id']+'_a' in features:
   row['feature_vectors']={'a':features[row['id']+'_a']['feature'],'b':features[row['id']+'_b']['feature']}
 return man,basis

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--record',required=True); ap.add_argument('--orientation',choices=['a','b'],required=True); ap.add_argument('--checkpoint',default=''); ap.add_argument('--output',required=True); ap.add_argument('--step',type=int,default=1); ap.add_argument('--zero-update',action='store_true'); args=ap.parse_args()
 man,basis=load(); row=next(r for r in man['rows'] if r['id']==args.record)
 if row['partition']!='training': raise PermissionError('Stage B worker accepts training records only')
 manifest_sha=hashlib.sha256((ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-DATASET-MANIFEST.json').read_bytes()).hexdigest()
 Q=torch.tensor(basis['basis'],dtype=torch.float32); p=torch.load(PROJ,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float(); D=zero_D(); opt=torch.optim.Adam([D],lr=0.01)
 predecessor='GENESIS_ZERO_D'
 if args.checkpoint:
  state=verify_checkpoint(args.checkpoint,manifest_sha,basis['basis_sha256']); D=state['D'].float().requires_grad_(True); opt=torch.optim.Adam([D],lr=0.01); opt.load_state_dict(state['optimizer']); predecessor=sha(args.checkpoint)
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True); model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True); model.requires_grad_(False); model.eval(); model.config.use_cache=False; emb=model.get_input_embeddings()
 qids=tok.apply_chat_template([{'role':'user','content':row['query']}],add_generation_prompt=True,return_tensors='pt'); prefix=emb(qids).detach().float(); a=torch.tensor(tok(' '+row['answer_a'],add_special_tokens=False)['input_ids']); b=torch.tensor(tok(' '+row['answer_b'],add_special_tokens=False)['input_ids'])
 feature=torch.tensor(row['feature_vectors'][args.orientation],dtype=torch.float32); z=latent_slot(eos,W,Q,feature,D); res=contrastive(model,prefix,z,a,b,args.orientation.upper()); gz=res['gradient'].detach(); gd=parameter_gradient(gz,Q,feature); pre={'loss':res['loss'],'margin':res['margin'],'score_correct':res['score_correct'],'score_incorrect':res['score_incorrect'],'gradient_z_norm':float(gz.norm()),'gradient_D_norm':float(gd.norm()),'D_norm':float(D.norm()),'optimizer_step':args.step-1}
 if not args.zero_update:
  D.grad=gd; torch.nn.utils.clip_grad_norm_([D],1.0); opt.step(); opt.zero_grad(set_to_none=True)
 z2=latent_slot(eos,W,Q,feature,D); post=contrastive(model,prefix,z2,a,b,args.orientation.upper()); payload=checkpoint_payload(D,opt.state_dict(),args.step if not args.zero_update else 0,manifest_sha,basis['basis_sha256'],basis['encoder_identity'],{'model':str(MODEL)},{'path':str(PROJ),'sha256':sha(PROJ)},predecessor,'stage-b-worker',0); payload['metrics']={'record':args.record,'orientation':args.orientation,'pre':pre,'post':{'loss':post['loss'],'margin':post['margin'],'score_correct':post['score_correct'],'score_incorrect':post['score_incorrect'],'D_norm':float(D.norm()),'z_displacement':float((z2-(eos+W@feature)).norm())},'zero_update':args.zero_update}; atomic_torch(args.output,payload); print(json.dumps(payload['metrics']))
if __name__=='__main__': main()
