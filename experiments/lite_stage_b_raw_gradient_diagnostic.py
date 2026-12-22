"""Read-only common-checkpoint Stage B gradient diagnostic; never creates an optimizer."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite_stage_b_authorized_worker import load, contrastive, sha
from experiments.lite_stage_b_worker import latent_slot, parameter_gradient
from memorilla_lite_runtime import DECODER, PROJECTION as PROJ, BASIS, MANIFEST

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); args=ap.parse_args()
    started=time.monotonic(); checkpoint=Path(args.checkpoint); expected='9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba'
    if sha(checkpoint)!=expected: raise RuntimeError('checkpoint hash mismatch')
    man,basis=load(); state=torch.load(checkpoint,map_location='cpu',weights_only=True); D=state['D'].float().detach(); D0=D.clone()
    Q=torch.tensor(basis['basis'],dtype=torch.float32); p=torch.load(PROJ,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(DECODER),local_files_only=True,use_fast=True)
    model=AutoModelForCausalLM.from_pretrained(str(DECODER),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
    model.requires_grad_(False); model.eval(); model.config.use_cache=False; emb=model.get_input_embeddings()
    rows=[]
    for row in man['rows']:
      if row['partition']!='training': continue
      qids=torch.tensor(row['latent_memory_context']['prefix_token_ids'],dtype=torch.long).unsqueeze(0); prefix=emb(qids).detach().float()
      for orientation in ('a','b'):
        frozen=row['candidate_token_ids']['ordinary_text'][orientation]; a=torch.tensor(frozen['correct'] if orientation=='a' else frozen['incorrect'],dtype=torch.long); b=torch.tensor(frozen['incorrect'] if orientation=='a' else frozen['correct'],dtype=torch.long)
        feature=torch.tensor(row['feature_vectors'][orientation],dtype=torch.float32); u=Q.T@feature; z=latent_slot(eos,W,Q,feature,D)
        res=contrastive(model,prefix,z,a,b,orientation.upper(),need_grad=True); gz=res['gradient'].detach().float(); gd=parameter_gradient(gz,Q,feature).detach().float()
        rows.append({'id':row['id'],'orientation':orientation,'label':row['id']+':'+orientation,'feature':feature.tolist(),'projected_feature_u':u.tolist(),'loss':float(res['loss']),'margin':float(res['margin']),'gradient_z':gz.tolist(),'gradient_D':gd.tolist(),'gradient_z_norm':float(gz.norm()),'gradient_D_norm':float(gd.norm()),'gradient_D_sha256':hashlib.sha256(gd.numpy().tobytes()).hexdigest()})
        del z,res,gz,gd
      del prefix
    if not torch.equal(D,D0): raise RuntimeError('checkpoint D changed')
    out={'schema':'LITE-008-STAGE-B-R1-RAW-GRADIENT-DIAGNOSTIC-v1','read_only':True,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'manifest_sha256':hashlib.sha256((ROOT/MANIFEST).read_bytes()).hexdigest(),'basis_sha256':basis['basis_sha256'],'decoder':str(DECODER),'orientation_count':len(rows),'rows':rows,'optimizer_instantiated':False,'optimizer_update_count':0,'elapsed_seconds':time.monotonic()-started}
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'schema':out['schema'],'orientation_count':len(rows),'elapsed_seconds':out['elapsed_seconds'],'output':args.output}))
if __name__=='__main__': main()
