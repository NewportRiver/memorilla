"""Read-only forward-only Stage B scientific evaluator.
Never writes D, optimizer state, or an authoritative checkpoint.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from experiments.lite_stage_b_worker import latent_slot, zero_D
from experiments.lite_stage_b_authorized_worker import load, contrastive, sha
from memorilla_lite_runtime import DECODER, PROJECTION as PROJ, OPTIMIZER_PROTOCOL, MANIFEST, BASIS

def evaluate(checkpoint, output, manifest_path=None):
    started=time.time(); man,basis=load()
    if manifest_path is not None:
        supplied=Path(manifest_path)
        if not supplied.exists(): raise FileNotFoundError(supplied)
        candidate=json.loads(supplied.read_text())
        if candidate.get('protected_holdout_accessed') is not False: raise RuntimeError('confirmation holdout contract invalid')
        if candidate.get('partition') not in (None,'fresh_confirmation'): raise RuntimeError('confirmation partition invalid')
        rows=candidate.get('rows',[])
        if len(rows)!=4 or len({r.get('id') for r in rows})!=4: raise RuntimeError('confirmation denominator or duplicate failure')
        for row in rows:
            if row.get('partition')!='fresh_confirmation' or 'feature_vectors' not in row or 'candidate_token_ids' not in row: raise RuntimeError('confirmation row contract invalid')
            if set(row['feature_vectors'])!={'a','b'}: raise RuntimeError('confirmation features incomplete')
        man={'rows':[dict(r, partition='training') for r in rows]}
        basis=json.loads(Path(BASIS).read_text())
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    D=state['D'].float().detach().clone()
    before=sha(checkpoint); d_before=D.detach().clone()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(str(DECODER),local_files_only=True,use_fast=True)
    model=AutoModelForCausalLM.from_pretrained(str(DECODER),local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
    model.requires_grad_(False); model.eval(); model.config.use_cache=False
    emb=model.get_input_embeddings()
    p=torch.load(PROJ,map_location='cpu',weights_only=True); W=p['W'].float(); eos=p['eos'].float()
    Q=torch.tensor(basis['basis'],dtype=torch.float32)
    rows=[]
    for row in man['rows']:
        prefix_ids=torch.tensor(row['latent_memory_context']['prefix_token_ids'],dtype=torch.long).unsqueeze(0)
        prefix=emb(prefix_ids).detach().float()
        for orientation in ('a','b'):
            frozen=row['candidate_token_ids']['ordinary_text'][orientation]
            a=torch.tensor(frozen['correct'] if orientation=='a' else frozen['incorrect'],dtype=torch.long)
            b=torch.tensor(frozen['incorrect'] if orientation=='a' else frozen['correct'],dtype=torch.long)
            feature=torch.tensor(row['feature_vectors'][orientation],dtype=torch.float32)
            z=latent_slot(eos,W,Q,feature,D)
            result=contrastive(model,prefix,z,a,b,orientation.upper(),need_grad=False)
            z0=latent_slot(eos,W,Q,feature,zero_D())
            base=contrastive(model,prefix,z0,a,b,orientation.upper(),need_grad=False)
            rows.append({'id':row['id'],'partition':row['partition'],'orientation':orientation,'margin':float(result['margin']),'loss':result['loss'],'score_correct':float(result['score_correct']),'score_incorrect':float(result['score_incorrect']),'absolute_correct_probability':float(torch.exp(torch.tensor(result['score_correct'])).item()),'baseline_margin':float(base['margin']),'baseline_loss':base['loss'],'reversal':bool(result['margin']>0),'tie':bool(result['margin']==0)})
    training=[r for r in rows if r['partition']=='training']; development=[r for r in rows if r['partition']=='independent_development']
    def summary(xs):
        by={}
        for r in xs: by.setdefault(r['id'],[]).append(r)
        complete=sum(len(v)==2 and all(x['reversal'] and not x['tie'] for x in v) for v in by.values())
        return {'pairs':len(by),'complete_reversals':complete,'minimum_required':3,'pass':complete>=3,'rows':xs}
    result={'schema':'LITE-008-STAGE-B-EVALUATION-v1','read_only':True,'checkpoint':str(checkpoint),'checkpoint_sha256_before':before,'checkpoint_sha256_after':sha(checkpoint),'D_equal_after':bool(torch.equal(D,d_before)),'optimizer_state_touched':False,'manifest_sha256':hashlib.sha256((ROOT/MANIFEST).read_bytes()).hexdigest(),'optimizer_protocol_sha256':hashlib.sha256((ROOT/OPTIMIZER_PROTOCOL).read_bytes()).hexdigest(),'training':summary(training),'independent_development':summary(development),'elapsed_seconds':time.time()-started}
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('schema','checkpoint_sha256_before','checkpoint_sha256_after','D_equal_after','optimizer_state_touched','training','independent_development','elapsed_seconds')}))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); args=ap.parse_args(); evaluate(args.checkpoint,args.output)
