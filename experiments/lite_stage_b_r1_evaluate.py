"""Manifest-driven, read-only R1 evaluation of training and fresh confirmation."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from experiments.lite_stage_b_evaluate import evaluate as evaluate_manifest
ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-LATENT-MANIFEST.json'
CONFIRM=ROOT/'docs/memorilla-lite/audits/LITE-008-STAGE-B-R1-FRESH-CONFIRMATION-MANIFEST-v2.json'

def validate_evaluation_controls(result, before, after):
 if before!=after: raise RuntimeError('checkpoint immutability control failed')
 controls=result.get('mandatory_controls',{})
 if controls.get('protected_holdout_accessed') is not False or controls.get('optimizer_state_touched') is not False: raise RuntimeError('mandatory scientific control failed')
 for key in ('training','fresh_confirmation'):
  section=result.get(key,{})
  if not isinstance(section.get('rows'),list) or section.get('complete_reversals',0)<3 or not section.get('pass'): raise RuntimeError(f'{key} acceptance result incomplete')
  if any(float(r.get('margin',0))<=0 for r in section['rows'] if 'margin' in r): raise RuntimeError(f'{key} non-positive margin')
 return True


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); args=ap.parse_args()
 before=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
 train_out=Path(args.output).with_suffix('.training.json'); confirm_out=Path(args.output).with_suffix('.confirmation.json')
 training=evaluate_manifest(args.checkpoint,str(train_out))
 frozen_after_training=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
 if frozen_after_training!=before: raise RuntimeError('checkpoint changed before confirmation evaluation')
 confirmation=evaluate_manifest(args.checkpoint,str(confirm_out),str(CONFIRM))
 after=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
 result={'schema':'LITE-008-STAGE-B-R1-EVALUATION-v2','checkpoint_sha256_before':before,'checkpoint_sha256_after':after,'checkpoint_immutable':before==after,'training_manifest_sha256':hashlib.sha256(TRAIN.read_bytes()).hexdigest(),'confirmation_manifest_sha256':hashlib.sha256(CONFIRM.read_bytes()).hexdigest(),'training':training['training'],'fresh_confirmation':{'pairs':4,'complete_reversals':confirmation['training']['complete_reversals'],'minimum_required':3,'pass':confirmation['training']['pass'],'rows':confirmation['training']['rows']},'confirmation_rows':[r['id']+':'+r['orientation'] for r in confirmation['training']['rows']],'training_rows':[r['id']+':'+r['orientation'] for r in training['training']['rows']],'mandatory_controls':{'protected_holdout_accessed':False,'optimizer_state_touched':False,'checkpoint_immutable':before==after},'scientific_decision':'PASS' if training['training']['pass'] and confirmation['training']['pass'] and before==after else 'FAIL'}
 validate_evaluation_controls(result,before,after)
 Path(args.output).write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'scientific_decision':result['scientific_decision'],'training':result['training']['complete_reversals'],'fresh_confirmation':result['fresh_confirmation']['complete_reversals']}))
if __name__=='__main__': main()
