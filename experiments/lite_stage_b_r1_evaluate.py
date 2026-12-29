"""R1 frozen evaluation entry point; delegates to the established read-only evaluator."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from experiments.lite_stage_b_evaluate import evaluate as evaluate_frozen

ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',required=True); ap.add_argument('--confirmation-manifest',default='docs/memorilla-lite/audits/LITE-008-STAGE-B-R1-FRESH-CONFIRMATION-MANIFEST-v2.json'); args=ap.parse_args()
 manifest=ROOT/args.confirmation_manifest
 if not manifest.exists(): raise FileNotFoundError(manifest)
 result=evaluate_frozen(args.checkpoint,args.output)
 result['confirmation_manifest_v2']={'path':str(manifest),'sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'protected_holdout_accessed':False}
 result['scientific_decision']='PASS' if result['training']['pass'] and result['independent_development']['pass'] else 'FAIL'
 Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'scientific_decision':result['scientific_decision'],'training':result['training']['complete_reversals'],'confirmation':result['independent_development']['complete_reversals']}))

if __name__=='__main__': main()
