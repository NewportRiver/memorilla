"""Read-only current model content inventory, no numerical imports."""
import json
from pathlib import Path
from experiments.lite008x_r2_artifacts import sha, canonical
import hashlib
ROOT=Path(__file__).resolve().parents[1]
HOME=Path.home()

def inventory():
    roots={'decoder':HOME/'.cache/memorilla-lite/LITE-008D-R3/model','encoder':HOME/'.cache/memorilla-lite/minilm-1110a243'}
    out={'schema':'LITE-008X-R2-current-model-inventory-v1','status':'CURRENT_CONTENT_VERIFIED','historical_custody':'Current hashes alone do not establish historical bytes. Encoder weight pin is historical source; decoder historical config/tokenizer identity is narrower than this inventory.','models':{},'runtime_sources':[],'native_dependencies':[],'precision':'BF16-stored decoder, existing layerwise FP32 reference; MiniLM ARM64 qint8 ONNX -> FP32 normalized feature','injection':'one slot prepended at position zero; EOS residual z=eos+W@x','optimizer_updates':0}
    for name,root in roots.items():
        rows=[]
        for p in sorted(root.rglob('*')):
            if p.is_file():rows.append({'path':str(p),'relative_path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p),'symlink':p.is_symlink()})
        if not rows: raise RuntimeError('missing model '+name)
        out['models'][name]={'root':str(root),'files':rows,'inventory_payload_sha256':hashlib.sha256(canonical(rows)).hexdigest()}
    for rel in ['lite/encoder/manifest.py','lite/encoder/tokenizer.py','lite/encoder/onnx_encoder.py','experiments/lite008p/p_experiment.py','experiments/lite008n/layerwise_reference.py','experiments/lite008w/preflight.py']:
        p=ROOT/rel;out['runtime_sources'].append({'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
    sites=[HOME/'.cache/memorilla-lite/LITE-008D-R4/venv/lib/python3.13/site-packages',Path('/data/data/com.termux/files/usr/lib/python3.13/site-packages')]
    for site in sites:
        for package in ['torch','onnxruntime','numpy','tokenizers','safetensors']:
            for p in sorted((site/package).rglob('*.so*')):
                if p.is_file():out['native_dependencies'].append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
    out['encoder_weight_pin_matches']=any(x['sha256']=='4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474' for x in out['models']['encoder']['files'])
    return out

if __name__=='__main__':
    out=inventory();p=ROOT/'docs/memorilla-lite/audits/LITE-008X-R2-MODEL-IDENTITY-INVENTORY.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'models':{k:len(v['files']) for k,v in out['models'].items()},'native_files':len(out['native_dependencies']),'encoder_pin':out['encoder_weight_pin_matches']}))
