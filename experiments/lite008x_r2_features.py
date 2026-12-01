"""New R2 verification only; does not replace retained features or fit weights."""
import json
import hashlib
from pathlib import Path
import numpy as np
from lite.encoder.onnx_encoder import MiniLMEncoder
from experiments.lite008x_r2_artifacts import sha, publish
ROOT=Path(__file__).resolve().parents[1];HOME=Path.home();CACHE=HOME/'.cache/memorilla-lite/LITE-008X-R2'

def main():
    gate=json.loads((ROOT/'docs/memorilla-lite/audits/LITE-008X-R2-SUPERVISOR-QUALIFICATION.json').read_text())
    # Parent supplies an additional explicit gate receipt after inspecting supervisor evidence.
    receipt=json.loads((CACHE/'gate1-approved.json').read_text())
    if receipt['status']!='PASS' or receipt['report_sha256']!=sha(ROOT/'docs/memorilla-lite/audits/LITE-008X-R2-SUPERVISOR-QUALIFICATION.json'):raise RuntimeError('Gate1 receipt mismatch')
    fp=HOME/'.cache/memorilla-lite/LITE-008W-R2/features.json';before=sha(fp);fd=json.loads(fp.read_text());rows=[]
    enc=MiniLMEncoder(threads=1)
    for meta in sorted((HOME/'.cache/memorilla-lite/LITE-008W-R3/teachers').glob('*.json')):
        t=json.loads(meta.read_text());p=t.get('payload',{})
        if not meta.with_suffix('.teacher.pt').exists():continue
        matches=[x for x in fd['features'] if x['id']==p['case_id'] and x['target']==p['target']]
        if len(matches)!=1:raise RuntimeError('ambiguous source feature')
        f=matches[0]
        # This lookup is candidate discovery, not lineage certification.
        for a,b in [('evidence','evidence'),('query','query'),('partition','partition'),('entity','entity')]:
            if f[a]!=p[b]:raise RuntimeError('content mismatch')
        if enc.identity()!=f['encoder_identity'] or enc.identity()!=p['encoder_identity']:raise RuntimeError('encoder identity mismatch')
        old=np.asarray(f['feature'],dtype='<f4');a=enc.encode(p['evidence']);b=enc.encode(p['evidence']);diff=a.astype('float64')-old.astype('float64')
        hs=lambda x:hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
        if hs(old)!=f['feature_sha256']:raise RuntimeError('retained feature hash mismatch')
        tokens=enc.tokenizer.batch([p['evidence']])
        rows.append({'teacher_metadata':str(meta),'teacher_metadata_sha256':sha(meta),'evidence_sha256':hashlib.sha256(p['evidence'].encode()).hexdigest(),'original_feature_sha256':hs(old),'regenerated_feature_sha256':hs(a),'repeat_sha256':hs(b),'bitwise_equal':hs(a)==hs(old),'repeat_equal':hs(a)==hs(b),'shape':list(a.shape),'dtype':str(a.dtype),'max_abs_difference':float(np.max(np.abs(diff))),'l2_difference':float(np.linalg.norm(diff)),'cosine_similarity':float(np.dot(a.astype('float64'),old.astype('float64'))/(np.linalg.norm(a.astype('float64'))*np.linalg.norm(old.astype('float64')))),'tokens':tokens,'regenerated_feature':a.tolist(),'encoder_identity':enc.identity(),'feature_manifest_sha256':f['manifest_sha256'],'teacher_manifest_sha256':p['manifest_sha256']})
    enc.close()
    if len(rows)!=10 or sha(fp)!=before:raise RuntimeError('count/integrity mismatch')
    passed=all(r['max_abs_difference']<=1e-6 and r['l2_difference']<=1e-5 and r['cosine_similarity']>=.999999 and r['repeat_equal'] for r in rows)
    out={'experiment_identity':'LITE-008X-R2-feature-verification-v1','status':'PASS' if passed else 'FAILED','rows':rows,'source_feature_file_sha256':before,'historical_lineage_claim':False,'optimizer_updates':0,'projection_fits':0}
    rec=publish(CACHE/'feature-verification-raw.json',out)
    print(json.dumps({'status':out['status'],'raw':rec,'records':len(rows),'all_bitwise':all(r['bitwise_equal'] for r in rows)}))
if __name__=='__main__':main()
