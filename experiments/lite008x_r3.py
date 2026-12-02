"""Prospective R3 inspection and read-only diagnostics; no fitting or mutation."""
from pathlib import Path
import hashlib, json, math
import numpy as np
import torch
from experiments.lite008x_r2_pt import tensor_hash

ROOT=Path(__file__).resolve().parents[1]
AUD=ROOT/'docs/memorilla-lite/audits'
HOME=Path.home(); CACHE=HOME/'.cache/memorilla-lite'
PROJ=CACHE/'LITE-008W-R3/projection_selected.pt'
FEATURES=CACHE/'LITE-008W-R2/features.json'
TEACHERS=CACHE/'LITE-008W-R3/teachers'
EXPECTED='1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85'

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def finite(t): return bool(torch.isfinite(t).all())
def main():
 raw=PROJ.read_bytes(); artifact_sha=hashlib.sha256(raw).hexdigest()
 if artifact_sha != EXPECTED: raise RuntimeError(f'projection identity mismatch: {artifact_sha} != {EXPECTED}')
 obj=torch.load(__import__('io').BytesIO(raw),weights_only=True,map_location='cpu')
 keys=sorted(obj); W,eos=obj['W'],obj['eos']
 feature_doc=json.loads(FEATURES.read_text())
 if sha(FEATURES) != obj['feature_sha256']: raise RuntimeError('retained feature identity mismatch')
 rows=feature_doc['features']; by={(r['id'],r['target']):r for r in rows}
 teachers=[]; X=[]; Y=[]; matvec=[]
 for key in obj['teacher_keys']:
  case,target=key; matches=[]
  for q in TEACHERS.glob('*.json'):
   d=json.loads(q.read_text())
   if d['payload'].get('case_id')==case and d['payload'].get('target')==target: matches.append(q)
  if len(matches) != 1: raise RuntimeError(f'teacher association {key!r} matched {len(matches)} artifacts')
  meta=matches[0]
  d=json.loads(meta.read_text()); pt=meta.with_suffix('.teacher.pt'); t=torch.load(pt,weights_only=True,map_location='cpu')
  row=by[(case,target)]; emb=t['embedding']; feature=torch.tensor(row['feature'],dtype=torch.float32)
  teachers.append({'case_id':case,'target':target,'metadata_sha256':sha(meta),'checkpoint_sha256':sha(pt),'internal_identity_equal':t.get('identity')==d.get('identity'),'embedding_shape':list(emb.shape),'embedding_dtype':str(emb.dtype),'embedding_finite':finite(emb),'payload_equal':t.get('payload')==d.get('payload'),'config_equal':t.get('config')==d.get('config'),'decoder_equal':t.get('decoder')==d.get('decoder'),'completed_updates':t.get('completed_updates'),'candidate_answers':d['payload'].get('candidate_answers'),'factual_direction':d['payload'].get('factual_direction'),'optimizer_updates':d.get('optimizer_updates',0)})
  X.append(feature.numpy()); Y.append((emb.reshape(-1)-eos).numpy())
  with torch.no_grad(): z=eos+W@feature; z2=eos+W@feature
  matvec.append({'case_id':case,'target':target,'input_tensor_sha256':tensor_hash(feature),'output_tensor_sha256':tensor_hash(z),'repeat_output_tensor_sha256':tensor_hash(z2),'repeat_equal':torch.equal(z,z2),'output_norm':float(torch.linalg.vector_norm(z))})
 X=np.asarray(X,dtype=np.float64); Y=np.asarray(Y,dtype=np.float64); A=W.detach().numpy().astype(np.float64).T
 R=X.T@(X@A-Y)+0.001*A
 pred=X@A-Y
 out={
  'schema':'LITE-008X-R3-readonly-diagnostics-v1','artifact_sha256':artifact_sha,'artifact_bytes':len(raw),'artifact_matches_expected':artifact_sha==EXPECTED,
  'checkpoint_schema':keys,'W_shape':list(W.shape),'W_dtype':str(W.dtype),'W_finite':finite(W),'W_tensor_sha256':tensor_hash(W),'eos_shape':list(eos.shape),'eos_dtype':str(eos.dtype),'eos_finite':finite(eos),'eos_tensor_sha256':tensor_hash(eos),'lambda':obj['lambda'],'embedded_manifest_sha256':obj['manifest_sha256'],'embedded_feature_sha256':obj['feature_sha256'],'retained_feature_file_sha256':sha(FEATURES),'teacher_keys':obj['teacher_keys'],'teacher_verification':teachers,
  'mathematical_consistency':{'lambda':0.001,'absolute_residual_norm':float(np.linalg.norm(R)),'relative_residual_norm':float(np.linalg.norm(R)/max(np.linalg.norm(0.001*A),np.finfo(float).tiny)),'max_absolute_residual':float(np.max(np.abs(R))),'prediction_residual_mse':float(np.mean(pred*pred)),'projection_norm':float(np.linalg.norm(A)),'feature_rank':int(np.linalg.matrix_rank(X)),'singular_values':np.linalg.svd(X,compute_uv=False).tolist(),'training_subspace_support':float(np.linalg.norm((lambda Q: Q@Q.T@A)(np.linalg.qr(X.T,mode='reduced')[0]))/max(np.linalg.norm(A),np.finfo(float).tiny))},
  'immutable_matvec':matvec,'optimizer_updates':0,'fit_operations':0,'parameter_mutation':False,'historical_chronology_claim':False
 }
 outdir=CACHE/'LITE-008X-R3'; outdir.mkdir(parents=True,exist_ok=True); (outdir/'readonly-diagnostics.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'artifact':out['artifact_matches_expected'],'teachers':len(teachers),'teacher_payloads_equal':sum(x['payload_equal'] for x in teachers),'matvecs':len(matvec),'residual':out['mathematical_consistency']['absolute_residual_norm'],'raw':str(outdir/'readonly-diagnostics.json')}))
if __name__=='__main__': main()
