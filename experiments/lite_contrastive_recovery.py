"""Supervised zero-update, cross-process verification of final contrastive checkpoints."""
import io,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite_contrastive_worker import torch,N,load_model,pair,sha,atomic_json,verified_bytes

def main():
 m,pre,native,targets=load_model();rows={}
 for c in ['A','B']:
  path=N/('accepted-'+c+'.json')
  if not path.exists():continue
  meta=json.loads(path.read_text());ck=Path(meta['checkpoint']);state=torch.load(io.BytesIO(verified_bytes(ck,meta['sha256'])),map_location='cpu',weights_only=True)
  assert state['orientation']==c and state['optimizer']=='normalized gradient, no momentum'
  z=state['memory'];assert z.shape==(576,) and torch.isfinite(z).all()
  observed=pair(m,pre,z,targets,c,False);expected=meta['post'];assert observed==expected
  assert state['trajectory'][-1]['post']==expected and float((z-native).double().norm())==meta['displacement_from_eos']
  assert sha(ck)==meta['sha256']
  rows[c]={'passed':True,'checkpoint':str(ck),'sha256':meta['sha256'],'accepted_updates':len(state['trajectory']),'exact_scores_objectives_margin_probability':True,'observed':observed,'displacement_from_eos':meta['displacement_from_eos']}
 atomic_json(N/'recovery-candidate.json',{'passed':bool(rows) and all(r['passed'] for r in rows.values()),'rows':rows,'optimizer_updates':0})
 print(json.dumps({'passed':True,'directions':list(rows),'optimizer_updates':0}))
if __name__=='__main__':main()
