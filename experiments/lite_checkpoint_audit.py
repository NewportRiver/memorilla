"""Zero-update final Adam/checkpoint audit; no decoder or encoder loaded."""
import sys,json,io,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from experiments.lite_checkpoint_integrity import verified_bytes
from experiments.lite008x_r2_supervisor import atomic_json
O=Path.home()/'.cache/memorilla-lite/standalone-mission'
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);results={}
 for d in ['A','B']:
  meta=json.loads((O/('stage-a-'+d+'-trajectory.json')).read_text());p=Path(meta.get('checkpoint_path',str(O/('stage-a-'+d+'.pt'))))
  data=verified_bytes(p,meta['checkpoint_sha256']);state=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
  assert state['direction']==d and state['lr']==.005 and state['trajectory']==meta['rows']
  assert state['memory'].shape==(576,) and torch.isfinite(state['memory']).all()
  opt=state['optimizer'];assert len(opt['state'])==1 and len(opt['param_groups'])==1
  assert opt['param_groups'][0]['lr']==.005
  adam=next(iter(opt['state'].values()));assert int(adam['step'])==len(meta['rows'])
  for key in ['exp_avg','exp_avg_sq']:
   assert adam[key].shape==(576,) and torch.isfinite(adam[key]).all()
  results[d]={'checkpoint_sha256':hashlib.sha256(data).hexdigest(),'adam_step':int(adam['step']),'lr':opt['param_groups'][0]['lr'],'memory_and_moments_finite':True,'trajectory_identical':True}
 out={'optimizer_updates':0,'decoder_loaded':False,'directions':results};atomic_json(O/'r3-final-checkpoint-audit.json',out);print(json.dumps(out))
if __name__=='__main__':main()
