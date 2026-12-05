"""Parent-only acceptance: immutable candidate checkpoint plus atomic metadata pointer."""
import json
from pathlib import Path
from experiments.lite_checkpoint_integrity import verified_bytes
from experiments.lite008x_r2_supervisor import atomic_json

def promote(receipt,pending,out,direction,expected,token):
    if receipt['state']!='COMPLETED' or receipt['returncode']!=0 or not receipt.get('child_reaped') or receipt.get('live_group_survivors'):
        raise RuntimeError('unqualified work cannot publish')
    name='stage-a-'+direction
    meta=json.loads((Path(pending)/(name+'-trajectory.json')).read_text())
    ck=Path(pending)/(name+'.pt')
    verified_bytes(ck,meta['checkpoint_sha256'])
    assert len(meta['rows'])==expected+1 and meta['rows'][-1]['token']==token
    meta.update(checkpoint_path=str(ck.resolve()),resource_qualified=True)
    atomic_json(Path(out)/(name+'-trajectory.json'),meta)
    return meta
