"""Read-only Android mission status and checkpoint integrity CLI (no inference)."""
import argparse,hashlib,json
from pathlib import Path

def inspect(mission,verify=False):
    mission=Path(mission)
    ledger=json.loads((mission.parent/'LITE-008Z-update-ledger.json').read_text())
    optimizer=json.loads((mission/'optimizer-ledger.json').read_text())
    directions={}
    for direction in ['A','B']:
        meta=json.loads((mission/('stage-a-'+direction+'-trajectory.json')).read_text())
        ck=Path(meta.get('checkpoint_path',str(mission/('stage-a-'+direction+'.pt'))))
        if verify and hashlib.sha256(ck.read_bytes()).hexdigest()!=meta['checkpoint_sha256']:
            raise ValueError('checkpoint integrity mismatch: '+direction)
        used=sum(u['attempts'] for u in optimizer['units'] if u['direction']==direction)
        directions[direction]={'updates':len(meta['rows']),'attempts':used,'remaining_attempts':16-used,'reached_stop':meta['reached_stop'],'last_margin':meta['rows'][-1]['post_margin'],'checkpoint':str(ck),'sha256':meta['checkpoint_sha256'],'integrity_verified':verify}
    passed=all(d['reached_stop'] for d in directions.values())
    exhausted=directions['B']['remaining_attempts']==0
    return {'interface':'read-only operator status; no inference or shared-memory capability','stage_a':'PASS' if passed else 'FAIL_AUTHORIZED_SCHEDULE' if exhausted else 'PARTIAL','stage_b_eligible':passed,'scientific_seconds':ledger['actual_seconds'],'reserved_seconds':ledger['reserved_seconds'],'remaining_seconds':ledger['limit_seconds']-ledger['actual_seconds']-ledger['reserved_seconds'],'optimizer_attempts':sum(u['attempts'] for u in optimizer['units']),'directions':directions}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mission-dir',type=Path,default=Path.home()/'.cache/memorilla-lite/standalone-mission');p.add_argument('--verify',action='store_true');a=p.parse_args();print(json.dumps(inspect(a.mission_dir,a.verify),indent=2))
if __name__=='__main__':main()
