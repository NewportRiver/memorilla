"""Publish measured mission recovery evidence without rerunning experiments."""
import json,hashlib,math,subprocess
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_checkpoint_integrity import verified_bytes
O=Path.home()/'.cache/memorilla-lite/standalone-mission';A=ROOT/'docs/memorilla-lite/audits'
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 ledger=json.loads((O.parent/'LITE-008Z-update-ledger.json').read_text());op=json.loads((O/'optimizer-ledger.json').read_text());learning={}
 for c in ['A','B']:
  d=json.loads((O/f'stage-a-{c}-trajectory.json').read_text());verified_bytes(O/f'stage-a-{c}.pt',d['checkpoint_sha256']);r=d['rows'][-1]
  learning[c]={'completed_updates':len(d['rows']),'charged_attempts':sum(u['attempts'] for u in op['units'] if u['direction']==c),'trajectory':d,'correct_probability':math.exp(r['post_a' if c=='A' else 'post_b']),'correct_margin':r['post_margin'],'restart_objective_exact_matches':[d['rows'][i-1]['post_objective']==d['rows'][i]['pre_objective'] for i in range(1,len(d['rows']))]}
 receipts={};manifest={};peak=0
 for u in ledger['work_units']:
  if 'receipt' not in u:continue
  p=Path(u['receipt'])
  if not p.exists():continue
  r=json.loads(p.read_text());peak=max(peak,(r.get('wait4') or {}).get('maxrss_bytes',0),r.get('peak_vmhwm_bytes') or 0)
  receipts[u['label']]={k:r.get(k) for k in ['state','reason','wall_seconds','cpu_affinity','peak_vmhwm_bytes','minimum_available_bytes','live_group_survivors','returncode','wait4']}
  receipts[u['label']]['observed_max_threads']=max((s.get('threads',0) for s in r.get('samples',[])),default=0)
  receipts[u['label']]['affinity_corrections']=sum(len(s.get('affinity_corrections',[])) for s in r.get('samples',[]))
  manifest[str(p)]={'sha256':digest(p),'bytes':p.stat().st_size}
 for p in list(O.glob('*.pt'))+[O/n for n in ['instruct-parity.json','residual.json','native-b.json','stage-a-integrity.json','stage-a-controls.json','stage-a-gate.json','optimizer-ledger.json','persistence-integrity-verification.json','stage-a-A-trajectory.json','stage-a-B-trajectory.json']]:
  manifest[str(p)]={'sha256':digest(p),'bytes':p.stat().st_size}
 matrix={'G1':'PASS','G2':'PASS','G3':'PARTIAL','G4':'BLOCKED',**{f'G{i}':'NOT RUN' for i in range(5,10)},'G10':'PARTIAL','G11':'NOT RUN','G12':'NOT RUN'}
 summary={'status':'RESOURCE_BLOCKED_NOT_COMPLETE','stop_condition':'D: recurrent single-core-affinity drift despite runtime affinity settings, parent enforcement and bounded retry','completion_matrix':matrix,'learning':learning,'scientific_seconds':ledger['actual_seconds'],'retained_reservation':ledger['reserved_seconds'],'remaining_scientific_seconds':ledger['limit_seconds']-ledger['actual_seconds']-ledger['reserved_seconds'],'charged_optimizer_attempts':sum(u['attempts'] for u in op['units']),'completed_optimizer_updates':sum(v['completed_updates'] for v in learning.values()),'peak_observed_rss_bytes':peak,'receipts':receipts,'artifacts':manifest,'stage_a_numerical_gate':json.loads((O/'stage-a-gate.json').read_text()),'regression_tests':'7 passed; stdlib supervisor/persistence tests, no model loading','production_ready':False}
 atomic_json(A/'MEMORILLA-LITE-STANDALONE-R2-EVIDENCE.json',summary)
 cp=json.loads((O/'mission-checkpoint.json').read_text());cp.update(current_commit_before_publication=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),phase='G3 interrupted by resource blocker',completion_matrix=matrix,active_blockers=['Thread affinity widened outside single-core mask during consecutive B-04 and B-05 units; actor not established. No bypass/elevated privileges authorized.'],last_completed_action='A one update; B three updates; two exact cross-process objective restart matches; seven regression tests pass',next_action='After single-core enforcement is reliable: resume B at token stage-a-B-06 from stage-a-B.pt, one update, LR .005. Never repeat attempts 04/05, completed G2 or thread diagnostics.',optimizer_attempts_consumed=summary['charged_optimizer_attempts'],completed_optimizer_updates=summary['completed_optimizer_updates'],optimizer_remaining={'stage_a':32-summary['charged_optimizer_attempts'],'direction_A':15,'direction_B':11,'stage_b_conditional':64,'incremental_conditional':32},scientific_seconds=ledger['actual_seconds'],remaining_scientific_seconds=summary['remaining_scientific_seconds'],artifact_manifest='MEMORILLA-LITE-STANDALONE-R2-EVIDENCE.json',outstanding=['Resolve resource enforcement blocker','Complete Stage A B learning within 11 remaining attempts','G4-G12 conditional upon preceding acceptance'])
 atomic_json(O/'mission-checkpoint.json',cp);atomic_json(A/'MEMORILLA-LITE-MISSION-CHECKPOINT.json',cp)
 print(json.dumps({k:summary[k] for k in ['scientific_seconds','retained_reservation','remaining_scientific_seconds','charged_optimizer_attempts','completed_optimizer_updates','peak_observed_rss_bytes']}))
if __name__=='__main__':main()
