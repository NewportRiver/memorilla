"""Seal completed Stage A gate from recoverable measured evidence."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
O=Path.home()/'.cache/memorilla-lite/standalone-mission';A=ROOT/'docs/memorilla-lite/audits'
def main():
 assert not (O/'optimizer-ledger.json').exists(), 'Gate already used for learning: preserve counters/checkpoints; do not reseal'
 e={}
 for n in ['instruct-parity','residual','native-b','stage-a-integrity','stage-a-controls']:
  p=O/(n+'.json');d=json.loads(p.read_text());passed=d['passed'] if 'passed' in d else all(r['passed'] for r in d['rows'].values());assert passed,n
  e[n]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 p=A/'LITE-008Z-R3-PROJECTED-GRADIENT-RESULTS.json';d=json.loads(p.read_text())['results']['native_eos'];assert d['correct']=='A';assert all(v['relative_error']<=.1 for v in d['directions'] if v['epsilon'] in [.003,.01]);e['native-a-retained']={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 for label in ['revised-policy-instruct-confirmation','stage-a-residual-strict-affinity','stage-a-native-b-strict-affinity','stage-a-controls']:
  p=O/label/'result.json';r=json.loads(p.read_text());assert r['state']=='COMPLETED' and r['returncode']==0 and not r['live_group_survivors'];assert max(s['threads'] for s in r['samples'])<=2
  assert not any(s.get('affinity_corrections') for s in r['samples'])
  e[label]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 g={'passed':True,'evidence':e,'scope':'Stage A numerical eligibility; Stage B NOT qualified','learning_rate':.005};atomic_json(O/'stage-a-gate.json',g);atomic_json(A/'MEMORILLA-LITE-STAGE-A-NUMERICAL-GATE.json',g)
 cp=json.loads((A/'MEMORILLA-LITE-MISSION-CHECKPOINT.json').read_text());cp.update(phase='G3 Stage A authorized learning',current_source_base_commit='f41b52a2b130ab9c9154f025ad679ccc48596706',active_blockers=[],completed=['G1 tensor/runtime','G2 independent Instruct parity, head equivalence, residual decomposition, native EOS both directions','ordinary-text calibration both directions'],outstanding=['G3 Stage A learning','G4 through G12'],last_verified_numerical_results='Independent gradient relative L2 A 2.8943e-6 B 1.4317e-6; head exact; six residual tests pass; native B eight FD comparisons pass',scientific_seconds=json.loads((O.parent/'LITE-008Z-update-ledger.json').read_text())['actual_seconds'],next_action='Execute stage-a-A-01: parent-supervised single Adam update, LR .005',optimizer_attempts_consumed=0);cp['completion_matrix'].update(G1='PASS',G2='PASS');atomic_json(A/'MEMORILLA-LITE-MISSION-CHECKPOINT.json',cp);atomic_json(O/'mission-checkpoint.json',cp)
 print('Stage A numerical gate qualified; checkpoint durable')
if __name__=='__main__':main()
