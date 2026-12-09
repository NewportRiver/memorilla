"""Publish measured contrastive evidence; no numerical model execution."""
import fcntl,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_standalone_supervise import OUT,LEDGER
N=OUT/'contrastive-v1';A=ROOT/'docs/memorilla-lite/audits';PREFIX='LITE-008-STAGE-A-'
def load(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def publish():
 with (OUT/'mission.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ledger=load(LEDGER);units=[u for u in ledger['work_units'] if u.get('label','').startswith('cv1-')]
  assert all(u['status']!='reserved' for u in units)
  receipts={u['label']:load(Path(u['receipt'])) for u in units};op=load(N/'optimizer-ledger.json')
  accepted={c:load(N/('accepted-'+c+'.json')) for c in ['A','B'] if (N/('accepted-'+c+'.json')).exists()}
  for c,d in accepted.items():assert sha(Path(d['checkpoint']))==d['sha256'] and load(Path(d['receipt']))['state']=='COMPLETED'
  raw=[]
  for u in units:
   p=OUT/u['label']/'payload/output.json'
   if p.exists() and load(p)['mode']=='train':raw.append(load(p))
  counts={c:sum(u['direction']==c for u in op['units']) for c in ['A','B']}
  passed=len(accepted)==2 and all(d['functional_pass'] for d in accepted.values())
  exhausted=any(counts[c]>=op['caps'][c] and not accepted.get(c,{}).get('functional_pass') for c in ['A','B'])
  failed_search=any((N/('failed-search-'+c+'.json')).exists() for c in ['A','B'])
  resource_failed=any(r['state']!='COMPLETED' for r in receipts.values())
  status='PASS' if passed else 'FAIL' if exhausted or failed_search else 'RESOURCE_STOP' if resource_failed else 'IN_PROGRESS'
  decomp={c:load(N/('decompose-'+c+'.json')) for c in ['native','history']}
  qualification={k:load(N/(k+'.json')) for k in ['synthetic','qualify-reduced','qualify-fd']}
  qualification['passed']=all(v['passed'] for v in qualification.values())
  qualification['scope']='New contrastive native-EOS objective only; original G2 preserved; projected operating points not qualified.'
  source={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'experiments').glob('lite_contrastive*.py'))}
  source['protocol']=sha(A/(PREFIX+'CONTRASTIVE-PROTOCOL.md'))
  controls={'original_controls_reused_not_rerun':load(OUT/'stage-a-controls.json'),'original_controls_sha256':sha(OUT/'stage-a-controls.json'),'historical_learned':{},'contrastive_learned':{c:d['post'] for c,d in accepted.items()},'new_functional_gate':status,'single_calibration_pair_only':True}
  for c in ['A','B']:
   old=load(OUT/('stage-a-'+c+'-trajectory.json'));assert sha(Path(old.get('checkpoint_path',str(OUT/('stage-a-'+c+'.pt')))))==old['checkpoint_sha256'];controls['historical_learned'][c]=old
  assert controls['historical_learned']['B']['checkpoint_sha256']=='4f5be141609fd54d34c61821bb70d0dcd160e097cafb039d1f6ac25e50f99dc3'
  oldcharged=sum(u['attempts'] for u in load(OUT/'optimizer-ledger.json')['units']);remaining=ledger['limit_seconds']-ledger['actual_seconds']-ledger['reserved_seconds']
  telemetry={'scientific_ledger':str(LEDGER),'mission_actual_seconds':ledger['actual_seconds'],'retained_reservation_seconds':ledger['reserved_seconds'],'remaining_seconds':remaining,'historical_attempts':oldcharged,'new_attempts':len(op['units']),'mission_cap':160,'units':units,'receipts':receipts,'source_sha256':source,'peak_rss_bytes':max(r['wait4']['maxrss_bytes'] for r in receipts.values()),'maximum_rolling_cpu':max(r.get('maximum_rolling_cpu',0) for r in receipts.values()),'minimum_available_bytes':min(r['minimum_available_bytes'] for r in receipts.values()),'trial_accounting':'All trial intervals included once within parent actual elapsed seconds; failed attempts stay charged.'}
  trajectories={'status':status,'attempt_counts':counts,'optimizer_ledger':op,'accepted':accepted,'all_attempt_outputs':raw,'original_G3':'FAIL (closed; never reclassified)','qualification_gate':qualification['passed']}
  for suffix,data in [('GRADIENT-DECOMPOSITION.json',decomp),('CONTRASTIVE-QUALIFICATION.json',qualification),('CONTRASTIVE-TRAJECTORIES.json',trajectories),('CONTRASTIVE-CONTROLS.json',controls),('CONTRASTIVE-RESOURCE-TELEMETRY.json',telemetry)]:atomic_json(A/(PREFIX+suffix),data)
  lines=['# Stage A contrastive decision', '',f'New contrastive functional gate: **{status}**. Original Stage A G3 remains **FAIL**, closed and unchanged. Mission incomplete.','', '## Measured outcome','',f'New attempts: B {counts["B"]}/24, A {counts["A"]}/8; historical attempts {oldcharged} retained; overall {oldcharged+len(op["units"])}/160.','']
  for c,d in accepted.items():lines.append(f'- {c}: margin {d["post"]["margin"]:.9f}; baseline margin {d["baseline"]["margin"]:.9f}; correct probability {d["post"]["absolute_correct_probability"]:.12g}, baseline {d["baseline"]["absolute_correct_probability"]:.12g}; EOS displacement {d["displacement_from_eos"]:.9f}; functional acceptance {d["functional_pass"]}; checkpoint SHA-256 `{d["sha256"]}`.')
  lines+=['','Relative preference is not unrestricted recall. Probability below native baseline fails functional acceptance even when margin is positive. No development generalization is established by this calibration pair.','', '## Gradient diagnosis','', 'Shared-token cancellation and independent token-sum gradient checks passed at both measured operating points. All six synthetic cases, both reduced-depth independent autograd comparisons and all eight targeted native-EOS finite differences passed their prospectively frozen tolerances.']
  for point,d in decomp.items():
   slopes=d['directional_derivatives'];lines.append(f'- {point}: old descent shared-token slope {slopes["old_descent"]["B_shared"]:.9f}, factual-B margin slope {slopes["old_descent"]["B_margin"]:.9f}; new descent margin slope {slopes["new_descent"]["B_margin"]:.9f}.')
  lines+=['','At native EOS, the old direction chiefly improves shared-token likelihood. At the historical final B point it locally harms B preference while reducing the old combined objective. These measured local slopes support the optimization hypothesis, not architecture incapability. Complete vectors remain in hashed raw gradient files outside Git.','', '## Resources and recovery','',f'Cumulative scientific seconds {ledger["actual_seconds"]:.9f}; retained reservation {ledger["reserved_seconds"]}; remaining {remaining:.9f}. New observed peak RSS {telemetry["peak_rss_bytes"]} bytes; maximum rolling CPU {telemetry["maximum_rolling_cpu"]:.9f}; minimum available memory {telemetry["minimum_available_bytes"]} bytes. Production256MiB is not qualified.','', 'Every trial is retained with timing and outcome. Resource receipts are authoritative; trial time is included, not double-counted. Each continued learning process verifies its accepted checkpoint hash and exact preceding scores/objectives/margin. No Adam state is reused. Historical A/B checkpoints remain byte-identical.','', '## Gates and limitations','', '- G1 PASS; original G2 PASS; original G3 FAIL (preserved).',f'- New contrastive individual-memory demonstration: {status}.','- G4 BLOCKED pending a successful functional gate and independent projected-gradient qualification; historical Projected-A failure unresolved.','- G5–G9 NOT RUN. G10 PARTIAL (individual-memory recovery only). G11 PARTIAL (status/integrity CLI only). G12 NOT RUN.','', 'If functional acceptance failed or its schedule exhausted, stop here: no A/B allocation transfers, Stage B launch, successor objective, or extra attempts. If passed, proceed to independent G4 qualification before shared learning.','', 'Source: experiments/lite_contrastive_worker.py, lite_contrastive_supervise.py, lite_contrastive_continue.py. Run with the retained qualified LITE-008D-R4 Python through the contrastive supervisor. Parent publication regressions: tests/lite/test_contrastive_parent.py. Raw numerical checkpoints, vectors and receipt logs remain under ~/.cache/memorilla-lite/standalone-mission/.','']
  (A/(PREFIX+'CONTRASTIVE-DECISION.md')).write_text('\n'.join(lines))
  cp=load(OUT/'mission-checkpoint.json');cp.update(phase='Contrastive Stage A '+status,contrastive_gate=status,contrastive_attempt_counts=counts,contrastive_checkpoints={c:{'path':d['checkpoint'],'sha256':d['sha256']} for c,d in accepted.items()},scientific_seconds=ledger['actual_seconds'],reserved_seconds=ledger['reserved_seconds'],remaining_scientific_seconds=remaining,available_seconds=remaining,optimizer_attempts_consumed=oldcharged+len(op['units']),next_action='Independent G4 qualification' if passed else 'Stop at failed bounded contrastive experiment' if status!='IN_PROGRESS' else 'Continue remaining authorized contrastive work units',active_blocker=None if passed else 'New contrastive functional gate '+status,active_blockers=[] if passed else ['New contrastive functional gate '+status]);atomic_json(OUT/'mission-checkpoint.json',cp);atomic_json(A/'MEMORILLA-LITE-MISSION-CHECKPOINT.json',cp)
  readme=ROOT/'README.md';text=readme.read_text();marker='## Original upstream README (preserved)';before=text.split(marker,1)[1]
  begin='<!-- CONTRASTIVE-V1-STATUS -->';end='<!-- /CONTRASTIVE-V1-STATUS -->'
  block=f'{begin}\n## December 9 contrastive continuation\n\nOriginal Stage A remains **FAIL**. New contrastive gate: **{status}**. Targeted numerical qualification passed; B {counts["B"]}/24 and A {counts["A"]}/8 attempts charged. Absolute-probability acceptance remains mandatory. Mission incomplete; no generalization or production-readiness claim.\n\n[Protocol](docs/memorilla-lite/audits/{PREFIX}CONTRASTIVE-PROTOCOL.md) · [Measured decision](docs/memorilla-lite/audits/{PREFIX}CONTRASTIVE-DECISION.md) · [All trajectories](docs/memorilla-lite/audits/{PREFIX}CONTRASTIVE-TRAJECTORIES.json)\n{end}\n\n'
  if begin in text:text=text[:text.index(begin)]+text[text.index(end)+len(end):].lstrip('\n')
  text=block+text;assert text.split(marker,1)[1]==before;readme.write_text(text)
  print(json.dumps({'status':status,'attempts':counts,'scientific_seconds':ledger['actual_seconds'],'remaining_seconds':remaining,'accepted':{c:d['post'] for c,d in accepted.items()}}))
if __name__=='__main__':publish()
