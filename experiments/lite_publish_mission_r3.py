"""Publish measured December 5 continuation without rerunning scientific units."""
import sys,json,hashlib,math,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.lite008x_r2_supervisor import atomic_json
from experiments.lite_mission_status import inspect
O=Path.home()/'.cache/memorilla-lite/standalone-mission';A=ROOT/'docs/memorilla-lite/audits'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 status=inspect(O,True);assert status['stage_a']=='FAIL_AUTHORIZED_SCHEDULE', 'This publisher is specific to an exhausted failed schedule'
 trajectories={d:load(O/('stage-a-'+d+'-trajectory.json')) for d in ['A','B']}
 ledger=load(O.parent/'LITE-008Z-update-ledger.json');opt=load(O/'optimizer-ledger.json')
 receipts={}
 for label in ['cpu-policy-r3-frozen-confirmation','cpu-policy-r3-frozen-confirmation-retry','r3-final-checkpoint-audit']+[u['token'] for u in opt['units']]:
  p=O/label/'result.json';r=load(p);samples=r['samples']
  receipts[label]={k:r.get(k) for k in ['state','reason','returncode','wall_seconds','execution_wall_seconds','final_cpu_seconds','final_cpu_core_equivalents','peak_sampled_rss_bytes','peak_vmhwm_bytes','minimum_available_bytes','wait4','live_group_survivors','affinity_changes']}
  receipts[label].update(raw_receipt=str(p),raw_sha256=sha(p),max_threads=max((s['threads'] for s in samples),default=0),maximum_rolling_cpu=max((s.get('rolling_cpu_core_equivalents') or 0 for s in samples),default=0))
 new_runs=[r for label,r in receipts.items() if label.startswith('stage-a-B-') and int(label[-2:])>=6]
 resource_summary={'new_B_units':len(new_runs),'new_B_peak_rss_bytes':max(r['wait4']['maxrss_bytes'] for r in new_runs),'new_B_max_rolling_cpu':max(r['maximum_rolling_cpu'] for r in new_runs),'new_B_max_final_cpu':max(r['final_cpu_core_equivalents'] for r in new_runs),'new_B_min_available_bytes':min(r['minimum_available_bytes'] for r in new_runs),'mission_peak_observed_rss_bytes':max(load(A/'MEMORILLA-LITE-STANDALONE-R2-EVIDENCE.json')['peak_observed_rss_bytes'],max(r['wait4']['maxrss_bytes'] for r in receipts.values()))}
 rows=trajectories['B']['rows'];initial=rows[0];last=rows[-1]
 assert all(a['post_objective']==b['pre_objective'] and a['post_a']==b['pre_a'] and a['post_b']==b['pre_b'] and a['post_margin']==b['pre_margin'] for a,b in zip(rows,rows[1:]))
 for direction,t in trajectories.items():
  for row in t['rows']:
   score=row['post_a' if direction=='A' else 'post_b'];margin=row['post_margin']
   row.update(absolute_correct_probability=math.exp(score),correct_candidate_log_probability=score,incorrect_candidate_log_probability=row['post_b' if direction=='A' else 'post_a'],answer_nll=-score,contrastive_penalty=.5*math.log1p(math.exp(-margin)),resource_receipt=receipts[row['token']])
 components={'initial_nll':-initial['pre_b'],'final_nll':-last['post_b'],'initial_contrastive_penalty':.5*math.log1p(math.exp(-initial['pre_margin'])),'final_contrastive_penalty':.5*math.log1p(math.exp(-last['post_margin'])),'objective_reduction':initial['pre_objective']-last['post_objective'],'margin_improvement':last['post_margin']-initial['pre_margin'],'final_displacement_from_eos':last['displacement_from_eos'],'final_memory_norm':last['memory_norm'],'clipped_updates':sum(r['clipped'] for r in rows),'exact_cross_process_reproductions':len(rows)-1}
 baseline=subprocess.check_output(['git','show','7c0359b:README.md'],cwd=ROOT,text=True);readme=(ROOT/'README.md').read_text();marker='## Original upstream README (preserved)';assert readme.split(marker,1)[1]==baseline.split(marker,1)[1]
 gates={'G1':'PASS','G2':'PASS','G3':'FAIL — authorized B attempts exhausted without reversal','G4':'BLOCKED — unmet Stage A prerequisite; historical Projected-A unresolved',**{f'G{i}':'NOT RUN' for i in range(5,10)},'G10':'PARTIAL — individual memory only','G11':'PARTIAL — read-only status/integrity CLI, no inference interface','G12':'NOT RUN — production ceiling unchanged'}
 source={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'experiments'/n for n in ['lite_cpu_budget.py','lite008x_r2_supervisor.py','lite_standalone_supervise.py','lite_stage_a_learning.py','lite_accept_learning.py','lite_mission_status.py']]}
 evidence={'date':'2026-12-05','status':'STAGE_A_FAILED_AUTHORIZED_SCHEDULE_MISSION_INCOMPLETE','owner_readme_baseline':'7c0359b68987c71ef4a9ec01a88645d755ebbad4','gates':gates,'status_snapshot':status,'trajectories':trajectories,'B_component_analysis':components,'receipts':receipts,'resource_summary':resource_summary,'source_sha256':source,'checkpoint_audit':load(O/'r3-final-checkpoint-audit.json'),'optimizer_ledger':opt,'scientific_ledger_sha256':sha(O.parent/'LITE-008Z-update-ledger.json'),'regression_tests':{'policy':11,'existing_receipt_integrity':7},'limitations':['Polling is not hard physical CPU isolation.','Model-free excessive CPU test uses deterministic injected observations; no deliberate parallel numerical workload.','Raw receipts and generated checkpoints are local, not remote backups.','No shared-memory learning, generalization, unrestricted recall, incremental learning or production qualification.']}
 atomic_json(A/'MEMORILLA-LITE-STANDALONE-R3-EVIDENCE.json',evidence)
 cp=load(O/'mission-checkpoint.json');cp.update(phase='G3 failed authorized schedule',status=evidence['status'],gates=gates,next_action='No further Stage A optimizer authorization remains for B. Preserve checkpoints; do not launch G4/shared learning. A new scientific design/authorization is required before further training.',active_blocker='B margin remains below +0.1 after all 16 charged attempts',scientific_seconds=status['scientific_seconds'],reserved_seconds=status['reserved_seconds'],available_seconds=status['remaining_seconds'],optimizer_attempts_consumed=status['optimizer_attempts'],B_attempts_remaining=0,learned_checkpoints=status['directions'],current_git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
 cp.update(outstanding=['Stage A failed authorized schedule; new scientific design/authorization needed','G4-G12 remain incomplete as described in gates'],active_blockers=[cp['active_blocker']],completion_matrix=gates,optimizer_caps={'stage_a':32,'stage_b':64,'incremental':32,'combined':128},completed_optimizer_updates=sum(len(t['rows']) for t in trajectories.values()),optimizer_remaining={'stage_a_unused_not_transferable':32-status['optimizer_attempts'],'direction_A_unused_stopped':15,'direction_B':0,'stage_b_conditional':64,'incremental_conditional':32},remaining_scientific_seconds=status['remaining_seconds'],artifact_manifest='MEMORILLA-LITE-STANDALONE-R3-EVIDENCE.json',evidence_manifest='MEMORILLA-LITE-STANDALONE-R3-EVIDENCE.json',last_completed_action='Final supervised checkpoint/Adam audit; accepted B 14 updates; 13 exact restart reproductions',current_commit_before_publication=cp['current_git_commit'],current_source_base_commit='7c0359b68987c71ef4a9ec01a88645d755ebbad4',remote_head_verified=None,working_tree_clean=False,publication_status='Awaiting commit and remote verification; see local publication-checkpoint.json for final state')
 atomic_json(O/'mission-checkpoint.json',cp);atomic_json(A/'MEMORILLA-LITE-MISSION-CHECKPOINT.json',cp)
 table='\n'.join('| '+g+' | '+v+' |' for g,v in gates.items())
 learning_table='\n'.join(f"| {r['token']} | {r['post_b']:.9f} | {r['post_a']:.9f} | {r['absolute_correct_probability']:.6e} | {r['post_margin']:.9f} | {r['post_objective']:.9f} | {r['gradient_norm']:.6f} | {r['displacement']:.6f} |" for r in rows)
 report=f'''# Memorilla-Lite consolidated continuation report — R3

December 5, 2026 · Newport River Company · feature/memorilla-lite-android

## Conclusion

Mission incomplete. The revised CPU-consumption policy passed bounded qualification and removed the affinity blocker. Existing factual-B learning resumed with its original embedding and Adam state, unchanged LR 0.005, clipping 1.0, two-token objective and +0.1 margin stopping rule. **All 16 B attempts are now charged; B remains negative. Stage A failed its authorized schedule.** No shared-memory training was launched.

The owner README commit 7c0359b68987c71ef4a9ec01a88645d755ebbad4 was verified and integrated by fast-forward from 56560bb. Its original Stanford section is byte-for-byte preserved. Historical audits and failures are unchanged.

## Completion matrix

| Gate | Status |
|---|---|
{table}

## Revised supervisor and qualification

Normal scheduler migration is allowed. Affinity masks and changes are telemetry, not failure conditions. Process-wide user+system CPU ticks are summed once across the observed process group; per-thread ticks and schedstat runtime are recorded separately, never added to the process totals. Ten-second rolling CPU utilization uses interpolated window boundaries and rejects values above 1.05. Final wait4 CPU accounting and cumulative core-equivalent utilization are retained; final RSS and cumulative CPU excess also reject qualification. This is sampled consumption monitoring for cooperative processes, not hard isolation or a hostile-process sandbox. Process-group ownership does not claim containment of deliberately daemonized escapees.

11 model-free policy tests and 7 existing receipt/integrity tests passed. Coverage includes real affinity widening, real third-thread and extra-process rejection, injected CPU/RSS/memory violations, deadline termination, conservative atomic accounting, checkpoint integrity and refusal to publish rejected work. The CPU detector uses a deterministic 10-second synthetic timeline plus a rejection-path injection; no deliberate parallel numerical workload was executed. Soft deadline remains a recorded warning at 240 seconds; hard deadline terminates at 300 seconds.

The first zero-update Instruct confirmation failed during redundant inter-op configuration, before model execution. Its time remains charged. The corrected retry passed: maximum rolling CPU {receipts['cpu-policy-r3-frozen-confirmation-retry']['maximum_rolling_cpu']:.9f}; final CPU {receipts['cpu-policy-r3-frozen-confirmation-retry']['final_cpu_core_equivalents']:.9f}; peak wait4 RSS {receipts['cpu-policy-r3-frozen-confirmation-retry']['wait4']['maxrss_bytes']} bytes; two OS threads maximum; one intra-op/inter-op thread. G2 was not repeated.

## Stage A results and complete B trajectory

A remains at one update and margin {trajectories['A']['rows'][-1]['post_margin']:.9f}; it was already favored at initialization. This is not independent evidence of factual learning. B completed {len(rows)} updates over 16 charged attempts, including the two preserved historical resource failures. Combined charged attempts: {status['optimizer_attempts']}/128. Stage B and incremental attempts consumed: zero.

| Token | Correct log P | Incorrect log P | Absolute correct P | Correct margin | Objective | Gradient norm | Update displacement |
|---|---:|---:|---:|---:|---:|---:|---:|
{learning_table}

Initial B objective {initial['pre_objective']:.9f}; final {last['post_objective']:.9f}. Initial margin {initial['pre_margin']:.9f}; final {last['post_margin']:.9f}. Required margin: +0.1. Final absolute probability {math.exp(last['post_b']):.9e}.

### Measured failure analysis

The unchanged objective is correct-continuation NLL + 0.5 × softplus(−correct margin). Correct-answer NLL decreased from {components['initial_nll']:.9f} to {components['final_nll']:.9f}; the contrastive penalty changed from {components['initial_contrastive_penalty']:.9f} to {components['final_contrastive_penalty']:.9f}. The incorrect candidate also became more likely. Margin improved by {components['margin_improvement']:.9f}, but did not reverse. Objective improvement is therefore not acceptance success. All {components['clipped_updates']} completed B updates clipped their gradients. Final displacement from EOS is {last['displacement_from_eos']:.9f}; memory norm is {last['memory_norm']:.9f}. Movement is measured, but the data do not establish that more movement, another learning rate, or more steps would solve the failure. No retrospective objective or stopping-rule change was made.

## Persistence and independent engineering

The starting B checkpoint SHA-256 was verified as 19d1eb1fb22f45db4598a6e17b4cf508b0490019e6753e4e14b9cc54ddc2dd6d. Saved Adam state and the original trajectory were restored. {len(rows)-1} adjacent cross-process restarts exactly reproduce preceding objective, both scores and margin. Each new child writes an immutable pending checkpoint; only a successful parent receipt permits an atomic trajectory metadata pointer to accept it. Failed or interrupted candidates cannot overwrite the accepted pointer. Reserved attempts remain charged; the parent never refunds failures. A crash before publication leaves a recoverable pending candidate, not an automatically accepted update.

Accepted B checkpoint: `{status['directions']['B']['checkpoint']}`

SHA-256: `{status['directions']['B']['sha256']}`

A final supervised zero-update checkpoint audit loaded both accepted files and verified finite 576-dimensional memory and Adam moment tensors, LR 0.005, optimizer step counts A=1/B=14 and exact embedded-trajectory equality. No decoder or encoder was loaded.

The old canonical stage-a-B.pt is deliberately retained as historical recovery evidence. New loaders follow the checksum-validated checkpoint_path in trajectory metadata. The status/integrity CLI is executable on Android without numerical model imports:

```sh
python experiments/lite_mission_status.py --verify
```

This is an operator interface, not shared-memory inference. Shared-memory persistence, independent-development generalization, unrestricted factual recall, incremental retention and trained query-conditioned memory remain unexecuted. No protected holdout was accessed.

## Resource accounting

The eleven resumed B units peaked at {resource_summary['new_B_peak_rss_bytes']} RSS bytes; their maximum rolling consumption was {resource_summary['new_B_max_rolling_cpu']:.9f}, maximum final cumulative consumption {resource_summary['new_B_max_final_cpu']:.9f}, and minimum observed available memory {resource_summary['new_B_min_available_bytes']} bytes. Available mission receipts peak at {resource_summary['mission_peak_observed_rss_bytes']} RSS bytes.

Cumulative scientific execution: {status['scientific_seconds']:.9f} seconds. Historical reservation: {status['reserved_seconds']:.1f} seconds. Ceiling: 10800 seconds. Available time: {status['remaining_seconds']:.9f} seconds. Remaining time does not grant additional B attempts. Scientific RSS remains 1073741824 bytes; minimum available memory 536870912 bytes. Production RSS remains 268435456 bytes and is NOT qualified. Complete per-update resource summaries, source hashes, trajectories, clipping, displacement, norms and receipt hashes are in the R3 evidence JSON. Raw receipts and generated model checkpoints remain outside Git and are not remotely backed up.

## Terminal boundary and next action

B's authorized schedule is exhausted without factual preference reversal. G4 remains blocked by the unmet Stage A prerequisite and the preserved historical Projected-A failure. Do not launch Stage B or silently allocate A's unused attempts to B. Further learning requires a new prospective scientific design and explicit optimizer authorization. The original mission remains incomplete.

Publication commit, remote verification, clean-tree state and process cleanup are recorded in the local publication-checkpoint.json and the final execution response; a commit cannot contain its own hash. No historical report is overwritten.
'''
 (A/'MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R3.md').write_text(report)
 readme=readme.replace('individual latent-memory learning is in progress (Stage A PARTIAL)','the authorized individual-memory schedule ended without factual-B reversal (Stage A FAIL)')
 readme=readme.replace('**Latest verified experimental snapshot:**', '**Previous verified experimental snapshot:**',1)
 if '\n\nLatest continuation:' not in readme:readme=readme.replace('## Current scientific progress — December 5, 2026','## Current scientific progress — December 5, 2026\n\nLatest continuation: [R3 consolidated report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R3.md) and [measured evidence](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-R3-EVIDENCE.json). CPU-consumption policy qualified; B resumed and exhausted its unchanged authorized schedule without reversal.')
 readme=readme.replace('The latest committed experiment demonstrates actual on-device individual-memory optimizer updates, not yet successful two-direction factual learning. All figures below are reported in the [R2 scientific completion report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R2.md); this documentation update does not represent a new experimental run.','The latest experiment includes actual resumed learning. G1/G2 are retained; the updated learning and resource figures below come from R3. Historical R2 evidence remains available unchanged.')
 readme=readme.replace('| G3 — Individual memory learning | PARTIAL |','| G3 — Individual memory learning | FAIL — authorized B schedule exhausted |').replace('| G11 — Standalone experimental interface | NOT RUN |','| G11 — Standalone experimental interface | PARTIAL — read-only status/integrity CLI only |')
 start=readme.index('| Completed optimizer updates |');end=readme.index('## Development roadmap',start)
 readme=readme[:start]+f'''| Completed optimizer updates | 1 | {len(rows)} |
| Charged attempts including resource failures | 1 | 16 |
| Initial correct-answer margin | +2.746727 | -2.746727 |
| Latest correct-answer margin | {trajectories['A']['rows'][-1]['post_margin']:+.6f} | {last['post_margin']:+.6f} |
| Latest functional objective | {trajectories['A']['rows'][-1]['post_objective']:.6f} | {last['post_objective']:.6f} |
| Absolute correct-continuation probability | 9.00e-9 | {math.exp(last['post_b']):.6e} |

B's objective decreased, but the correct margin remained negative after its authorized schedule. Correct-answer NLL and the contrastive penalty are analyzed separately in R3. A was already favored initially. These results do not establish successful factual reversal, unrestricted recall or reusable memory generalization.

{len(rows)-1} cross-process B restarts exactly reproduced the preceding objective, both scores and margin. Candidate checkpoints are accepted only after successful parent resource receipts; metadata points to immutable checkpoint generations. Original checkpoints and historical failures are preserved. Raw receipts/checkpoints remain local, not remotely backed up. The model-free operator CLI `python experiments/lite_mission_status.py --verify` validates accepted checkpoint hashes; it is not an inference interface.

### Android resource accounting

| Measurement | Result |
|---|---:|
| Mission peak observed RSS | {resource_summary['mission_peak_observed_rss_bytes']} bytes |
| Scientific RSS ceiling | 1 GiB |
| Production RSS ceiling (not qualified) | 256 MiB |
| Cumulative scientific execution | {status['scientific_seconds']:.6f} s |
| Retained historical reservation | 300 s |
| Cumulative scientific ceiling | 10,800 s |
| Remaining scientific allowance | {status['remaining_seconds']:.6f} s |
| Charged optimizer attempts | {status['optimizer_attempts']} / 128 |
| Remaining B attempts | 0 |

**Qualified CPU policy:** normal scheduler migration; affinity telemetry only; ten-second rolling process CPU consumption limited to 1.05 core-equivalents; final wait4 accounting; two OS threads maximum; one numerical worker. This is monitored consumption, not hard physical single-core isolation. 11 policy tests and 7 receipt/integrity tests passed, followed by a zero-update frozen-Instruct confirmation. The preserved first confirmation failed on a redundant thread-setting call; its repaired retry passed.

**Current blocker:** B exhausted its 16 charged attempts without the required +0.1 margin. Shared-memory qualification/training remains gated. The affinity blocker is resolved, but the mission is not complete.

**Next action:** preserve the failed schedule and checkpoints; establish a new prospective scientific design and authorization before any additional B training. Do not retrain A, refund failures, increase caps or launch Stage B. Production, unrestricted recall and generalization remain unqualified.

'''+readme[end:]
 readme=readme.replace('Native-EOS gradients qualified; Stage A learning partial; shared-memory qualification pending','Native-EOS gradients qualified; Stage A failed authorized schedule; shared-memory qualification blocked').replace('Scientific layerwise execution demonstrated; affinity enforcement blocker; production qualification pending','Scientific CPU-consumption monitoring qualified; production qualification pending')
 assert readme.split(marker,1)[1]==baseline.split(marker,1)[1]
 readme=readme.replace('[Latest standalone mission scientific report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R2.md)','[Latest standalone mission scientific report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R3.md)')
 (ROOT/'README.md').write_text(readme)
 print(json.dumps({'status':status,'components':components},indent=2))
if __name__=='__main__':main()
