# Memorilla-Lite consolidated continuation report — R3

December 5, 2026 · Newport River Company · feature/memorilla-lite-android

## Conclusion

Mission incomplete. The revised CPU-consumption policy passed bounded qualification and removed the affinity blocker. Existing factual-B learning resumed with its original embedding and Adam state, unchanged LR 0.005, clipping 1.0, two-token objective and +0.1 margin stopping rule. **All 16 B attempts are now charged; B remains negative. Stage A failed its authorized schedule.** No shared-memory training was launched.

The owner README commit 7c0359b68987c71ef4a9ec01a88645d755ebbad4 was verified and integrated by fast-forward from 56560bb. Its original Stanford section is byte-for-byte preserved. Historical audits and failures are unchanged.

## Completion matrix

| Gate | Status |
|---|---|
| G1 | PASS |
| G2 | PASS |
| G3 | FAIL — authorized B attempts exhausted without reversal |
| G4 | BLOCKED — unmet Stage A prerequisite; historical Projected-A unresolved |
| G5 | NOT RUN |
| G6 | NOT RUN |
| G7 | NOT RUN |
| G8 | NOT RUN |
| G9 | NOT RUN |
| G10 | PARTIAL — individual memory only |
| G11 | PARTIAL — read-only status/integrity CLI, no inference interface |
| G12 | NOT RUN — production ceiling unchanged |

## Revised supervisor and qualification

Normal scheduler migration is allowed. Affinity masks and changes are telemetry, not failure conditions. Process-wide user+system CPU ticks are summed once across the observed process group; per-thread ticks and schedstat runtime are recorded separately, never added to the process totals. Ten-second rolling CPU utilization uses interpolated window boundaries and rejects values above 1.05. Final wait4 CPU accounting and cumulative core-equivalent utilization are retained; final RSS and cumulative CPU excess also reject qualification. This is sampled consumption monitoring for cooperative processes, not hard isolation or a hostile-process sandbox. Process-group ownership does not claim containment of deliberately daemonized escapees.

11 model-free policy tests and 7 existing receipt/integrity tests passed. Coverage includes real affinity widening, real third-thread and extra-process rejection, injected CPU/RSS/memory violations, deadline termination, conservative atomic accounting, checkpoint integrity and refusal to publish rejected work. The CPU detector uses a deterministic 10-second synthetic timeline plus a rejection-path injection; no deliberate parallel numerical workload was executed. Soft deadline remains a recorded warning at 240 seconds; hard deadline terminates at 300 seconds.

The first zero-update Instruct confirmation failed during redundant inter-op configuration, before model execution. Its time remains charged. The corrected retry passed: maximum rolling CPU 0.927370191; final CPU 0.923560664; peak wait4 RSS 749649920 bytes; two OS threads maximum; one intra-op/inter-op thread. G2 was not repeated.

## Stage A results and complete B trajectory

A remains at one update and margin 2.740974426; it was already favored at initialization. This is not independent evidence of factual learning. B completed 14 updates over 16 charged attempts, including the two preserved historical resource failures. Combined charged attempts: 17/128. Stage B and incremental attempts consumed: zero.

| Token | Correct log P | Incorrect log P | Absolute correct P | Correct margin | Objective | Gradient norm | Update displacement |
|---|---:|---:|---:|---:|---:|---:|---:|
| stage-a-B-01 | -21.259216309 | -18.543008804 | 5.851129e-10 | -2.716207504 | 22.649335861 | 3.149658 | 0.119999 |
| stage-a-B-02 | -21.024679184 | -18.292657852 | 7.397719e-10 | -2.732021332 | 22.422218323 | 3.084408 | 0.114510 |
| stage-a-B-03 | -20.818454742 | -18.066629410 | 9.092012e-10 | -2.751825333 | 22.225296021 | 2.452265 | 0.108198 |
| stage-a-B-06 | -20.705657959 | -18.008436203 | 1.017764e-09 | -2.697221756 | 22.086877823 | 56.085100 | 0.082144 |
| stage-a-B-07 | -20.570920944 | -17.895097733 | 1.164562e-09 | -2.675823212 | 21.942123413 | 2.386215 | 0.085253 |
| stage-a-B-08 | -20.425392151 | -17.781036377 | 1.346992e-09 | -2.644355774 | 21.781890869 | 2.827185 | 0.086371 |
| stage-a-B-09 | -20.287605286 | -17.684206009 | 1.545984e-09 | -2.603399277 | 21.625009537 | 2.684212 | 0.088659 |
| stage-a-B-10 | -20.133571625 | -17.590272903 | 1.803437e-09 | -2.543298721 | 21.443056107 | 7.056346 | 0.082483 |
| stage-a-B-11 | -20.084501266 | -17.713764191 | 1.894139e-09 | -2.370737076 | 21.314521790 | 3.574725 | 0.081439 |
| stage-a-B-12 | -19.936813354 | -17.591997147 | 2.195594e-09 | -2.344816208 | 21.154993057 | 8.495872 | 0.072957 |
| stage-a-B-13 | -19.726139069 | -17.302392960 | 2.710483e-09 | -2.423746109 | 20.980453491 | 8.031490 | 0.070813 |
| stage-a-B-14 | -19.595949173 | -17.184169769 | 3.087361e-09 | -2.411779404 | 20.844770432 | 3.574620 | 0.070449 |
| stage-a-B-15 | -19.466476440 | -17.115266800 | 3.514121e-09 | -2.351209641 | 20.687574387 | 5.558276 | 0.068721 |
| stage-a-B-16 | -19.388952255 | -17.161832809 | 3.797388e-09 | -2.227119446 | 20.553716660 | 3.365853 | 0.071087 |

Initial B objective 22.907421112; final 20.553716660. Initial margin -2.746726990; final -2.227119446. Required margin: +0.1. Final absolute probability 3.797388455e-09.

### Measured failure analysis

The unchanged objective is correct-continuation NLL + 0.5 × softplus(−correct margin). Correct-answer NLL decreased from 21.502975464 to 19.388952255; the contrastive penalty changed from 1.404445773 to 1.164765186. The incorrect candidate also became more likely. Margin improved by 0.519607544, but did not reverse. Objective improvement is therefore not acceptance success. All 14 completed B updates clipped their gradients. Final displacement from EOS is 1.084312310; memory norm is 3.564449722. Movement is measured, but the data do not establish that more movement, another learning rate, or more steps would solve the failure. No retrospective objective or stopping-rule change was made.

## Persistence and independent engineering

The starting B checkpoint SHA-256 was verified as 19d1eb1fb22f45db4598a6e17b4cf508b0490019e6753e4e14b9cc54ddc2dd6d. Saved Adam state and the original trajectory were restored. 13 adjacent cross-process restarts exactly reproduce preceding objective, both scores and margin. Each new child writes an immutable pending checkpoint; only a successful parent receipt permits an atomic trajectory metadata pointer to accept it. Failed or interrupted candidates cannot overwrite the accepted pointer. Reserved attempts remain charged; the parent never refunds failures. A crash before publication leaves a recoverable pending candidate, not an automatically accepted update.

Accepted B checkpoint: `/data/data/com.termux/files/home/.cache/memorilla-lite/standalone-mission/pending/stage-a-B-16/stage-a-B.pt`

SHA-256: `4f5be141609fd54d34c61821bb70d0dcd160e097cafb039d1f6ac25e50f99dc3`

A final supervised zero-update checkpoint audit loaded both accepted files and verified finite 576-dimensional memory and Adam moment tensors, LR 0.005, optimizer step counts A=1/B=14 and exact embedded-trajectory equality. No decoder or encoder was loaded.

The old canonical stage-a-B.pt is deliberately retained as historical recovery evidence. New loaders follow the checksum-validated checkpoint_path in trajectory metadata. The status/integrity CLI is executable on Android without numerical model imports:

```sh
python experiments/lite_mission_status.py --verify
```

This is an operator interface, not shared-memory inference. Shared-memory persistence, independent-development generalization, unrestricted factual recall, incremental retention and trained query-conditioned memory remain unexecuted. No protected holdout was accessed.

## Resource accounting

The eleven resumed B units peaked at 749813760 RSS bytes; their maximum rolling consumption was 0.980540046, maximum final cumulative consumption 0.971049317, and minimum observed available memory 996913152 bytes. Available mission receipts peak at 751013888 RSS bytes.

Cumulative scientific execution: 2538.055762815 seconds. Historical reservation: 300.0 seconds. Ceiling: 10800 seconds. Available time: 7961.944237185 seconds. Remaining time does not grant additional B attempts. Scientific RSS remains 1073741824 bytes; minimum available memory 536870912 bytes. Production RSS remains 268435456 bytes and is NOT qualified. Complete per-update resource summaries, source hashes, trajectories, clipping, displacement, norms and receipt hashes are in the R3 evidence JSON. Raw receipts and generated model checkpoints remain outside Git and are not remotely backed up.

## Terminal boundary and next action

B's authorized schedule is exhausted without factual preference reversal. G4 remains blocked by the unmet Stage A prerequisite and the preserved historical Projected-A failure. Do not launch Stage B or silently allocate A's unused attempts to B. Further learning requires a new prospective scientific design and explicit optimizer authorization. The original mission remains incomplete.

Publication commit, remote verification, clean-tree state and process cleanup are recorded in the local publication-checkpoint.json and the final execution response; a commit cannot contain its own hash. No historical report is overwritten.
