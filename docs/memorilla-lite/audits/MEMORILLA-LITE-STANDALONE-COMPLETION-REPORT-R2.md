# Memorilla-Lite standalone completion report — R2

Date: December 4, 2026. Required owner baseline: `f41b52a2b130ab9c9154f025ad679ccc48596706`.

## Executive conclusion

**Not complete. Numerical qualification passed and actual Stage A learning began. A recurrent single-core-affinity enforcement failure stopped further scientific execution.** This is mission stop condition D, not a renewed investigation into the second thread's role. Two total OS threads remain authorized. No request to reclassify that thread is necessary.

The actual-model confirmation, independent Instruct gradients, output-head equivalence, representative residual decomposition and both native-EOS factual orientations passed. The current individual A embedding favors A; B still favors the wrong continuation after three completed updates. Stage A's two-direction functional acceptance is not met. Stage B must not start.

This report supersedes the current-status conclusions of the earlier completion report and thread-role addendum without modifying those historical reports. The original Projected-A R3 NO-GO remains unchanged.

## Completion matrix

| Gate | Status | Recoverable evidence / limitation |
|---|---|---|
| G1 tensor/runtime | PASS | Synthetic actual reshape/backward tests; two-thread actual-model confirmation |
| G2 independent Instruct gradient qualification | PASS | `MEMORILLA-LITE-STAGE-A-NUMERICAL-GATE.json`; reduced-depth independent autograd, full-depth native-EOS checks, head equivalence, six residual checks |
| G3 individual Stage A learning | PARTIAL | A: one update; B: three updates. B margin remains negative. Two further attempts failed resource enforcement |
| G4 Stage B numerical qualification | BLOCKED | Stage A functional prerequisite unmet; historical Projected-A failure unresolved |
| G5 shared residual learning | NOT RUN | No D updates |
| G6 independent-development generalization | NOT RUN | No claim from the calibration pair |
| G7 unrestricted factual answers | NOT RUN | Zero generation trials |
| G8 incremental learning/retention | NOT RUN | Zero incremental updates |
| G9 query-conditioned memory behavior | NOT RUN | No new integration claimed |
| G10 persistence/restart | PARTIAL | Individual Stage A checkpoints, optimizer state, exact restart scores and corruption rejection; no learned shared-memory persistence qualification |
| G11 standalone interface | NOT RUN | Experimental CLI work units only; no functioning standalone recall interface |
| G12 production resources | NOT RUN | Scientific success is not 256 MiB production qualification |

## Numerical results

The qualified frozen Instruct revision is `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The two complete continuation candidates are `bright blue` = `[5681,4461]` and `bright green` = `[5681,2654]`; contextual tokenization is checked in the experiment. Memory is `[1,1,576]`, query prefix `[1,39,576]`, and candidate embeddings `[1,2,576]`, CPU FP32 operating calculations using retained frozen BF16 weights.

Conventional reduced-depth combined-objective autograd versus independently sequenced layerwise VJP:

| Orientation | Gradient relative L2 | Cosine | Norm ratio |
|---|---:|---:|---:|
| A | 2.8942635679e-6 | 0.9999999999959763 | 0.9999994257102695 |
| B | 1.4316960937e-6 | 0.9999999999991849 | 1.0000006476631813 |

Candidate-score, objective and selected-logit differences were zero. Prediction-only vocabulary calculation versus full-sequence vocabulary reference also produced zero score, loss, logit and memory-gradient differences, with full-vocabulary softmax normalization intact. These independent-autograd/head comparisons are reduced-depth, not an unsupported full-depth conventional-autograd claim.

Residual decomposition used actual operating activations and score-derived cotangents at layers 0, 15 and 29 for both candidates. All six comparisons passed; relative gradient errors ranged approximately 8.85e-8 to 1.46e-7. Attention and MLP branch and identity contribution norms are preserved separately in raw results.

Retained full-depth native-EOS factual-A R3 evidence was reused. Missing factual B was executed with uniform, random-17, random-29 and analytical directions at epsilon .003 and .01. All eight comparisons passed the predeclared 10% criterion; the largest observed relative error was approximately 2.1711%. No R3 acceptance criterion was retroactively changed.

Initial residual/B runs contained observed affinity widening and repinning. Those receipts were **not** used to seal the gate. Original observations were preserved under `prior-affinity-drift/`, and only the specific affected work units were rerun under fail-closed affinity enforcement. Both replacement runs passed without observed drift. Confirmation and text controls were not repeated.

## Actual Stage A learning

Frozen calibration query: `What color is the boat named Arven?`

Ordinary textual evidence produced correct margins of +6.6803875 for A and +6.4598160 for B. Latent training received the identical query without factual text; only the separately trained embedding carried the direction-specific information.

Both embeddings started from the same native Instruct EOS. Fixed settings: Adam LR .005, default betas/epsilon, finite-gradient norm clipping at 1, one update per recoverable subprocess, stop at correct margin >= .1, no uncontrolled hyperparameter search. Only the 576-dimensional external embedding learned. Decoder parameters remained frozen and without gradients.

| Measurement | A | B |
|---|---:|---:|
| Completed optimizer updates | 1 | 3 |
| Charged attempts including failures | 1 | 5 |
| Initial correct margin | +2.74672699 | -2.74672699 |
| Latest correct margin | +2.74097443 | -2.75182533 |
| Initial objective | 18.78733063 | 22.90742111 |
| Latest objective | 18.55682945 | 22.22529602 |
| Absolute complete correct-continuation probability | 9.00420875e-9 | 9.09201165e-10 |

A already preferred blue before learning; its positive result alone does not demonstrate a factual reversal. B's objective improved primarily without achieving the required preference reversal. The budget was not exhausted: this is incomplete learning interrupted by resources, not proof that the architecture cannot learn.

Memory-independent controls all preferred A: native EOS margin +2.746727, fixed random +2.810312, historical fixed soft prompt +2.516083, no memory +2.848923. Absolute continuation probabilities are very small. No unrestricted recall, reusable associative memory or generalization claim follows from these results.

## Resource blocker and accounting

The permitted two-thread policy was implemented and actual-model-confirmed. Numerical intra/inter-op and OpenMP/MKL/OpenBLAS settings remain one. The official autograd multithreading-disabled context is used for gradients and optimizer steps; synthetic regression exercises both `autograd.grad` and `backward`.

The supervisor checks aggregate process-tree RSS, available memory, process count, all observed TIDs, each TID's affinity and CPU runtime, and deadlines. Runtime affinity environment settings and launch-time pinning were installed. During B attempts 04 and 05, the observed main-thread affinity widened from CPU 0 to CPUs 0–5. The actor changing those masks has **not** been established. The supervisor repinned then rejected each run. No internal-thread classification investigation was repeated.

The final implementation raises a fatal runtime exception for affinity drift, preventing a disappearing-process telemetry grace path from accidentally converting that observation into success. An executable cleanup regression verifies that behavior. No elevated privileges, kernel bypass, dependency installation or PyTorch modification was attempted.

- Cumulative scientific execution: **2331.542354181 seconds**.
- Historical reservation retained: **300 seconds**.
- Cumulative ceiling: **10800 seconds**.
- Remaining after retained reservation: **8168.457645819 seconds**.
- Optimizer authorization charged: **6 / 128**: four completed updates, two failed attempts retained.
- Stage A remaining authorization: 26 attempts total; B has 11 remaining. A reached its prospective stopping criterion.
- Stage B and incremental authorizations remain conditional and unused.
- Peak observed RSS across available mission receipts: **751013888 bytes**.
- Scientific RSS limit: 1073741824 bytes; reserve: 536870912 bytes.
- No surviving experimental process was observed after cleanup.

The earlier model confirmation had peak RSS 714240000 bytes and at most two OS threads, with no observed affinity correction. No production-readiness inference is made from these scientific runs.

## Persistence and immutable artifacts

The actual B checkpoint was reopened between completed updates. Two independent process restarts reproduced the preceding post-update objective, both candidate scores and margin exactly before the next update. Adam state and individual update checkpoints were retained. Both current checkpoint byte streams reopened identically; corrupted disposable copies were rejected. Seven executable stdlib supervisor/receipt/persistence tests passed, including interrupted atomic publication and immediate fatal-affinity cleanup.

This is partial individual-embedding recovery evidence, not full Stage B/incremental persistence qualification. The integrity-before-deserialization helper was tested on actual checkpoint bytes and disposable corruption; its final integration has not been rerun with model loading after the resource stop.

After learning, 25 immutable model/tokenizer/encoder/projection inventory entries were rehashed successfully. Original projection SHA-256 remains `1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85`. The retained historical soft prompt was hash-checked before controls. Historical teachers and the live production memory database were not modified. No missing historical provenance is claimed recovered.

Current learned checkpoints:

- A: `/data/data/com.termux/files/home/.cache/memorilla-lite/standalone-mission/stage-a-A.pt`
  SHA-256 `8c794f1fa7ab0e53fdc795eff596d5bffb3bbc74590406ae48ceb80d13f8b3a8`
- B: `/data/data/com.termux/files/home/.cache/memorilla-lite/standalone-mission/stage-a-B.pt`
  SHA-256 `19d1eb1fb22f45db4598a6e17b4cf508b0490019e6753e4e14b9cc54ddc2dd6d`

Complete raw observations, per-TID samples, optimizer states and archived update checkpoints remain in the isolated cache directory. `MEMORILLA-LITE-STANDALONE-R2-EVIDENCE.json` records exact locations, sizes and SHA-256 identities. Raw receipts and learned binaries are locally recoverable, not claimed remotely backed up. Compact measured evidence and executable source are published in Git.

## Reproduction and safe continuation

From the repository:

```sh
/data/data/com.termux/files/home/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python tests/lite/test_standalone_mission_receipts.py
```

Inspect `MEMORILLA-LITE-MISSION-CHECKPOINT.json`, the cache `mission-checkpoint.json`, scientific ledger and `optimizer-ledger.json` before any numerical execution. Do not rerun the gate-sealing script after learning starts; it now rejects that action to prevent checkpoint/counter resets. Do not reuse work-unit labels or failed optimizer tokens.

After reliable single-core enforcement is restored, the next unfinished authorized action is:

```sh
python experiments/lite_standalone_supervise.py stage-a-B-06 experiments/lite_stage_a_learning.py train B 1 stage-a-B-06
```

This resumes B's three-update checkpoint and existing Adam state. It does not restart G2, change LR, refund failed attempts or authorize Stage B prematurely. No new numerical execution should be launched merely to repeat the known affinity failures.

## Prohibited conclusions

This is verified numerical machinery plus partial individual-embedding learning. It is not yet a two-direction functional scientific demonstration, a standalone learned-memory research prototype, a production-qualified Memorilla-Lite release, a reproduction of the original Memorilla architecture, or a Hermes/APEX integration. Independent-development, relational relevance, unrestricted generation, incremental learning and production-resource results remain unavailable.
