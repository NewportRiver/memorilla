# LITE-008-R1 Integration Checklist

Qualified interpreter: `$HOME/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python`

Completed:
- [x] Synthetic integration tests created.
- [x] Accepted and rejected transaction paths.
- [x] Authorization replay rejection.
- [x] Stale predecessor rejection.
- [x] Independent displacement validation.
- [x] Cumulative and absolute displacement limits.
- [x] Conservative historical charge and evaluation reserve checks.
- [x] Combined historical attempt ceiling.
- [x] Crash recovery after ledger publication.
- [x] Crash recovery before checkpoint promotion.
- [x] Duplicate execution and settlement prevention.
- [x] Rejected candidate preserves accepted checkpoint.
- [x] Training partition isolation.
- [x] Multi-update lineage: accepted, rejected, accepted.
- [x] Legitimate settled-attempt continuation distinguished from replay by attempt identity.
- [x] Normalized synthetic displacement target (`0.10`) and cumulative accepted-update lineage.
- [x] Qualified targeted suite: 45 passed.
- [x] Durable receipt persistence and receipt-derived exactly-once settlement tests: 49 passed.
- [x] Resource receipt validator with Android memory/thread/CPU/deadline rejection tests: 13 focused tests passed.
- [x] Controller requires validated resource receipt before RESOURCE_ACCEPTED; qualified suite: 58 passed.
- [x] Scientific training acceptance validator: eight orientations, finite metrics, mean improvement, degradation tolerance and regression protection; qualified suite: 65 passed.
- [x] Real worker persisted authorization binding before decoder loading; authorization regression suite and complete targeted suite: 74 passed.
- [x] Executable supervisor CLI modes: read-only preflight, synthetic qualification, recovery dispatch and guarded execute; complete targeted suite: 76 passed.
- [x] Worker rejects transactions lacking complete persisted identity bindings before decoder loading; complete targeted suite: 76 passed.
- [x] Evaluator freezes and re-hashes the checkpoint between training and fresh-confirmation evaluation; complete targeted suite: 76 passed.
- [x] Parent controller persists worker artifact identity bindings (basis, projection, decoder, displacement target and output) in transaction and authorization records; complete targeted suite: 76 passed.
- [x] Parent controller binds basis/projection/decoder to qualified runtime hashes/revision rather than placeholders; complete targeted suite: 76 passed.
- [x] Monitored subprocess adapter persists measured wall/CPU/RSS receipt and validates it before return; complete targeted suite: 77 passed.
- [x] Parent run_attempt accepts a monitored worker command and persists its measured receipt before RESOURCE_ACCEPTED; complete targeted suite: 77 passed.
- [x] Real worker CLI rejects incomplete persisted identity bindings before decoder loading; complete targeted suite: 78 passed.
- [x] Evaluator enforces actual training/fresh-confirmation result rows, positive margins, mandatory controls and checkpoint immutability; complete targeted suite: 79 passed.
- [x] Monitored receipts fail closed on nonzero worker return codes and deadline violations; timeout receipt recovery test passes; complete targeted suite: 80 passed.
- [x] CLI execute mode runs an explicitly supplied monitored command and persists a validated receipt; direct `/bin/true` execution verified; complete targeted suite: 80 passed.
- [x] CLI execute requires persisted transaction and authorization paths and forwards both to the real worker command; parent artifact presence verified.
- [x] Full isolated engineering suite passes: 314 passed, 21 warnings, 18 subtests; live preflight preserves 300-second reservation and reports 4125.270569022978 seconds available.
- [x] Real worker command binding now appends checkpoint/output/step/displacement/transaction/authorization arguments inside `run_attempt`; focused controller suite: 34 passed.
- [!] Real decoder cycle blocked: the frozen manifest exposes `projected_feature` metadata only, while `lite_stage_b1_r1_worker.py` requires per-orientation `feature_vectors`; no decoder execution or scientific charge was completed.

Exact command:
`$HOME/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python -m pytest -q --confcutdir=tests/lite tests/lite/test_stage_b_gradient_methods.py tests/lite/test_stage_b_worker.py tests/lite/test_contrastive_parent.py tests/lite/test_stage_b_r1_integration.py`

Next executable action:
Complete the real CLI parent controller and bind it to the actual decoder worker and authoritative ledger. Do not launch decoder execution until the CLI path passes the same synthetic suite.

Scientific execution status: NOT STARTED in this pass.
