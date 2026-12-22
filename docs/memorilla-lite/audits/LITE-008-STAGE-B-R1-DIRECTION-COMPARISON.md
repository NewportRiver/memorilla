# LITE-008-STAGE-B-R1 Direction Comparison

Mission: `LITE-008-STAGE-B-R1-DIAGNOSTIC`
Repository: `NewportRiver/memorilla`
Branch: `feature/memorilla-lite-android`
Baseline: `4243de99d03524da523dbc475cdad863eb51dc7f`
Status: **DIAGNOSTIC PARTIAL / CORRECTIVE LEARNING NOT EXECUTED**

## Owner boundary

The owner authorized qualified-runtime recovery, offline analysis, bounded raw-gradient recomputation, regression work, confirmation-partition preparation, and protocol freezing. No corrective optimizer update was authorized or executed. The original failed eight-update experiment and checkpoint remain immutable.

## Qualified runtime

The requested interpreter exists and was used by absolute path:

`$HOME/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python`

Verified identities:

- Python 3.13.13
- PyTorch 2.11.0
- Transformers 4.57.6
- NumPy 2.4.4
- ONNX Runtime 1.27.0
- Tokenizers 0.22.2
- Safetensors 0.8.0

Targeted qualified test command:

```text
$PY -m pytest -q --confcutdir=tests/lite \
  tests/lite/test_stage_b_gradient_methods.py \
  tests/lite/test_stage_b_worker.py \
  tests/lite/test_contrastive_parent.py
```

Result after the effective-displacement additions: **26 passed in 2.77 seconds**.
No dependencies were installed.

## Accounting reconciliation

The authoritative ledger is:

`$HOME/.cache/memorilla-lite/LITE-008Z-update-ledger.json`

The live values remain:

- Cumulative ceiling: `10800` scientific seconds.
- Actual recorded scientific seconds: `4495.172071329027`.
- Reserved seconds: `300.0`.
- Ledger-derived available allowance: `6004.827928670973` seconds.
- Additional diagnostic allocation authorized by this directive: `900` seconds.
- Additional seconds consumed by this mission: `0`.
- Remaining allowance before any new reservation: `6004.827928670973` seconds.

The ledger records a completed `stage-b-evaluation` work unit with `62.02805347600952` elapsed seconds, receipt path in `stage-b-evaluation.json`, and settlement in the ledger.

The later artifact

`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-gradient-analysis.json`

has an artifact timestamp later than the ledger's last update, but no command, work-unit identity, resource receipt, reservation, or settlement record. The related feature-geometry artifact has the same provenance gap. Consequently, exact historical consumption for the common-checkpoint gradient diagnostic cannot be established from recoverable accounting evidence. The 300-second reservation was not reclaimed or reset. The authoritative ledger was not modified.

Per the authorization boundary, new decoder execution is stopped until the missing historical accounting is reconciled or an owner-approved conservative upper-bound settlement is recorded. No raw-gradient recomputation was launched.

## Preserved checkpoint identities

Authoritative checkpoint:

`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-authoritative.pt`

Expected and observed SHA-256:

`9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`

The checkpoint was not opened for mutation, changed, or promoted.

## Existing Gram-matrix analysis

The existing diagnostic contains eight gradient norms and the complete 8x8 cosine matrix, but not raw FP32 gradient tensors. The analysis therefore uses the exact Gram representation implied by the stored rounded norms and cosines:

`K[i,j] = norm[i] * norm[j] * cosine[i,j]`

This does not reconstruct arbitrary gradient tensors.

Orientation order is preserved as:

```text
stageb_train_00:a
stageb_train_00:b
stageb_train_01:a
stageb_train_01:b
stageb_train_02:a
stageb_train_02:b
stageb_train_03:a
stageb_train_03:b
```

Checks over the stored values:

- Symmetry maximum absolute error: `0.0`.
- All Gram entries finite: yes.
- Minimum eigenvalue of the symmetrized Gram matrix: `0.004862602868256117`.
- Positive semidefinite within the precision of the stored measurements: yes.
- Diagonal consistency: within approximately `3e-8` of squared stored norms; discrepancy is attributable to rounded serialized measurements.

Stored gradient norms:

```text
[0.4265052974, 0.2325873524, 0.7857444882, 0.2822814882,
 1.1282947063, 0.0960077047, 0.0703935256, 0.7259275317]
```

### Exact Gram-derived candidate diagnostics

The first-order loss-change convention is `-dot(direction, gradient_i)` for a positive step. Negative values predict improvement; positive values predict degradation. Neutral tolerance is `1e-9` in the unscaled Gram diagnostic.

For the arithmetic mean (`c_i = 1/8`):

- Parameter-space norm from Gram matrix: `0.2030546560`.
- Cosines: `[-0.0541, 0.2367, 0.5242, 0.0545, 0.7120, 0.2668, -0.0117, 0.4644]`.
- Predicted loss changes: `[+0.004685, -0.011178, -0.083630, -0.003124, -0.163113, -0.005201, +0.000167, -0.068455]`.
- Improving orientations: `6`.
- Degrading orientations: `2`.
- Neutral orientations: `0`.
- Worst predicted degradation: `+0.004685`.

For an individual direction `g_0`:

- Parameter-space norm: `0.4265052847`.
- Cosines: `[1.0000, -0.0753, -0.0909, 0.0290, -0.4413, 0.0040, 0.0245, 0.0856]`.
- Predicted loss changes: `[-0.181907, +0.007468, +0.030457, -0.003486, +0.212342, -0.000165, -0.000735, -0.026496]`.
- Improving orientations: `5`.
- Degrading orientations: `3`.
- Worst predicted degradation: `+0.212342`.

For the norm-balanced mean (`c_i` proportional to `1/norm_i`):

- Parameter-space norm: `0.0733913804`.
- Cosines: `[0.1903, 0.4061, 0.3351, 0.3010, 0.3359, 0.5066, 0.3393, 0.4000]`.
- Predicted loss changes: `[-0.005958, -0.006931, -0.019321, -0.006235, -0.027815, -0.003570, -0.001753, -0.021311]`.
- Improving orientations: `8`.
- Degrading orientations: `0`.
- Worst predicted degradation: none; largest predicted improvement magnitude `0.027815`.

These norm-balanced results are Gram-derived and use rounded historical measurements. They are not a substitute for raw-gradient PCGrad or for a measured decoder loss response. The historical artifact reports an arithmetic aggregate norm of `1.6244375706`; that value is not the norm of the equal-weight mean and is retained only as historical evidence.

## Effective-displacement implementation

`experiments/lite_stage_b_gradient_methods.py` now provides:

- `effective_displacement(direction, features)` = `max_i ||direction @ u_i||`.
- `scale_to_effective_displacement(direction, features, target_displacement)`.

The implementation rejects nonfinite FP32 directions/features, invalid dimensions, empty feature sets, and nonpositive/nonfinite targets. Zero or negligible effective displacement returns a zero direction rather than amplifying numerical noise. The achieved displacement is recomputed after scaling.

This is parameter-direction scaling only. It is not an Adam update and does not mutate `D` or optimizer state.

## Raw-gradient diagnostic status

Required raw identities were not recomputed because the historical accounting gap failed the explicit precondition for new decoder execution. Therefore this report does not claim:

- Raw FP32 parameter-gradient recovery.
- Decoder-derived memory-gradient recovery for all eight orientations.
- Direct-tensor/Gram agreement.
- Measured PCGrad direction.
- Measured matched-displacement loss response.
- Adam-state direction or update equivalence.

The minimum next work unit remains one parent-supervised, read-only common-checkpoint diagnostic that emits eight detached FP32 parameter gradients, decoder-derived memory gradients, canonical features, projected `u_i`, loss/margin, and artifact identities, with a resource receipt and ledger settlement. It must not instantiate an optimizer or call `step()`.

## Fresh confirmation partition

Creation and qualification were not performed in this mission because the accounting gate blocked decoder work and the repository's existing manifest/qualification artifacts were not altered. The exposed independent-development partition remains diagnostic only and is not confirmation evidence.

The next frozen confirmation artifact must contain at least four new factual pairs/eight orientations with distinct entities and associations, historical exposure and overlap audit, ordinary-text competence, canonical individual features and hashes, frozen candidate token identities, causal positions, orientation-invariant evidence-free prefixes, maximum sequence length 64, and a predeclared acceptance rule. Membership must be frozen before corrective learning, with no learned-outcome-based selection and no protected-holdout access.

## Frozen corrective protocol proposal

No optimizer execution is authorized by this report. For eventual approval, use one internally consistent comparison allocation:

- Common starting checkpoint: immutable `stage-b-authoritative.pt` only after its role is explicitly approved; otherwise a separately declared common checkpoint.
- Frozen decoder, encoder, `W`, and `Q`; only `D` would be trainable.
- Batch size one, one external memory slot, maximum sequence length 64.
- Candidate methods: balanced sequential Adam, arithmetic aggregate, and deterministic fixed-order PCGrad aggregate. Norm-balanced aggregation remains a diagnostic control unless separately approved.
- Eight gradient evaluations per aggregate cycle.
- Comparison budget: at most 900 seconds for diagnostic preparation only; corrective learning requires a separate owner-approved budget allocation.
- Candidate comparisons must match maximum effective displacement, not raw parameter norm.
- Gradient clipping and learning rate must be frozen before execution; no method selection from exposed-development outcomes.
- Mandatory evaluation reserve remains separate from learning budget.
- Stop on resource-limit failure, nonfinite values, checkpoint-integrity failure, or two consecutive balanced cycles without training-objective improvement.
- Training acceptance remains at least 3/4 complete factual pair reversals with positive margins for both orientations and no ties.
- Fresh confirmation acceptance must be frozen before learning and must not use learned outcomes for membership selection.

Because raw-gradient and fresh-confirmation gates are incomplete, no method is selected or promoted by this report. The Gram diagnostic suggests that norm balancing is a useful control and that arithmetic averaging retains two harmful first-order orientations, but this is not sufficient to authorize learning.

## Regression evidence

Qualified targeted suite after implementation:

```text
26 passed in 2.77s
```

The original checkpoint was not modified. No optimizer was instantiated for scientific execution, no optimizer step was called, and no new decoder work unit was launched.

## Remaining engineering integrity requirements

Before any charged corrective optimizer execution:

- Reconcile the untracked gradient-artifact provenance and historical scientific accounting.
- Preserve the 300-second reservation until its owner settles it.
- Complete the parent-supervised raw-gradient diagnostic with receipt and settlement.
- Add direct-tensor/Gram agreement evidence.
- Create and freeze the fresh confirmation partition.
- Freeze one candidate protocol and a single consistent resource allocation.
- Verify atomic checkpoint promotion, authorization consumption, durable recovery, independent candidate validation, combined accounting, reserve enforcement, immutable identities, and monitored subprocess receipts.

## Owner decision boundary

This mission produced verified runtime recovery, offline Gram analysis, effective-displacement implementation, and passing targeted regression evidence. It stops at the explicit accounting gate. No corrective optimizer update was executed, and no original artifact was overwritten.

Owner approval/action required next: reconcile the provenance and settlement of `stage-b-gradient-analysis.json` (or authorize a conservative upper-bound ledger settlement), then permit the one supervised raw-gradient diagnostic.
