# LITE-008-STAGE-B-R1 Corrective Optimization Design

Baseline: `f8eb3c75ae67616b7d5e1a78e854afc23401c951`
Status: DESIGN ONLY — no optimizer update authorized or executed.

## Preserved baseline

The original Stage B experiment remains immutable:

- Training complete reversals: 1/4.
- Independent-development complete reversals: 0/4.
- Accepted optimizer updates: 8.
- Charged attempts: 12.
- Maximum cumulative effective displacement: `0.08410689684429802`.
- Projected-feature condition number: `212.7649561222027`.
- Projected-feature rank: 8.
- Negative common-checkpoint gradient relationships: 12/28.
- Near-orthogonal relationships: 22/28.
- Original decision: `FAIL_SCIENTIFIC_ACCEPTANCE`.

The authoritative checkpoint was not modified:

`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-authoritative.pt`

SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`

## Current authoritative accounting

The authoritative ledger is `$HOME/.cache/memorilla-lite/LITE-008Z-update-ledger.json`.

Observed current values:

- Cumulative scientific limit: `10800` seconds.
- Actual scientific seconds: `4495.172071329027`.
- Outstanding reservation: `300.0` seconds.
- Available combined allowance after outstanding reservation: `6004.827928670973` seconds.
- Historical Stage B optimizer attempts: 12 charged attempts, 8 accepted transitions.
- New optimizer attempts in this design: 0.
- Remaining physical storage: approximately `3.4 GiB`.
- Available memory: approximately `1.3 GiB` according to the live Termux check.

No cumulative resource increase is assumed. The 300-second reservation must remain accounted for until its existing owner settles it.

## Offline gradient evidence

The preserved artifact is:

`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-gradient-analysis.json`

It contains eight gradient norms, the 8x8 parameter-gradient cosine matrix, aggregate norm, and aggregate cosine values, but not the eight raw FP32 gradient tensors. Therefore exact A/B/C/D direction construction at matched effective displacement cannot be recovered from this artifact alone. Reconstructing raw tensors from norms and cosines is mathematically non-unique and was not attempted.

Preserved values:

- Gradient norms: `[0.426505, 0.232587, 0.785744, 0.282281, 1.128295, 0.096008, 0.070394, 0.725928]`.
- Existing aggregate norm: `1.624438`.
- Minimum pairwise cosine: `-0.441255`.
- Negative pairs: `12/28`.
- Near-orthogonal pairs: `22/28`.
- Aggregate cosine by orientation: `[-0.0541, 0.2367, 0.5242, 0.0545, 0.7120, 0.2668, -0.0117, 0.4644]`.

Minimum supervised recomputation required for exact direction comparison: one read-only, common-checkpoint, sequential gradient-only work unit producing eight detached FP32 tensors, their feature vectors `u_i = Q^T x_i`, and a checksum-bound diagnostic artifact. It must not call an optimizer or mutate D. This is not executed by this design.

## Implemented model-independent gradient module

Added `experiments/lite_stage_b_gradient_methods.py`.

It provides:

- Arithmetic mean.
- Deterministic fixed input-order PCGrad.
- Gradient-norm-balanced mean.
- Matched-norm scaling.
- First-order diagnostic counts and cosines.
- FP32, finite, shape, and zero-norm validation.

For each conflict, the implementation applies:

`g_i <- g_i - (g_i · g_j / ||g_j||²) g_j`

only when `g_i · g_j < 0` and `||g_j||² > 1e-20`. Original input gradients are detached and never mutated. PCGrad is deterministic because it uses input order rather than random shuffling.

Synthetic regression tests cover aligned, orthogonal, conflicting, exactly opposing, zero, nonfinite, deterministic, shape, aggregation, and norm-scaling behavior.

## Direction comparison protocol

Exact numerical A/B/C/D comparison is intentionally pending raw-gradient recovery. Once a read-only diagnostic artifact exists, all directions must be compared after scaling to a common effective displacement budget, not by raw norm:

- A: each original sequential direction, evaluated as its own `g_i` and as the frozen sequential schedule.
- B: arithmetic mean `mean(g_i)`.
- C: deterministic PCGrad aggregate.
- D: norm-balanced aggregate `mean(g_i / ||g_i||)`.

For each direction, compute:

- Aggregate norm.
- Cosine to each original gradient.
- Predicted first-order loss change `-dot(direction, g_i)` for a positive step convention.
- Count of predicted improving/degrading orientations.
- Worst predicted degradation.
- Effective displacement `||direction @ u_i||` across all eight training features.

All directions must be scaled to the same maximum effective displacement before comparison. A larger unscaled norm is not evidence of a better method.

The module does not claim PCGrad guarantees improvement for every orientation. Projection can improve conflict alignment while reducing useful magnitude or harming another association.

## Mobile execution design

A future diagnostic or experiment must:

- Process batch size one.
- Process the eight orientations sequentially.
- Retain only detached FP32 parameter gradients and compact feature vectors.
- Release decoder intermediates after every orientation.
- Use one external memory slot.
- Keep decoder, encoder, W, and Q frozen.
- Use one numerical intra-op and one numerical inter-op thread.
- Stay below the established RSS, CPU, thread, reserve, soft-deadline, and hard-deadline limits.

A gradient evaluation is not an optimizer update and must receive separate ledger accounting. Eight 576x8 FP32 parameter gradients are approximately 144 KiB before metadata.

## Prospective staged corrective comparison

No candidate is selected from the exposed independent-development results. The proposed comparison is training-only and must be frozen before any future execution.

Common starting point:

- The immutable zero-D predecessor or a newly authorized common checkpoint, declared before execution.
- Same Q, W, encoder, decoder, manifest, feature order, and candidate-token contract.
- Same Adam hyperparameters if Adam is used: learning rate 0.01, betas `(0.9, 0.999)`, epsilon `1e-8`, gradient clip norm 1.0.
- No protected holdout access.

Candidate A — balanced repeated exposure:

- Original Adam update rule.
- One balanced pass over all eight training orientations per cycle.
- Maximum 16 charged optimizer attempts.
- Maximum effective cumulative displacement 0.1682, exactly twice the original observed 0.0841 diagnostic scale.
- Stop if all training pairs reverse, if a per-update displacement limit is reached, or if two consecutive balanced cycles fail to improve the aggregate training loss.

Candidate B — fixed aggregate gradient:

- Evaluate all eight gradients at a common checkpoint.
- Arithmetic-average them once per cycle.
- One Adam update from the aggregate.
- Maximum 2 optimizer attempts, with eight gradient evaluations per attempt.
- Match Candidate A's effective displacement per comparison, not raw D norm.

Candidate C — conflict-aware aggregate:

- Evaluate the same eight gradients at one common checkpoint.
- Apply deterministic fixed-order PCGrad.
- Aggregate projected gradients and apply one Adam update.
- Maximum 2 optimizer attempts, with eight gradient evaluations per attempt.
- Match Candidate B's effective displacement.

Candidate D — norm-balanced diagnostic:

- Evaluate all eight gradients.
- Normalize each by its FP32 norm with a fixed epsilon.
- Average and measure only unless separately authorized for learning.
- It is a diagnostic control for gradient-norm imbalance, not an automatically approved training method.

Fairness rules:

- Same starting checkpoint.
- Same training orientation order and manifest.
- Same maximum gradient-evaluation budget per comparison where possible.
- Same effective displacement target.
- No development-based tuning.
- No candidate is accepted based on a single favorable orientation.

Suggested maximum resource envelope for a future comparison:

- 16 optimizer attempts maximum for Candidate A.
- 2 optimizer attempts maximum for B and C.
- 16 total aggregate cycles across all candidates, subject to the existing combined ledger allowance.
- Mandatory reserve: at least 300 seconds for monitored evaluation.
- Candidate execution requires a new owner authorization and combined optimizer-accounting check.

These are proposed limits, not authorization to execute.

## Training acceptance criteria

The existing pair-level criteria remain unchanged:

- At least 3 of 4 complete factual pair reversals on the training partition.
- Positive learned margin for both orientations of a counted pair.
- No ties counted as correct.
- Complete causal continuation scoring.
- Frozen control and margin requirements.
- No parameter selection using exposed development results.

The exposed independent-development partition is diagnostic only and is not confirmation evidence for a revised method.

## New prospective confirmation design

Before a corrective learner is approved, create a new frozen confirmation partition with at least four factual pairs and two orientations each. It must have:

- Distinct entities and associations from all training and exposed development rows.
- Historical training-exposure audit.
- Ordinary-text competence qualification.
- Canonical individual feature encoding and frozen feature hashes.
- Frozen contextual candidate-token IDs.
- Correct causal prediction positions and maximum sequence-length checks.
- Evidence-free latent prefixes.
- No overlap with the protected holdout.
- No learned-outcome-based row selection.
- A frozen denominator and acceptance rule declared before any corrective learning.

The current exposed development set must not be reused as fresh confirmation for a method selected after observing its result.

## Prospective engineering gates

Before any charged corrective optimizer execution, the parent supervisor must verify:

- Atomic candidate checkpoint promotion.
- Actual single-use authorization consumption.
- Durable transaction recovery after interruption.
- Independent candidate validation in a separate process.
- Combined optimizer-attempt accounting, not a second ledger.
- Mandatory evaluation reserve enforcement.
- Immutable decoder, projection, basis, manifest, and protocol identity checks.
- Monitored scientific subprocess execution with RSS/CPU/thread/deadline receipts.
- Explicit distinction between gradient evaluation and optimizer update.

The prior retrospective certification does not satisfy these prospective gates by itself.

## Regression evidence

The model-independent gradient module and tests were added in this mission. The targeted suite, including the new gradient-method tests, must pass before publication. The existing Stage B regression tests remain required.

## Owner decision boundary

This mission stops here. No corrective learning was executed. Owner approval is required to:

1. Authorize the minimum supervised raw-gradient recomputation.
2. Freeze one candidate comparison protocol.
3. Approve a new confirmation partition.
4. Allocate the combined optimizer and evaluation budget.
5. Permit any future charged optimizer attempt.

The original eight-update failure remains the immutable scientific baseline.
