# Memorilla-Lite Stage B Failure Analysis

Date: 2026-12-17
Baseline: `61c68c7c61f4ce9b00997ae97fb57132c029e366`

## Decision preserved

The original Stage B result remains immutable:

- Accepted optimizer updates: 8.
- Charged attempts: 12.
- Training complete reversals: 1/4.
- Independent-development complete reversals: 0/4.
- Decision: `FAIL_SCIENTIFIC_ACCEPTANCE`.
- No additional optimizer update was executed during this investigation.

Authoritative checkpoint:
`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-authoritative.pt`

Verified SHA-256:
`9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`

The evaluation artifact is:
`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-evaluation-parent.json`

## Existing evaluation measurements

Each row reports baseline margin (zero D), learned margin, change, baseline loss, learned loss, absolute correct-continuation probability, and preference. A positive margin is a correct preference; a negative margin is incorrect. No ties were counted as correct. In every pair, orientation A's correct continuation was the first answer and orientation B's correct continuation was the second answer: train_00 `bronze`/`marble`, train_01 `Helsinki`/`Nairobi`, train_02 `sculptor`/`pilot`, train_03 `Meridian`/`Northstar`, dev_00 `crimson`/`golden`, dev_01 `singer`/`farmer`, dev_02 `Kyoto`/`Quito`, and dev_03 `copper`/`silver`. The corresponding incorrect continuation is the other member of each pair.

| Record | Partition | Orientation | Baseline margin | Learned margin | Change | Baseline loss | Learned loss | P(correct) | Preference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stageb_train_00 | training | A | -0.8340 | -0.6006 | +0.2334 | 1.1947 | 1.0379 | 1.77e-9 | incorrect |
| stageb_train_00 | training | B | +1.5256 | +1.4027 | -0.1229 | 0.1968 | 0.2199 | 5.36e-9 | correct |
| stageb_train_01 | training | A | -0.0964 | +0.0079 | +0.1044 | 0.7425 | 0.6892 | 9.52e-10 | correct |
| stageb_train_01 | training | B | +0.1473 | +0.4426 | +0.2953 | 0.6222 | 0.4962 | 1.45e-9 | correct |
| stageb_train_02 | training | A | -2.2702 | -2.3310 | -0.0608 | 2.3685 | 2.4238 | 1.62e-10 | incorrect |
| stageb_train_02 | training | B | +2.0012 | +1.8393 | -0.1619 | 0.1268 | 0.1475 | 1.26e-9 | correct |
| stageb_train_03 | training | A | +2.5302 | +2.7842 | +0.2540 | 0.0766 | 0.0599 | 1.27e-10 | correct |
| stageb_train_03 | training | B | -2.8447 | -2.7576 | +0.0871 | 2.9012 | 2.8191 | 4.44e-12 | incorrect |
| stageb_dev_00 | independent development | A | -4.1476 | -4.4285 | -0.2808 | 4.1633 | 4.4404 | 7.42e-10 | incorrect |
| stageb_dev_00 | independent development | B | +3.6961 | +4.0066 | +0.3105 | 0.0245 | 0.0180 | 3.92e-8 | correct |
| stageb_dev_01 | independent development | A | +1.8402 | +1.6458 | -0.1944 | 0.1474 | 0.1764 | 6.26e-10 | correct |
| stageb_dev_01 | independent development | B | -1.5881 | -1.5859 | +0.0022 | 1.7740 | 1.7722 | 1.35e-10 | incorrect |
| stageb_dev_02 | independent development | A | +4.5346 | +4.5186 | -0.0160 | 0.0107 | 0.0108 | 9.66e-11 | correct |
| stageb_dev_02 | independent development | B | -4.5653 | -4.5695 | -0.0042 | 4.5756 | 4.5798 | 1.03e-12 | incorrect |
| stageb_dev_03 | independent development | A | +2.5327 | +2.5709 | +0.0382 | 0.0764 | 0.0737 | 5.05e-10 | correct |
| stageb_dev_03 | independent development | B | -2.2700 | -2.1878 | +0.0822 | 2.3683 | 2.2941 | 6.10e-11 | incorrect |

Complete pair outcomes:

- Training: only `stageb_train_01` has both orientations correct. `1/4`.
- Independent development: no pair has both orientations correct. `0/4`.
- Learned D improved 9/16 orientation margins and degraded 7/16.
- The largest clearly harmful training changes were `train_00:B` (-0.1229), `train_02:B` (-0.1619), and the still-wrong `train_02:A` (-0.0608).
- The largest development degradation was `dev_00:A` (-0.2808); `dev_01:A` also degraded (-0.1944).

## Checkpoint-chain certification

The eight accepted transactions were `stage-b-04`, `05`, `06`, `07`, `08`, `09`, `10`, and `12`. Their predecessor hashes formed a continuous chain:

1. Step 1 predecessor `GENESIS_ZERO_D`.
2. Steps 2–7 each referenced the immediately preceding accepted candidate hash.
3. Step 8 referenced the step-7 checkpoint hash.
4. Step 8 produced the authoritative hash above.

Rejected attempts `01`, `02`, `03`, and `11` had no candidate checkpoint and did not affect accepted optimizer state. Their resource receipts remain preserved. Rejections were caused by supervisor/telemetry failures, not scientific acceptance:

- Attempts 1–2: missing `process_cpu_seconds` in the initial supervisor invocation.
- Attempt 3: child import/runtime failure.
- Attempt 11: `RuntimeError('nonmonotonic CPU telemetry')`.

Accepted resource receipts all report `COMPLETED`; peak HWM was approximately 737–750 MB, below the 1 GiB scientific RSS ceiling. Final CPU core-equivalent receipts were approximately 0.95–0.97, below the 1.05 ceiling.

The machine-readable chain and geometry artifact is:
`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-feature-geometry-and-chain.json`

The accepted chain's maximum per-update effective displacement was `0.0162`; cumulative maximum displacement over the eight training features was `0.0841`. Both are far below the frozen protocol limits of 2.0 per update and 8.0 cumulative. D remained finite and the final checkpoint remained finite. The protocol checksum used by transactions was:
`8344a8ba3be87d62a1504bc80ae413226f4f3318029d039daa1e873ec529d951`.

## Optimization trajectory interpretation

The preserved worker receipts show that the immediate contrastive objective generally moved in the intended direction for the selected orientation, but this did not imply pair reversal. The final evaluation demonstrates the tradeoff directly:

- `train_01:A` crossed from -0.0964 to +0.0079.
- `train_01:B` improved substantially from +0.1473 to +0.4426.
- `train_03:A` improved from +2.5302 to +2.7842.
- `train_03:B` remained wrong despite a small loss reduction.
- `train_00` and `train_02` retained one wrong orientation each, with some degradation of already-correct orientations.

The update magnitudes were small in effective z-space. D norm increased through the chain, but the projected-memory displacement remained limited. This supports insufficient effective exposure/displacement as a contributor, but not as the sole demonstrated cause: several updates also moved already-correct orientations in the wrong direction.

## Projected feature geometry

The canonical training features have unit original norm. Projected norms for the eight training orientations were:

`[0.3618, 0.5434, 0.2465, 0.2384, 0.2081, 0.1000, 0.1717, 0.0911]`

Retained projected energy ratios were:

`[0.1309, 0.2953, 0.0608, 0.0568, 0.0433, 0.0100, 0.0295, 0.0083]`

Thus Q retains between 1.0% and 29.5% of the original feature energy for the training orientations. The projected training matrix has singular values:

`[0.6730, 0.3555, 0.1610, 0.1404, 0.0745, 0.0536, 0.0399, 0.0032]`

Numerical rank is 8, but the condition number is approximately `212.765`. There is no literal rank collapse, but the smallest singular direction is weak and the projected representation is poorly conditioned. The full cosine and Gram matrices are preserved in `stage-b-feature-geometry-and-chain.json`.

This supports inadequate projected feature separation/conditioning as a contributing cause. It does not prove that Q alone caused the failure.

## Gradient interference

A bounded common-checkpoint forward/backward diagnostic was executed at the final authoritative D without optimizer updates. Artifact:

`$HOME/.cache/memorilla-lite/standalone-mission/stage-b-gradient-analysis.json`

Parameter-gradient norms for the eight training orientations were:

`[0.4265, 0.2326, 0.7857, 0.2823, 1.1283, 0.0960, 0.0704, 0.7259]`

Among the 28 off-diagonal parameter-gradient cosine values:

- Minimum: `-0.4413`.
- Maximum: `+0.2152`.
- Negative pairs: `12/28`.
- Near-orthogonal pairs with absolute cosine below 0.1: `22/28`.

Aggregate-gradient cosine with the individual orientations was:

`[-0.0541, 0.2367, 0.5242, 0.0545, 0.7120, 0.2668, -0.0117, 0.4644]`

This is evidence of substantial gradient interference and weak alignment, including negative alignment for `train_00:A` and `train_03:A` relative to the aggregate at the final operating point. Because the diagnostic gradients were measured at one common final checkpoint, they are suitable for an interference matrix. They are not being mixed with gradients from different D checkpoints to claim historical causality.

## Evaluation-integrity analysis

The original parent evaluation receipt was generated by directly invoking `evaluate()` in the parent process rather than by the established monitored child subprocess. Therefore its scientific numerical result is preserved and valid as the recorded result, but its resource qualification is incomplete: it lacks a child supervisor resource receipt for RSS, CPU, thread count, and deadline enforcement.

The evaluator was corrected prospectively so future parent-controlled evaluation uses the existing monitored subprocess, 1 GiB RSS ceiling, 512 MiB memory reserve, two-thread ceiling, rolling CPU policy, and 240/300 second deadlines. The original failure decision was not changed or re-run for replacement evidence.

The original receipt did verify:

- Frozen latent manifest checksum.
- Frozen optimizer protocol checksum.
- Complete denominator of four training pairs and four independent-development pairs.
- Both orientations for every pair.
- No ties counted as correct.
- Checkpoint SHA unchanged before and after.
- D unchanged and optimizer state untouched.
- No protected holdout access.

## Hypothesis classification

| Hypothesis | Classification | Evidence |
|---|---|---|
| A. Insufficient optimization exposure | SUPPORTED CONTRIBUTOR | Eight updates produced max cumulative effective displacement only 0.0841; several margins remained wrong or near zero. Not sufficient as sole cause because some correct orientations degraded. |
| B. Destructive gradient interference | SUPPORTED CONTRIBUTOR | 12/28 common-point gradient cosine values were negative; aggregate alignment was negative for two orientations and near zero for another. |
| C. Inadequate projected feature separation | SUPPORTED CONTRIBUTOR | Retained energy was 1.0–29.5%; training projected condition number was ~212.8 with a smallest singular value of 0.0032. |
| D. Poor optimizer scaling or momentum | INCONCLUSIVE | D displacement was small, but preserved receipts do not isolate Adam moment effects from gradient geometry. No clipping evidence indicates a global clipping failure; further optimizer forensics would require preserved per-step moment tensors. |
| E. Insufficient representational capacity | INCONCLUSIVE | D has 4,608 parameters and the projected matrix has rank 8, so capacity is not disproven; the result does not separate capacity from conditioning/interference. |
| F. Missing query-conditioned memory transformation | INCONCLUSIVE | The architecture uses a feature-conditioned projected residual but no learned query-conditioned transformation. The experiment does not independently test that hypothesis. |
| G. Evaluation or implementation integrity defect | CONTRADICTED as the primary numerical cause; RESOURCE LIMITATION CONFIRMED | Checkpoint and read-only evaluator integrity passed, but the original evaluation lacked monitored subprocess resource qualification. That limitation does not explain the numerical failure. |
| H. Other demonstrated cause | NONE ESTABLISHED | No additional causal defect was demonstrated. |

## Smallest prospective corrective experiment

No corrective experiment was implemented or executed.

The smallest justified next experiment is a prospectively frozen, training-only comparison of balanced additional exposure versus gradient accumulation/interference mitigation while keeping the current architecture and Q unchanged. It must:

1. Preserve this eight-update checkpoint as an immutable baseline.
2. Freeze the optimizer/protocol and stopping rule before inspecting any independent-development results.
3. Use a new confirmation partition independent of the current development set; the current independent-development results cannot serve as fresh confirmation for a method selected using them.
4. Compare one minimal change at a time: first balanced repeated exposure or fixed micro-batch gradient accumulation, not both.
5. Retain the same complete-pair reversal, margin, probability, wrong-entity, and control criteria.
6. Require a separately authorized scientific budget and owner approval before execution.

The present evidence prioritizes addressing projected-feature conditioning and gradient interference analysis before proposing architecture expansion. It does not authorize changing Q, the objective, or the architecture.

## Resource accounting

At investigation start, the authoritative ledger reported approximately 4495.17 actual scientific seconds and 300 seconds reserved. No optimizer attempts were added. The investigation used bounded offline analysis plus one common-point gradient diagnostic. The original parent evaluation receipt consumed approximately 62.0 seconds and remains recorded; future evaluation now has monitored execution code.

No dependency installation, model download, GPU, cloud computation, or protected holdout access occurred.
