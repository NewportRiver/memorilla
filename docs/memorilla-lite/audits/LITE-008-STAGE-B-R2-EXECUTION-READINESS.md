# LITE-008 Stage B R2 Execution Readiness

Baseline: `1b0113c` (subsequent local corrections are included in the final commit). Status: READY FOR ONE CONSOLIDATED OWNER AUTHORIZATION, but **decoder execution and scientific training have not started**.

## Scope completed

The synthetic R2 architecture now has explicit common frozen base tensors `eos`, `W`, and `Q`; deterministic prospectively defined residual/gate initialization; fixed anti-collapse slot offsets; explicit query requirements for R2-C/D; exact 4,608 trainable parameters; and rank-allocation metadata represented by tensor shapes.

Equations:

- Base: `b(x) = eos + W x`, `u(x) = Q^T x`.
- R2-A: `z = b(x) + D u(x)`, `D ∈ R^(576×8)`.
- R2-B: `z_s = b(x) + D_s u_4(x) + o_s`, `s∈{1,2}`, `D_s ∈ R^(576×4)`, fixed `o_s` prevents deterministic slot collapse.
- R2-C: `z = b(x) + D u_6(x) + tanh(G Q^T q) ⊙ |Wx|`, `D∈R^(576×6)`, `G∈R^(576×2)`; query `q` is mandatory.
- R2-D: `z_s = b(x) + D_s u_2(x) + o_s + tanh(G_s Q^Tq) ⊙ |Wx|`, with two independent slots, `D_s,G_s∈R^(576×2)`; query `q` is mandatory.

All variants have `4,608` trainable scalars. Fixed slot offsets and frozen base tensors do not count toward the trainable budget. R2-A reproduces the R1 mathematical transformation exactly at zero residual. R1 final is historical evidence only and is not loaded as a common R2 starting checkpoint.

## Model-free qualification

Qualified command:

`$HOME/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python -m pytest -q --confcutdir=tests/lite tests/lite/test_lite008r2_architecture.py`

Result: **10 passed**.

Covered: dimensions, deterministic initialization, R1 equivalence, missing-query rejection, zero-centered gates, deterministic slot differentiation, slot-collapse detection, feature-subspace ranks, exact parameter budget, query/evidence separation, numerical stability, gradients for every variant, analytic/numerical gradient agreement, serialization, deterministic identities, frozen base immutability and independent candidate paths.

The existing isolated controller tests already cover authorization binding, durable receipts, exactly-once settlement and recovery. No R2 scientific transaction was launched in this phase.

Complete isolated suite result: `324 passed, 21 warnings, 18 subtests` in 32.12 s. The earlier affinity failure was transient. Direct reproduction returned `COMPLETED`, showed the expected affinity transition from `[0]` to the full parent mask, and the policy file subsequently passed `11/11`. No CPU-policy defect was found; the prior `323 passed/1 failed` result was an intermittent harness/environment observation, not a basis for weakening the policy.

## R1 evidence boundary

R1 displacement evidence remains provenance-inconsistent and is not used as verified R2 measurement. The 0.05 transaction predecessor contradicts the claimed sequential lineage; reused output paths prevent filename-based association; disputed candidate/gradient fields remain unavailable. The original R1 failure decision is preserved. R1's exposed confirmation partition remains development-only.

Every R2 transaction must use a unique immutable output path and persist architecture identity, initialization identity, attempt identity, predecessor hash, candidate hash, gradient artifact hash, independently calculated displacement, resource receipt and settlement identity before publication.

## Authoritative resource preflight

Live ledger values:

- Ceiling: `10,800 s`.
- Measured actual: `4,982.53643695201 s`.
- Conservative historical charge: `1,800 s`.
- Outstanding reservation: `300 s`.
- Raw available allowance: `3,717.46356304799 s`.
- Final-evaluation reserve: `600 s` preserved.
- No budget renewal or reset performed.

Existing restrictions remain unchanged: one scientific subprocess, maximum two OS threads, one intra-op/inter-op numerical thread, 1 GiB RSS ceiling, 512 MiB available-memory reserve, existing CPU policy, batch one, maximum 64 sequence positions, 240 s soft deadline and 300 s hard deadline.

The existing one-slot restriction is not silently relaxed. This document requests one consolidated owner authorization for a successor qualification that would explicitly include two-slot decoder-facing work.

## Proposed decoder-facing qualification cost

Before scientific updates, run four monitored zero-update qualifications, one per architecture, using the same frozen starting base and sequence-position manifest. Estimated allocation: four bounded receipts within the existing final-evaluation reserve and no optimizer charge. The exact measured cost is unknown until execution; no decoder-facing cost is claimed from model-free tests.

Each zero-update qualification must verify: frozen decoder parameters, causal positions, identical query/candidate tokenization, attention masks, explicit memory-slot positions, finite forward outputs, correct gradient propagation without optimizer mutation, RSS/CPU/thread/deadline compliance, and checkpoint immutability. Padding policy must be frozen and its semantic effect tested; padding is not assumed neutral.

Only after all four zero-update qualifications pass may owner-authorized common-base scientific updates begin. Each variant gets an independent candidate path from the same immutable R2 base. No variant may use another variant's promoted checkpoint.

## Prospective scientific protocol

- Variants: A, B, C, D as above.
- Same eight training orientations, batch order, contrastive objective, optimizer, exposure, displacement-selection/reduction rules and resource limits.
- New confirmation manifest with frozen membership and exclusion of every R1 exposed-confirmation identifier. Protected holdout remains inaccessible.
- Match effective displacement as closely as mathematically possible; report actual independent displacement, not target alone.
- Preserve all candidates, rejected receipts and settlement identities.
- Scientific acceptance remains at least `3/4` complete factual reversals, with positive margins in both orientations of every successful pair.
- Report relative loss/margin/probability improvements separately from acceptance.
- A single bounded update is an architectural screening experiment, not proof of ultimate capacity or generalization.
- Causal answer-objective changes are excluded from this representation ablation and require a separate protocol.

## Consolidated owner authorization requested

Authorize only the following bounded next phase: four monitored zero-update decoder qualifications, followed—only if all four pass—by the pre-registered common-base R2 representation ablation using the existing ledger, existing Android restrictions, no holdout access, the new confirmation manifest subject to separate review, and no budget renewal. This readiness document does not itself authorize execution.

## Execution blocker discovered after readiness

The repository does not contain an R2 decoder-facing executor or transaction-bound four-variant ablation harness. Existing decoder scripts are historical one-slot qualifications and do not implement the required A/B/C/D architectures, explicit query provenance, two-slot insertion-position control, common-base initialization, per-slot displacement, unique transaction artifacts, or exactly-once R2 settlement. Launching one of those scripts would violate the frozen protocol. Therefore no decoder qualification or scientific screening was run, no scientific budget was charged, and no result artifacts are claimed. The next permissible engineering action is to implement and model-free-test that bounded executor before any decoder process starts.

Stop boundary: no decoder execution or scientific training was performed while producing this artifact.
