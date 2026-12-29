# LITE-008 Stage B R2 Ablation Protocol

Status: prospective design only. Owner approval is required before decoder execution, optimizer updates or scientific resource reservation.

## Objective

Distinguish representation-capacity, slot-count and query-conditioning effects while keeping the frozen encoder, frozen decoder, base projection, contrastive objective and parent-controlled execution infrastructure fixed. The exposed R1 confirmation partition is development-only and must not be reused as independent confirmation.

## Matched variants

Use the model-free-qualified variants in `experiments/lite008r2_architecture.py`:

- A: one slot, no query gate; exact R1 control.
- B: two independently parameterized slots, no query gate.
- C: one slot with explicit query-conditioned gate.
- D: two independently parameterized slots with explicit query-conditioned gates.

Each has exactly 4,608 trainable scalars, but B–D allocate rank differently. Record the unavoidable difference: multi-slot variants emit two 576-D latent vectors, while A/C emit one. If decoder insertion requires a fixed number of positions, freeze a position-padding policy before execution and include the padding computation in all variants; do not compare variants with unequal unreported sequence positions.

## Frozen setup

- Same qualified decoder revision, projection, basis, optimizer protocol and R1 starting checkpoint for all variants.
- Same authoritative training records and orientation order.
- New confirmation partition with frozen membership, entity/relation disjointness review, exclusion of all R1 exposed-confirmation IDs, and a content-addressed manifest. Protected holdout remains inaccessible.
- Same initialization seed and same zero-state convention. Gates must have a fixed, prospective initialization; no post hoc tuning.
- Same parent reservation, authorization, receipt, checkpoint, displacement and settlement path.

## Optimization exposure

Use one fixed contrastive objective during the representation ablation: `softplus(-(score_correct-score_incorrect))`. Do not add a causal answer objective in this comparison. Match optimizer type, learning rate, clipping, number of gradient evaluations, batch order, deadlines, displacement cap and cumulative budget across variants. Each candidate starts from the same immutable R2 baseline for a common-point comparison; do not promote one variant into another variant's predecessor.

The proposed bounded allocation, subject to owner approval and ledger reconciliation, is:

- Four variants × one qualification attempt each.
- Eight training orientations per attempt.
- Maximum 32 individual gradient evaluations total.
- Maximum one scientific subprocess per attempt and existing Android limits unchanged.
- Preserve the 600-second final-evaluation reserve and the existing 2,400-second cumulative corrective-learning allocation; do not renew it.
- Stop immediately on receipt, provenance, displacement, or confirmation-partition integrity failure.

## Prospective acceptance

A candidate passes training representation qualification only if all existing R1 controls pass, the candidate has exactly eight finite orientation metrics, mean contrastive loss improves, no orientation exceeds the frozen degradation tolerance, and at least 3/4 complete factual pair reversals occur. A scientific successor passes only if a newly frozen confirmation partition independently reaches 3/4 complete reversals, with positive margins in both orientations of each successful pair. Contrastive improvement without causal/generalization evidence is insufficient.

Primary comparison is a matched common-point difference between A, B, C and D. Report paired deltas against A for loss, margin, pair completion, gradient norms, effective displacement and resource receipt. Do not use the R1 exposed confirmation outcomes for selection or confirmation.

## Causal objective follow-up

Only after the representation ablation is complete may a separate owner-approved experiment add a causal answer-generation term. That experiment must use a new protocol identity, new prospective acceptance criteria and a new confirmation partition. It must not be conflated with the representation comparison.

## Required evidence

For every variant persist: architecture identity, parameter count, initialization hash, predecessor hash, candidate hash, feature/projection/basis identities, gradient artifact identity, per-orientation scores/probabilities/losses/margins, pair outcomes, actual displacement, measured CPU/RSS/wall receipt, settlement identity, and checkpoint immutability hash. Preserve rejected candidates and all receipts.

## Stop boundary

This document is the stopping point for the current mission. No decoder execution, scientific training, fresh confirmation access, protected-holdout access, architecture promotion or resource reservation is authorized by this design artifact.
