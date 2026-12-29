# LITE-008 Stage B R2 Geometry Qualification

Baseline: `b59a26d`. Offline-only qualification; no decoder execution, optimizer update, or scientific training was performed.

## R1 provenance reconciliation

The original final decision remains unchanged: R1 scientific acceptance failed. The published summary was incomplete. Its three transaction entries were generated from the sequential temporary root and omitted the authoritative `0.01` transaction stored under `/data/data/com.termux/files/usr/tmp/memorilla-r1-ibi19uqq/tx/r1-1-ba106066a05e.json`.

Authoritative transaction identity shows:

- `0.01`: attempt `r1-1-ba106066a05e`, predecessor `9c7daa9c...004ba`, state `SETTLED`, receipt SHA-256 `b14cfd...622f2`, settlement `settlement-r1-1-ba106066a05e`.
- `0.05`: attempt `r1-1-3ae70ee50623`, predecessor `9c7daa9c...004ba`, state `SETTLED`, receipt SHA-256 `f62e984...323a`, settlement `settlement-r1-1-3ae70ee50623`.
- `0.10`: attempt `r1-1-7591d5ef5053`, predecessor `ffccb20...879`, state `SETTLED`, receipt SHA-256 `6c2a376...ea8e`, settlement `settlement-r1-1-7591d5ef5053`.
- `0.20`: attempt `r1-1-92803335ab1a`, predecessor `b171c9aa...b724`, state `REJECTED`, receipt SHA-256 `6156c28...4ff6`, settlement `settlement-r1-1-92803335ab1a`.

The `0.05` predecessor does not support the previously stated sequential lineage: it is the original R1 predecessor, not the promoted `0.01` candidate. Therefore the four records cannot be treated as a valid common-point comparison or as a fully verified sequential chain. The correct classification is **provenance-inconsistent R1 displacement evidence**. Candidate output paths were reused across temporary roots, and the available transaction records do not provide a trustworthy candidate SHA/gradient identity for every entry. Those missing associations remain unavailable; no filename-based reassociation was performed.

Earlier rejected/interrupted attempts remain preserved locally and are not substituted for the four requested candidates. The original scientific failure decision and protected-holdout boundary remain intact.

## Frozen feature geometry

The authoritative loader supplied eight training records with two orientations each. The full geometry artifact is `LITE-008-STAGE-B-R2-GEOMETRY.json`. It records singular values, rank, effective 99%-energy rank, condition number, Gram summaries, cosine extrema and pair distances for original 384-D features and projected rank-eight features.

Measured facts:

- Projection output is rank eight by construction.
- Mean projected/original squared-norm ratio: `0.0668984961`.
- Minimum ratio: `0.0082938643`; maximum: `0.2953331649`.
- Within-pair distances generally shrink after projection. Original distances range `0.50219–0.91076`; projected distances range `0.06992–0.28169`.
- These measurements establish substantial information compression and heterogeneous retention. They do not establish that the lost energy is task-discriminative or that decoder gradients behave similarly after an architectural change.
- Gradient evidence is limited to existing R1 artifacts. No new decoder gradient or architecture sensitivity claim is made here.

## R2 synthetic architecture

The reusable module is `experiments/lite008r2_architecture.py`; tests are in `tests/lite/test_lite008r2_architecture.py`. All four variants use frozen `eos ∈ R^576`, `W ∈ R^(576×384)`, `Q ∈ R^(384×8)` and trainable budget exactly `4,608` scalars.

R1/A control equation:

`u = Qᵀx`, `z = eos + Wx + D u`, with `D ∈ R^(576×8)`.

The variants allocate the same budget as follows:

- R2-A: one slot, no query gate, `D: 576×8 = 4,608`.
- R2-B: two slots, no query gate, `D₁,D₂: 2×(576×4) = 4,608`.
- R2-C: one slot with explicit query-conditioned gate, `D: 576×6` plus `G: 576×2 = 4,608`.
- R2-D: two slots with explicit query-conditioned gates, `D₁,D₂: 2×(576×2)` plus `G₁,G₂: 2×(576×2) = 4,608`.

R2-B and R2-D are not duplicated latent tokens: their slot parameter tensors are independently addressable and tests perturb them independently. R2-C/D gates depend on `q` through `Qᵀq`; R2-A exactly reproduces the R1 transformation at zero update.

## Regression results

Qualified command:

`$HOME/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python -m pytest -q --confcutdir=tests/lite tests/lite/test_lite008r2_architecture.py`

Result: **6 passed**.

Covered: dimensions, deterministic initialization, R1 control equivalence, independent slots, query/evidence dependence, finite outputs, exact parameter budget, analytic/numerical gradient agreement, serialization/restoration, and frozen-buffer immutability.

## Resource qualification boundary

Measured model-free test runtime: `2.13 s` for six tests on the qualified interpreter. This is not decoder-facing qualification.

Theoretical trainable storage at FP32 is `4,608×4 = 18,432 bytes` (`18 KiB`) for every variant. R2-B/D return two 576-D slots, adding one 576-D latent tensor relative to one-slot output: `2,304 bytes` FP32 per forward result, excluding framework overhead. Decoder sequence cost, decoder memory, causal latency and decoder gradient cost were not measured because decoder execution is prohibited. Any claim about those costs remains an estimate requiring a separate authorized qualification.

## Recommended next step

R2-D has the highest hypothesis-discrimination value, but R2-A should be the matched control and R2-B/R2-C should be run as isolated ablations before R2-D. No decoder-facing experiment should begin until the prospective protocol in `LITE-008-STAGE-B-R2-ABLATION-PROTOCOL.md` is owner-approved.
