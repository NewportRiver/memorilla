# LITE-008Z-R2 finite-difference decision

Status: CONDITIONAL / NOT QUALIFIED FOR LEARNING

The complete two-token causal continuation objective was evaluated at batch size one for native Instruct EOS and immutable projected-memory conditions. All four tested operating points had finite analytic memory gradients and all eight directional comparisons per condition had sign agreement.

Native Instruct EOS showed a stable local finite-difference region in this run:
- native_A maximum relative directional error: 0.0632
- native_B maximum relative directional error: 0.0547

Projected-memory conditions were directionally consistent but not within the provisional 10% relative-error criterion for every direction:
- projected_A maximum relative directional error: 0.8529
- projected_B maximum relative directional error: 0.5288

The run exceeded the scientific RSS ceiling: measured peak RSS was 1,310,781,440 bytes, above the 1 GiB limit. Therefore this result is diagnostic evidence only and is not a qualified full-depth operating point. No optimizer updates were performed.

Decision: retain Stage A and Stage B as NO-GO. Do not interpret finite gradients or sign agreement as sufficient qualification. Any follow-up must first reduce diagnostic memory within the approved ceiling and establish reproducible full-depth numerical agreement for the intended projected-memory operating point.
