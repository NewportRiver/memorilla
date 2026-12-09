# G4 decision — contrastive projected-memory qualification failed

Date: December 9, 2026 · baseline d006d0afdc43323db5c7575a1adbcc12ef6d8580

The new Stage A contrastive individual-memory functional demonstration passed, but G4 did not.

Two supervised full-depth projected operating-point runs were preserved:

- `cv1-g4-projected`: first implementation used the historical 0.5 coefficient in the new objective gradient. It failed finite differences and is retained as an implementation-failure receipt.
- `cv1-g4-projected-r2`: corrected the coefficient to the authorized `softplus(-margin)` gradient and reran once. It still failed the frozen finite-difference gate.

Corrected r2 measurements:

- projected A: analytic normalized-gradient derivative 6.087520; finite difference 0.097126 at epsilon 0.003 and 0.097334 at epsilon 0.01; relative errors about 0.984.
- projected B: analytic 10.551987; finite difference 1.163443 at epsilon 0.003 and 1.163912 at epsilon 0.01; relative errors about 0.890.
- All gradients were finite. Maximum corrected-rerun RSS was 705,294,336 bytes. Both runs completed within the resource supervisor's CPU/thread/deadline policy, but nonzero scientific results are not qualifying when the derivative gate fails.

The compact residual D-gradient was formed as `outer(g_memory, Q.T @ x)` with fixed rank-8 Q and zero D; no D optimizer update was performed. This parameterization therefore remains numerically unqualified. The existing historical projected-A failure remains unchanged; this result is a new contrastive-objective failure, not a replacement.

Stop conditions apply. Do not launch shared Stage B, G5–G9, or alter the objective/basis/finite-difference tolerances automatically. Preserve the successful Stage A contrastive checkpoints and all trial receipts. The mission is incomplete: original G3 remains FAIL; new contrastive Stage A passes as an individual calibration-pair demonstration; G4 is BLOCKED by this numerical failure; G10 remains PARTIAL, G11 PARTIAL and G12 unrun.
