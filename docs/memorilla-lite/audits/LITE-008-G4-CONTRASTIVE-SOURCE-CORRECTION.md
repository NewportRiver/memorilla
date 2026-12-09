# LITE-008 G4 Mathematical Correction Notice

Date: 2026-12-09
Baseline: 9d650236077df6fd66c0506062a348ab199d1f44

This notice preserves the original G4 FAIL artifacts and records a separately identified correction effort. The original G3 FAIL and contrastive Stage A PASS remain unchanged.

Corrections implemented:
- Removed historical NLL-gradient contamination from the G4 contrastive gradient; the authoritative Stage A contrastive gradient is now reused.
- Removed the obsolete 0.5 coefficient.
- Replaced historical training-row operating points with the exact Arven bright-blue and bright-green calibration evidence encoded by the frozen MiniLM encoder.
- Constructed the training-only Q basis from the declared first eight teacher-training rows, preserving rank and orthogonality checks.
- Added no-backward forward-only memory and parameter finite-difference paths.
- Added conventional reduced-depth autograd through an actual differentiable D parameter.
- Added independent full-depth JVP implementation using official PyTorch forward differentiation.
- Added regression coverage for the authoritative objective/gradient orientation and synthetic autograd equivalence.

Measured corrected evidence:
- Exact calibration encoding completed separately at 95,551,488-byte peak RSS.
- Corrected memory-space finite differences passed for both orientations at primary epsilon 0.003 and 0.01. Diagnostic scales are preserved in memory-fd.json.
- Conventional reduced-depth D autograd matched independently differentiated references exactly for both orientations: relative L2 0, cosine approximately 1, norm ratio 1.
- Full-depth parameter-space primary finite differences passed for both orientations using the qualified forward-only objective. Diagnostic epsilon 0.0003 observations are preserved without changing the primary gate.
- Full-depth independent JVP could not complete under the frozen 1 GiB RSS ceiling. Projected-A reached 1,119,834,112 sampled RSS bytes and was terminated by the supervisor. No scientific child survived and no optimizer update occurred.

Decision: G4 remains BLOCKED. The corrected objective, operating-point, memory-FD, parameter-autograd, and parameter-FD components are measured and preserved, but independent full-depth JVP acceptance is absent due to the authorized resource boundary. Shared Stage B learning is not launched. No new objective or architecture is introduced.
