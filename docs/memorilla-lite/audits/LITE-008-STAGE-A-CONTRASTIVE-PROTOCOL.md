# Stage A contrastive protocol — prospective v1

Newport River Company · December 9, 2026 · baseline d006d0afdc43323db5c7575a1adbcc12ef6d8580

Original G3 remains FAIL and closed. New namespace: contrastive-v1. No historical checkpoint, Adam state, trajectory or receipt may be overwritten. Decoder, encoder, projection and original dataset isolation remain unchanged. No new dependencies or downloads.

## Objective and scientific gate

Complete causal scores for [5681,4461] (bright blue) and [5681,2654] (bright green), using the unchanged official chat-template query: What color is the boat named Arven? No factual text in latent prompt. One native Instruct EOS-initialized 576-dimensional memory slot; complete sequence <=64 tokens.

L = softplus(-margin); gradient = -sigmoid(-margin) * (g_correct - g_incorrect). Historical L_old = -s_correct + 0.5*L is secondary, never the step acceptance criterion.

Before learning: synthetic composition tests; independent conventional FP32 autograd versus sequential candidate gradients at depth 2 for both orientations; targeted full-depth native-EOS directional finite differences. Reuse masks, contextual tokens, positional construction and established output-head implementation, without repeating G2.

Frozen tolerances: reduced-depth scalar loss/score absolute error <=2e-5; gradient relative L2 <=1e-3, cosine >=0.9999 and norm-ratio error <=1e-3. Full-depth centered FD epsilons 0.003 and 0.01; directions normalized factual-B contrastive gradient and deterministic normalized Gaussian seed 17. Both directions, epsilons and orientations must pass: derivative absolute error <=1e-4 OR relative error <=0.05, with sign agreement where analytic magnitude >1e-4. All gradients finite/nonzero. No retrospective tolerance relaxation.

Shared-token decomposition at native EOS and the final historical B checkpoint: independently score/differentiate first token, second token and complete continuation for both candidates, retaining complete 2-token teacher-forced sequences. Cancellation checks: first-token score difference <=2e-5 and gradient relative L2 <=1e-3 (absolute <=1e-6 for zero reference); token-sum score error <=2e-5 and gradient relative L2 <=1e-3. Report norms, pairwise dot/cosine measurements and slopes along normalized old/new descent directions. These diagnostics test the shared-likelihood hypothesis rather than assume it.

## Optimizer and acceptance

Fresh native EOS embedding, no Adam and no reuse of historical B initialization. Deterministic normalized negative contrastive gradient. Fixed trial displacement ladder: 0.12, 0.06, 0.03, 0.015, 0.0075, 0.003. Cumulative L2 distance from native EOS <=3.36, not relaxed. Evaluate forward-only, in order; accept first finite resource-compliant candidate with correct margin >= prior margin +0.0001. All tried/rejected steps retained. A missing acceptable step terminates this search; no identical repeated search. A bounded local derivative diagnostic may investigate a failure but may not change objective, ladder or bound.

B first: <=24 charged attempts; success requires margin >=0.1 and complete correct probability >= its initial native EOS probability. Then independent A: <=8 attempts; margin >=0.1, improvement >=0.1 over native A margin, and correct probability >= baseline. Relative-only success is not functional acceptance. New combined <=32; mission cap160, original17 retained; Stage B64 and incremental32 remain conditional. Unused old A allocation is not reassigned.

## Execution, accounting and persistence

Use the existing qualified absolute LITE-008D-R4 Python, R3 diagnostic sampler and supervisor: scheduler migration permitted; rolling10s CPU<=1.05; <=2 OS threads; numerical intra/inter-op1, OMP/MKL/OpenBLAS1; autograd multithreading disabled; one scientific subprocess, batch1, slot1; scientific RSS1GiB; reserve512MiB; soft240/hard300 seconds. Production256MiB remains unqualified. Shared mission wall-time ceiling10800; actual/reserved ledgers are authoritative. Each work unit reserves300 before launch; failures remain charged. All trial intervals are nested in their parent work-unit ledger and charged within its actual elapsed time, never double-counted. Interrupted units retain reservations.

Children write provisional payloads only. A successful parent resource receipt plus validated scientific acceptance and checkpoint hash is required for atomic accepted-pointer publication. Separate per-direction metadata; immutable per-attempt candidate files; next process verifies the accepted hash and exact preceding objective/scores/margin. No learning before qualification receipts pass. No protected holdout access.

## Conditional continuation

New functional acceptance never changes original Stage A FAIL. Success permits G4 only: qualify the contrastive objective at projected operating points and actual compact residual gradients before Stage B learning. Fixed training-only Q, rank<=8, immutable W, zero D, nonzero complete injected memory; only D learns. All later gates remain contingent on their original criteria. Stop at failed qualification, exhausted schedule, bounded failed search, resource boundary, or integrity/isolation failure. No successive objective changes are authorized.
