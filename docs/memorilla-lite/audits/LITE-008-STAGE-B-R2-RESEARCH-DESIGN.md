# LITE-008 Stage B R2 Research Design

Status: design only. No architecture implementation, decoder execution, optimizer update, or new scientific resource consumption is authorized by this document.

## Architectural review

The upstream Stanford Memorilla design uses a frozen document encoder and frozen decoder, learned query-conditioned memory slots, collection-wide cross-attention, residual normalization and feed-forward refinement, fixed latent-token output, retrieval initialization, and a language-model answer-generation objective. The upstream README describes 16 decoder-facing memory tokens, Qwen3-8B/Qwen3-Embedding-4B scale, GPU-oriented multi-stage training, and reconstruction/answer-generation stages.

Memorilla-Lite is an Android adaptation, not an upstream reproduction. The documented lite architecture uses 384-D frozen inputs, 8 slots, 128-D latent width, 4 heads, one cross-attention block, 256-D FFN, 384-D output, and 429,312 parameters. R1 used a separate one-slot external latent pathway and optimized only a compact external residual/scoring path against a contrastive decoder objective. It did not reproduce the full query-conditioned multi-slot memory module, retrieval initialization, decoder-side answer-generation training, or the upstream training data and scale.

Differences relevant to R1:

- Query conditioning: upstream memory slots are explicitly conditioned through a query path; the R1 one-slot external feature path is effectively a fixed projected feature injection and does not establish learned query-conditioned slot formation.
- Memory-slot count: upstream default is 16 decoder-facing tokens; lite associative architecture has 8 slots; R1 used one external slot.
- Cross-attention: upstream uses collection-aware cross-attention and refinement; R1 bypassed that mechanism with a projected external feature.
- Nonlinearity and normalization: lite has one bounded attention/FFN refinement block; R1's trainable path did not train this stack.
- Reconstruction objectives: upstream includes staged reconstruction/alignment concepts; R1's contrastive objective is not reconstruction and does not ensure generative usefulness.
- Answer-generation objective: upstream trains/evaluates decoder behavior; R1 optimized a narrow contrastive factual pair objective.
- Data: upstream requires large-scale document/query and decoder training regimes; R1 used a tiny frozen eight-orientation development protocol.
- Capacity/efficiency: lite deliberately reduces width, slots, heads and depth for Android; R1 further reduced the trainable interface to one external slot and a low-rank residual.

## Hypotheses

| Hypothesis | Classification | Evidence and limitation |
|---|---|---|
| A. Insufficient representation capacity | Supported contributor, not proven sole cause | One-slot/low-rank R1 updates produced some loss movement but failed pair/generalization thresholds. The experiment cannot separate capacity from objective and conditioning. |
| B. Insufficient query conditioning | Supported contributor | R1's external feature path does not reproduce learned query-conditioned memory formation. Existing lite architecture documentation identifies query conditioning as a central upstream mechanism, but no R1 ablation isolates it. |
| C. Single-token information bottleneck | Supported contributor | R1 uses one external latent slot while upstream uses fixed multi-token memory. The 1/4 training and 0/4 confirmation result is consistent with a bottleneck, not proof of it. |
| D. Low-rank feature geometry | Unresolved / plausible | The selected residual is rank-limited and the frozen manifest records projected features, but no existing R1 artifact provides a complete singular-value/Gram analysis tied to reversal failures. |
| E. Contrastive objective misalignment with generation | Supported | R1 reduced contrastive loss while failing reliable factual reversals and confirmation. The objective does not directly optimize answer generation or calibrated causal probabilities. |
| F. Insufficient optimization exposure | Unresolved | R1 had bounded updates and displacement limits; the failure could reflect too little exposure, but more optimization is not justified without an independent protocol and cannot be inferred from this run. |
| G. Decoder sensitivity to injected memory positions | Unresolved | R1 demonstrates some causal score movement, but no controlled position/scale/ablation evidence proves that the decoder reads the injected representation robustly. |

No hypothesis is classified as a proven sole cause.

## Ranked R2 recommendation

1. First, run a no-decoder, synthetic and frozen-feature geometry qualification: compare rank, conditioning, pair separability and gradient alignment for one-slot versus multi-slot projections. This is cheapest and distinguishes D/C from decoder-specific explanations.
2. Next, authorize the smallest decoder-facing ablation: retain frozen decoder and projection, expand from one external slot to two or four independently addressable slots with the same total trainable parameter budget where possible. Add a query-conditioned linear gate, not a full new attention stack. This distinguishes B/C from pure optimization failure while preserving Android feasibility.
3. Add a prospective decoder objective only after the representation ablation is qualified: combine pairwise contrastive loss with a bounded causal answer-generation loss. This tests E and prevents selecting on contrastive loss alone.
4. Only then consider restoring a lite cross-attention/FFN refinement block. Full upstream reproduction is not minimal and is incompatible with the current Android resource envelope without a new qualification mission.

| Option | Scientific value | Memory/CPU cost | Trainable parameters | Android compatibility |
|---|---|---:|---:|---|
| Geometry-only analysis | separates feature-rank hypotheses | minimal | 0 | highest |
| 2–4 slot + query gate | tests B/C with small change | low-to-moderate | low | good, requires qualification |
| Contrastive + causal objective | tests E | high due decoder backward | existing plus objective overhead | uncertain |
| Full lite attention/FFN training | tests B/C/G broadly | high | up to 27 tensor groups | poor without new resource authorization |
| Upstream 16-token architecture | broadest fidelity | prohibited by current envelope | substantially larger | incompatible for now |

## Prospective R2 acceptance criteria

- Freeze a new architecture, protocol, starting checkpoint, train/confirmation manifests and resource ledger before execution.
- Do not reuse the exposed R1 confirmation partition as independent confirmation; require a newly owner-approved disjoint partition or explicitly classify results as development-only.
- Use at least four factual pairs with both orientations, and require at least 3/4 complete reversals on training and the new confirmation partition.
- Require positive margins in both orientations, finite causal probabilities, no protected-holdout access, and immutable checkpoint hashing.
- Compare against zero-D, original Stage B, R1 final, and the new architecture from the same frozen start where the design claims a common-point comparison.
- Log per-orientation correct/incorrect scores, probabilities, losses, margins, pair outcomes, gradient identity, predecessor/candidate hashes, actual displacement, measured receipt, and exactly-once settlement.
- Pre-register an objective-alignment test: contrastive improvement alone is insufficient; the candidate must improve the causal answer criterion without violating per-orientation degradation limits.
- Keep the qualified parent controller, receipt validator, ledger, and recovery infrastructure unchanged unless a separately reviewed engineering correction is required.

## Uncertainties and stop conditions

The current artifacts cannot prove whether the dominant failure is capacity, query conditioning, low-rank geometry, decoder position sensitivity, or objective mismatch. They also do not provide a valid zero-D numerical table in the final R1 evidence bundle. No additional optimization should begin from this review. Owner approval is required for any R2 architecture, new confirmation partition, resource allocation, or decoder execution.
