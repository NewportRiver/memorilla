# LITE-008Y-R3 corrective source audit

R2 limitations preserved unchanged in R2 artifacts:

- R2 decoder prompts contained factual evidence, so latent and textual channels were confounded.
- R2 overwrote the final assistant-boundary embedding instead of reserving a dedicated memory position.
- R2 random controls varied between factual directions.
- R2 candidate scoring reported only first-token scores.
- R2 unrelated-evidence construction mutated the queried entity.
- R2 native-token versus equivalent-embedding parity was not qualified.

R3 corrections:

- Factual evidence is encoded only by MiniLM; decoder prompts contain the fixed chat template, query, and instruction only.
- A dedicated prefix memory position is prepended before the complete official chat sequence.
- Query token IDs, decoded prompts, attention masks, and position IDs are recorded.
- Random, EOS, zero, and soft-prompt controls are constructed once per case and reused across both factual directions.
- Candidate scoring evaluates complete causal continuations and reports length-normalized scores separately.
- Wrong-entity evidence uses an independently assigned entity while the query entity remains unchanged.
- Native EOS-token and equivalent injected EOS-embedding logits are compared before semantic rows are accepted.

R3 remains forward-only. No model or projection was modified, no fitting occurred, and no broad cross-decoder transfer claim is authorized.
