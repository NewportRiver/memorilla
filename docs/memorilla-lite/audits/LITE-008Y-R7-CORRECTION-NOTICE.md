# LITE-008Y correction notice for R7 controls

R7 historical result files are unchanged. LITE-008Y corrects the protocol for future evaluation only.

1. Unrelated evidence changes the evidence entity while keeping the queried entity fixed.
2. Counterfactual expected labels follow the value actually supplied by the evidence.
3. Fixed A/B candidate orientation is retained across both factual directions.
4. Identical prompts are not counted as independent observations; evaluation is content-bound by manifest identity and direction.
5. Generation scoring examines only the generated continuation, normalizes lexical output, requires the first answer token to match the expected value, and rejects contradictory markers. It does not accept a target word appearing elsewhere.

No R7 results were rewritten retrospectively.
