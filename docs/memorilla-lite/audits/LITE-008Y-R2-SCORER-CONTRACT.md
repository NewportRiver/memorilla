# LITE-008Y-R2 scorer contract

The primary semantic outcome is `semantic_answer_correct`, not formatting compliance.

Strict format accepts exactly the expected value after lowercase/punctuation normalization. Semantic factual correctness accepts either that value or a complete sentence containing the fixed queried entity, the declared relation, and the expected value. Wrong entities, wrong relations, contradictions, abstentions, and incomplete sentences fail. Target-word occurrence alone never passes.

The first-word diagnostic is retained separately as `first_word_value_correct` where applicable. Full candidate preference uses the sum of causal log-probabilities over the complete candidate continuation at the official assistant-message boundary. Length-normalized scores are secondary only.

Generation conditions that were not executed are `NOT_EXECUTED`, never incorrect.
