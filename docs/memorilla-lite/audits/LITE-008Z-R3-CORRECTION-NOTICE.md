# LITE-008Z R3 correction notice

LITE-008Y-R3 parity was an inputs_embeds-versus-inputs_embeds comparison, not native token-ID parity. Z adds the true `input_ids` path and records both execution modes.

The R3 candidate batching helper was not used for Z learning; Z requires sequential candidate execution with batch size one. Relationship-specific queries retain a fixed queried entity while counterfactual evidence changes only the factual value. Same-answer and opposite-answer controls are oriented against the fixed query and complete pair calculations reject zero-margin ties. Sequence lengths and model/tokenizer/projection identities are validated.

Previous R3 reports remain unchanged.
