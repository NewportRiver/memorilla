# LITE-008X-R7 alternative decoder assessment

Local inventory checked before execution:

- ~/.cache/memorilla-lite/LITE-008D-R3/model is present.
- No local HuggingFaceTB/SmolLM2-135M-Instruct model was found.
- No local HuggingFaceTB/SmolLM2-360M-Instruct model was found.
- No model download or dependency installation was attempted.

Preferred candidates remain HuggingFaceTB/SmolLM2-135M-Instruct and then HuggingFaceTB/SmolLM2-360M-Instruct. Exact revision, license, parameter count, hidden dimensions, tokenizer/chat-template behavior and storage/RSS figures cannot be truthfully reported without a local inventory or owner-approved acquisition. They must not be inferred from the base decoder.

The existing base decoder has local Transformers compatibility and supports external `inputs_embeds` injection. An instruction-tuned replacement would require independent verification of tokenizer, chat template, hidden dimension, embedding geometry, memory-slot semantics, RSS and projection compatibility. Identical dimensions would not establish semantic compatibility.

Recommendation: prepare a narrowly scoped owner-approved acquisition request for the preferred 135M instruct candidate; do not download it in R7.
