# LITE-008Y chat-template contract

The Instruct tokenizer's official chat template is used through apply_chat_template(..., add_generation_prompt=True). No manual chat markers are appended. The model receives a single user message containing genuine evidence and a fixed query requesting only the value.

The runtime smoke prompt produced 50 input tokens plus an eight-token continuation allowance. The 32-token scientific limit was therefore insufficient because of official chat structure; the authorized 64-token exception was used. No input was silently truncated. The observed 50+8 bound is recorded in runtime telemetry.

Query-only controls omit the evidence sentence. Relevant and counterfactual controls preserve the queried entity and change only the evidence value. Unrelated controls change the evidence entity independently. Generated answers are normalized from the continuation only; an expected word in the input is never credited.
