# LITE-008Y GO/NOGO decision

Acquisition: PASS. The authorized HuggingFaceTB/SmolLM2-135M-Instruct revision was acquired and verified locally under the 350 MiB limit.

Runtime qualification: PASS. The frozen Instruct decoder loaded through the qualified Android runtime, executed native BF16 CPU inference, produced finite logits, repeated deterministic logits, used the official chat template and generated a bounded continuation. The smoke test generated the expected factual answer. This establishes runtime qualification, not benchmark acceptance.

Static compatibility: PASS for architecture and dimensions, not parameter equivalence. Base and Instruct share Llama architecture, 576 hidden dimensions, 30 layers, 9 attention heads, 3 KV heads, 49,152 vocabulary entries and 272 safetensors tensors. They differ in BOS/EOS identities and chat-template configuration. The Base decoder remains untouched.

Textual competence: the frozen eight-pair evaluation completed before the cumulative scientific budget boundary. Candidate preference passed at 8/8 complete reversals and 16/16 individual directions. Unrestricted generation failed at 0/8 complete reversals against the required 6/8 threshold. The four-pair calibration phase was explicitly incomplete at 1/4 because the cumulative Android scientific execution budget was reached; no prompt-selection claim is made. The failed generation gate is nevertheless decisive for stopping latent work.

Latent compatibility: DEFERRED by the explicit prerequisite. No external embedding injection, projection condition A/B, soft-prompt condition or latent control was executed after the textual generation gate failed.

Decision: Direction D for this candidate's generative objective. Preserve the instruction-tuned decoder as a qualified runtime artifact and preserve the Base decoder/projection as the mathematical research reference. Do not acquire another model and do not resume Base prompt optimization. A future owner-authorized decoder investigation may select a different instruction-tuned decoder; this milestone does not justify decoder-specific learning because the current candidate failed ordinary-text generation.

Historical provenance remains BLOCKED. Gates D/E/F are not claimed. Stop at owner review.
