# LITE-008Z-R1 source audit

Reviewed: `lite008z_gradient_gate.py`, `lite008z_layer_depth.py`, `lite008n/layerwise_reference.py`, and `lite008p/p_experiment.py`.

The failing Z path used a float32 external memory leaf, concatenated with float32 token embeddings, then rounded the complete sequence to BF16 for the frozen Instruct decoder. The earlier direct path therefore requires explicit boundary diagnostics; a zero/NaN result cannot be attributed to detach or cast without checking each tensor.

The layerwise reference copies frozen decoder layers to FP32, retains forward states, computes final answer loss through the frozen final RMSNorm and tied output head, then applies reverse VJPs layer by layer. The earlier Base pathway used EOS-scale initialization and a frozen decoder; that does not automatically qualify Instruct.

Verified Instruct configuration: hidden size 576, 30 layers, RMSNorm epsilon 1e-5, attention bias false, MLP bias false, BF16 stored weights. The memory occupies prefix position zero; the official Instruct chat sequence remains complete after it. The answer loss is teacher-forced and candidates are not supplied to the memory encoder or query.

The R1 diagnostic used one fixed relationship-specific query, batch size one, one slot, frozen parameters, no optimizer, and centered finite differences. Full continuation NLL is separately qualified for two-token candidates.
