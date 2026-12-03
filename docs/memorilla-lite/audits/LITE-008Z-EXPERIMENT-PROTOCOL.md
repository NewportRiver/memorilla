# LITE-008Z experiment protocol

Z was authorized for decoder-specific functional supervision with frozen SmolLM2-135M-Instruct, frozen MiniLM encoder, immutable Base-trained projection, one prefix memory slot, batch size one, CPU-only execution, and a maximum of 96 optimizer updates.

Execution order was: artifact verification; true input_ids versus inputs_embeds forward parity; corrected relationship-specific protocol; reduced-depth gradient qualification; full-depth directional gradient qualification; only then Stage A and Stage B learning.

The full-depth gate failed with non-finite gradients. Therefore Stage A and Stage B were not launched, no optimizer update was performed, and no latent result was assigned to dataset selection.
