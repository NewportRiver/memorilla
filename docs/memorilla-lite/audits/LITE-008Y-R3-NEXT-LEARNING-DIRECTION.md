# LITE-008Y-R3 next learning direction

The isolated forward-only screening does not meet the proposed fresh-pair threshold for either immutable projection condition:

- Condition A, EOS_base + W*x: 1/4 complete fresh-pair reversals.
- Condition B, EOS_instruct + W*x: 0/4 complete fresh-pair reversals.

R3 therefore does not establish isolated cross-decoder latent information transfer. The next narrowly bounded direction is decoder-specific functional supervision using the existing frozen Instruct decoder and a separately authorized objective, not another model acquisition. Before that experiment, preserve the successful prefix-slot/parity contract and expand only the minimum supervised calibration needed to determine whether the retained Base-trained projection is functionally mismatched to the Instruct decoder.

No unrestricted latent generation, optimizer update, projection fitting, or production integration is recommended from R3.
