# LITE-008Z compact adaptation contract

Proposed but not executed: z = EOS_base + W*x + D^T(Q)*x. W is immutable; Q would be derived only from authorized training features; D would be the only trainable 576-by-r residual, initialized to zero, with r capped at eight. No bias, second slot, query-conditioned component, decoder update, encoder update, or projection update is authorized.

The contract remains UNQUALIFIED because the full-depth gradient gate produced NaN gradients before optimizer execution.
