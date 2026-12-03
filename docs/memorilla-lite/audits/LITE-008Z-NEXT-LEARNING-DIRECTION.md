# LITE-008Z next learning direction

Stage A and Stage B remain blocked. The bounded layer-depth diagnostic found finite layerwise VJPs through depth 8, an infinite gradient norm at depth 12, and NaN gradients from depth 16 through full depth 30 while all forward states remained finite.

Repair should begin with a numerical audit of the layerwise backward recurrence around layers 9-16: per-layer VJP norm/finite checks, accumulation dtype, RMSNorm backward behavior, and attention/MLP residual scaling. Preserve the existing frozen artifacts and do not apply gradient clipping to conceal non-finite values. Requalify full depth, native/injected parity, and finite differences before any optimizer update.
