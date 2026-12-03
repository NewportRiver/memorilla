# LITE-008Z next learning direction

Do not train Stage A or Stage B until the full-depth Instruct-compatible memory gradient is repaired and requalified. Investigate the NaN source in the FP32 layerwise VJP, with per-layer finite-state checks and a bounded layer-count binary search. Preserve the direct BF16 cast-boundary zero-gradient failure and the full-depth NaN result.
