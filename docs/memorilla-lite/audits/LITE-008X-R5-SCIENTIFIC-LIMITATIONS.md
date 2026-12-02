# LITE-008X-R5 scientific limitations

R5 establishes a reproducible BF16 native scoring and generation path, not historical W-R4 reproduction. A full layerwise FP32 forward parity run and selected intermediate-state comparison were not executed in this bounded run.

Candidate preference, target rank, target probability, greedy next-token correctness and generated continuation are distinct metrics. The bounded generated examples produced formatting/content continuations rather than a semantic acceptance result.

The recovered soft prompt is available and loads with restricted weights-only deserialization, but its file digest differs from the hexadecimal filename identity; no owner-prescribed expected file digest was supplied, so it was not silently treated as historically identical.

Relational and prompt-format results are calibration diagnostics. The sample is small, historical provenance is blocked, protected holdout data was not accessed, and no Gates D/E/F claim is made.
