# LITE-008X-R5 execution source audit

Published source files:

- experiments/lite008x_r5.py
- experiments/lite008x_r4_decoder_qualification.py
- experiments/lite008x_r4_textual_calibration.py
- experiments/lite008x_r4_historical_replay.py
- experiments/lite008x_r2_supervisor.py

Exact source hashes are recorded in the companion raw source-audit JSON and were calculated before commit.

R4 pathway determination: BF16 model weights and BF16 hidden-state execution, with logits converted to FP32 for scoring. The R4 scripts did not use the layerwise FP32 reference implementation. R5 uses native BF16 forward execution and compares prequantized versus FP32 external latent input before the model's BF16 boundary.

The exact R5 command was an absolute qualified interpreter supervised by experiments/lite008x_r2_supervisor.py. Raw receipt: ~/.cache/memorilla-lite/LITE-008X-R5/supervised/result.json.

The R4 source scripts were recovered from the retained raw-cache locations and published without model or checkpoint files.
