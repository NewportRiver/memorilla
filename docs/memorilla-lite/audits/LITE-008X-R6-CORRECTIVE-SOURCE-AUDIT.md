# LITE-008X-R6 corrective source audit

Baseline verified: e148ba6c1e9fe88dfed88809cc2a21203c3a1433.
Authorized branch: feature/memorilla-lite-android.

Corrections implemented in experiments/lite008x_r6.py:

- Ordinary controls now include explicit relevant or counterfactual evidence bytes.
- Query-only, zero-slot and reserved-EOS controls are separate input modes.
- Reserved EOS position is inserted before `Question: ... Answer:` and no lexical query token is replaced in the canonical path.
- Complete prompts are constructed once; no duplicate answer suffix is appended.
- Full encoded input length is validated before execution and generation reserves eight continuation positions.
- Generated token count and EOS stopping are recorded from the actual continuation.
- The immutable projection is hash-checked before restricted deserialization.
- The ten feature associations are recovered from projection `teacher_keys`; missing or duplicate associations fail closed.
- The original layerwise FP32 reference and native BF16 path are both executed for the required four-condition comparison.

Published source SHA-256:

- `experiments/lite008x_r6.py`: `b89f7b6c99e750c74130f728840e641e478a48b1275ece958b3c234705d9f7c0`
- `experiments/lite008x_r5.py`: `299b869585390a6b3d4d2281e43af2e864c71f71e690c00bd4b51e5db000921b`
- `experiments/lite008x_r4_historical_replay.py`: `bc82966f09860e069a065352615417c74fa05171dac9c360e565568ca0d8a674`
- `experiments/lite008p/p_experiment.py`: `b509ca17b57ec0bb464c1851a521248aff431ec56487a4b2169eeb29e98dae49`
- `experiments/lite008x_r2_pt.py`: `2edbedb4db94edcb112180f354ac44ed6186f3896fd48cb652e16230a5b7d48b`
- `experiments/lite008x_r2_supervisor.py`: `8776ee01b77bc29592efe4a30f84ccfb81648531a8695c340857cd7268fbf41b`

The R4/R5 source defects remain preserved in their historical published files; R6 uses a single corrected evaluator and does not modify the learned projection or decoder parameters.
