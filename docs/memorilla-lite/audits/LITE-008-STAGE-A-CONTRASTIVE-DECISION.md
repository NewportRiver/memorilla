# Stage A contrastive decision

New contrastive functional gate: **PASS**. Original Stage A G3 remains **FAIL**, closed and unchanged. Mission incomplete.

## Measured outcome

New attempts: B 17/24, A 3/8; historical attempts 17 retained; overall 37/160.

- A: margin 3.073328018; baseline margin 2.746726990; correct probability 7.38541522188e-09, baseline 7.14932082601e-09; EOS displacement 0.343697118; functional acceptance True; checkpoint SHA-256 `46093547c8178a326b326c12ce472feb9a73a50bf6b8d13411922d07b88f12e7`.
- B: margin 0.139072418; baseline margin -2.746726990; correct probability 5.58391040875e-10, baseline 4.58539139398e-10; EOS displacement 1.009499413; functional acceptance True; checkpoint SHA-256 `ff1a8a754a44996b69837935d89668df42a5f81642bf877e0bb162b2f41af5b1`.

Relative preference is not unrestricted recall. Probability below native baseline fails functional acceptance even when margin is positive. No development generalization is established by this calibration pair.

## Gradient diagnosis

Shared-token cancellation and independent token-sum gradient checks passed at both measured operating points. All six synthetic cases, both reduced-depth independent autograd comparisons and all eight targeted native-EOS finite differences passed their prospectively frozen tolerances.
- native: old descent shared-token slope 2.675914419, factual-B margin slope 0.295809271; new descent margin slope 0.782290762.
- history: old descent shared-token slope 12.474015563, factual-B margin slope -5.941664652; new descent margin slope 7.437107166.

At native EOS, the old direction chiefly improves shared-token likelihood. At the historical final B point it locally harms B preference while reducing the old combined objective. These measured local slopes support the optimization hypothesis, not architecture incapability. Complete vectors remain in hashed raw gradient files outside Git.

## Resources and recovery

Cumulative scientific seconds 2992.884067889; retained reservation 300.0; remaining 7507.115932111. New observed peak RSS 743354368 bytes; maximum rolling CPU 0.000000000; minimum available memory 937283584 bytes. Production256MiB is not qualified.

Every trial is retained with timing and outcome. Resource receipts are authoritative; trial time is included, not double-counted. Each continued learning process verifies its accepted checkpoint hash and exact preceding scores/objectives/margin. No Adam state is reused. Historical A/B checkpoints remain byte-identical.

## Gates and limitations

- G1 PASS; original G2 PASS; original G3 FAIL (preserved).
- New contrastive individual-memory demonstration: PASS.
- G4 BLOCKED pending a successful functional gate and independent projected-gradient qualification; historical Projected-A failure unresolved.
- G5–G9 NOT RUN. G10 PARTIAL (individual-memory recovery only). G11 PARTIAL (status/integrity CLI only). G12 NOT RUN.

If functional acceptance failed or its schedule exhausted, stop here: no A/B allocation transfers, Stage B launch, successor objective, or extra attempts. If passed, proceed to independent G4 qualification before shared learning.

Source: experiments/lite_contrastive_worker.py, lite_contrastive_supervise.py, lite_contrastive_continue.py. Run with the retained qualified LITE-008D-R4 Python through the contrastive supervisor. Parent publication regressions: tests/lite/test_contrastive_parent.py. Raw numerical checkpoints, vectors and receipt logs remain under ~/.cache/memorilla-lite/standalone-mission/.
