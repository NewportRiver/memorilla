# LITE-008X-R2 supervisor root cause

Status: INVESTIGATED; Gate 1 qualification: PASS (synthetic engineering scope).

The R1 failure was caused by treating disappearance of `/proc/<pid>/status` telemetry as an unconditional execution failure. On Android/Linux a child can exit between the telemetry read and the next poll; `/proc` entries and fields such as `VmRSS` may then disappear even though the child has completed. The corrected supervisor first performs nonblocking exit observation with `waitid(..., WNOWAIT)`, classifies telemetry loss as teardown-only only after confirmed exit, and otherwise fails closed as `active_telemetry_loss`.

Lifecycle is explicit: PRECHECK -> RUNNING -> EXIT_DETECTED -> FINALIZING -> REAPED -> COMPLETED or FAILED/TERMINATED_RESOURCE_LIMIT. Cleanup kills the process group, performs wait4 reaping, retains the last valid periodic RSS/PSS/available-memory samples, and records wait4 `ru_maxrss` separately. Periodic sampling is not claimed to be continuous peak monitoring; kernel-maintained wait4 maximum RSS is recorded as an independent post-exit accounting value.

Qualification evidence is outside Git at `~/.cache/memorilla-lite/LITE-008X-R2-supervisor/`; the committed test suite exercises normal short/long runs, nonzero exit, hard timeout, simulated RSS violation, active telemetry loss, confirmed-exit disappearance, descendant cleanup, interrupted publication, and invalid preflight. The first test attempt exposed a fixture error that raised telemetry loss while the child was still active; the fixture was corrected to raise only after confirmed exit. No device-memory exhaustion was used.

Limitations: Android kernel support for PSS and process-group behavior is runtime-dependent; missing optional PSS is recorded, not inferred. This qualification does not prove scientific model execution or semantic validity.
