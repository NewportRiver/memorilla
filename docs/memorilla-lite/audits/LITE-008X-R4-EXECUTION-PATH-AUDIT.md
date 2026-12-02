# LITE-008X-R4 execution-path audit

Corrected:

- Projection file identity is checked before restricted deserialization.
- Retained feature-file identity is checked against the checkpoint identity.
- Teacher association lookup requires exactly one metadata match; zero and multiple matches fail closed.
- Immutable projection evaluation uses the restricted weights-only artifact path.
- Scientific receipts contain actual interpreter, command, artifact identity and numerical observations.
- Supervisor teardown distinguishes a disappearing process from active telemetry loss without pre-reaping the child.

The original R3 audit reports are preserved. No competing fitting or evaluation implementation was introduced.
