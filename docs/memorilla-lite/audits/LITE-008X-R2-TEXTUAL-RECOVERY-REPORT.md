# LITE-008X-R2 textual recovery and provenance investigation

## Result
Original X per-observation textual results: **NOT RECOVERED in bounded authorized search**. No results were synthesized or rerun.
Old manifest: **OLD_MANIFEST_BYTES_NOT_RECOVERED**. Final W-R2 bytes SHA-256 `5f19e7a607d5107784672beb98cf863bfbe8a3f41afa3f611ea57a6fe654ef0f`. Cached feature source reference remains `378a3a8c8215deb3fcd73ad5fd11826ab543bb133afea2395a155b86508e1890` unchanged.

## Searches and exact evidence
- Searched 140 W/X scoped reachable/reflog Git blobs, each at most 2 MB. `git fsck --full --no-reflogs --unreachable` returned no unreachable objects. Git object IDs, hashes and paths are in MANIFEST-LINEAGE-AUDIT.json.
- Exact X textual result Git blob candidates: `[{"git_blob": "609e42c1125a3ff634f883d12c2ca96fd157c497", "path": "docs/memorilla-lite/audits/LITE-008X-TEXTUAL-COMPETENCE-RESULTS.json", "sha256": "062e79db9c05411fdea284be08b9768958008f78f16d87480a864ef970ac5eab", "bytes": 987, "has_rows": false, "keys": ["status", "by_group", "all_pairs", "eligible_total", "criterion", "optimizer_updates", "raw_source"]}]`.
- Current X textual report is an aggregate-only object, without rows. Its `raw_source` names itself, not a distinct recoverable raw file.
- Scoped W-R2/W-R3/X cache, workspace logs/tmp/temp, and filename-filtered Termux TMPDIR text search inventory is recorded in the audit. No general home, session database, protected holdout or SQLite search was performed.
- Four retained A/B/C/D X cache JSON files are latent evaluations, not original ordinary-text textual observations. Their existence does not recover missing textual margins, NLLs or per-row eligibility observations.
- 192 explicit serialization diagnostics were tested without importing or executing project experiment modules. A generated candidate is not called a recovered historical copy. Hash-match reconstruction: `null`.
- Exact Git bytes recovered are preserved outside Git in `/data/data/com.termux/files/home/.cache/memorilla-lite/LITE-008X-R2/provenance-evidence` with SHA-256 names and status. No historical artifact was overwritten.

## Ten-teacher crosswalk
All ten teacher metadata records are joined uniquely on `(case_id,target)` to cached features. Exact evidence, query, entity, partition and encoder metadata equality are tested independently of manifest hash equality. JSON feature values are encoded using Python stdlib IEEE little-endian float32 and checked against their recorded feature hashes; this verifies feature content, not historical encoder execution. Teacher `.pt` files and selected projection are streamed-hashed only, never loaded.
The source projection fitter joins features and teacher artifacts by case/target, not manifest identity. The retained training report records these keys. This is source/report association, not inspection of the embedded checkpoint payload. Different membership hashes are retained; legitimate content reuse is not rejected just because memberships differ. Without original manifest bytes, full historical membership transition remains unproven.

## Blockers and boundaries
No contemporaneous encoder execution receipt or complete historical decoder-weight binding is supplied by teacher metadata. Identical encoder metadata is not proof of an execution; tensor equality is not proof of textual source lineage. Missing raw textual observations cannot be reconstructed from group aggregates or latent evaluations. Fresh execution would be a new experiment and was not authorized here.
Historical hash checks unchanged: `True`. Zero model/encoder execution, tensor deserialization, optimizer/solver operations, package installs, holdout accesses or SQLite accesses. No commit.
