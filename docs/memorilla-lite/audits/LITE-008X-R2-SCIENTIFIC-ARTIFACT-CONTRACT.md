# LITE-008X-R2 permanent experimental artifact contract v1

Every completed work unit binds experiment ID and protocol version, input/model inventories, dataset identity, execution configuration, resource authorization, output inventory, immutable raw observations, completion state and pre/post integrity evidence. See `experiments/lite008x_r2_artifacts.py`.

Canonical payload hashes cover deterministic sorted compact JSON excluding any self-hash. Serialized file hashes cover final bytes including newline. Neither is described as the other. Tensor hashes separately bind dtype, shape, orientation and little-endian contiguous bytes. Model inventories contain exact file lengths and streamed hashes, with current verification separate from historical custody.

Raw observations, summary, interpretation, correction notice and manifest are distinct files. Raw numerical artifacts reside outside Git in the experiment cache. Publication creates an exclusive `.incomplete` temporary, writes/fsyncs it, atomically links to a previously nonexistent final path, fsyncs the directory and reload-verifies bytes. Existing final files are never overwritten. Interrupted/failed attempts retain incomplete files and cannot be marked completed. No automatic cleanup of scientific artifacts.

A manifest may be published COMPLETED only after the supervisor has reaped the child successfully, all mandatory outputs exist and match hashes, and required pre/post identities match. A child-produced result alone does not certify monitoring success. The supervisor's authoritative final record must be linked by the closing manifest. Summary generation reads immutable raw inputs and writes a new summary path; the contract rejects missing/changed raw evidence. Future corrections append separate notices and never rewrite historical observations.

Engineering fixture completion is not scientific completion. Gate failure creates a BLOCKED or UNEXECUTED phase record rather than plausible numerical data. Newly executed textual scores must have an R2 identity and never be called recovered X observations. Crosswalks preserve conflicting source identities and state evidence for any legitimate reuse.
