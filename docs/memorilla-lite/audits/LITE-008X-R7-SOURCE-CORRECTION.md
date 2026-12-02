# LITE-008X-R7 source correction notice

Baseline verified: 1c96ac30382032bf073fbbab1aaf42dcbd04720d.

R7 preserves all qualified R6 artifacts and reports. It corrects only the reviewed experimental defects:

- A single complete-prompt constructor now precedes tokenization; no automatic Question/Answer wrapping occurs.
- Both fixed formats contain actual ordinary-text evidence.
- Calibration and evaluation manifests use new, content-bound identities; prior W and R4/X calibration cases are not presented as fresh evidence.
- Query-only prompts contain no evidence and no latent slot.
- Candidate regression checks compare fixed token IDs directly rather than tautological expressions.
- Duplicate marker, overlength and non-single-token candidate conditions fail closed.
- The latent pilot is explicitly deferred because ordinary-text generation qualification failed.
- R7 does not repeat historical replay or R6 parity; prior results remain unchanged.

The only locally available decoder inventory remains the retained SmolLM2 base model. No alternative model was downloaded or modified.
