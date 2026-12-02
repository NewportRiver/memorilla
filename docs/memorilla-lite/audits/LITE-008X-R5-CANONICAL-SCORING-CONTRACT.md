# LITE-008X-R5 canonical scoring contract

Authoritative R5 path: experiments/lite008x_r5.py under experiments/lite008x_r2_supervisor.py.

Runtime: absolute ~/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python; CPU-only; one thread; Transformers 4.57.6; PyTorch 2.11.0.

Model: local frozen SmolLM2 inventory from the qualified R4 model directory. Stored weights and hidden states execute in BF16; logits are converted to FP32 for candidate scoring and ranking.

Encoder: retained MiniLM ONNX encoder with one thread. Projection: immutable LITE-008W-R3 checkpoint, W [576,384] FP32 and z = EOS + W*x. External slot: position zero. Tokenization uses the qualified fast tokenizer, max total sequence length 32. Attention mask is the tokenizer attention mask and standard model positional behavior is used.

Candidate score: logits at the final input position, candidate margin A minus B, vocabulary rank from descending full-vocabulary logits, candidate NLL from logsumexp. Generation is unrestricted greedy continuation, max eight new tokens, with no constrained vocabulary.

Alternate comparisons must be separately named. R5's matched comparison only varies whether the external latent is prequantized before the model boundary; both paths converge to BF16 model input.
