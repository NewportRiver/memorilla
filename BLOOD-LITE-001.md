# BLOOD-LITE-001 — IN_PROGRESS
NewportRiver/memorilla feature/memorilla-lite-blood from eadc247. No Blood-specific continuation found in that branch at baseline. Read this file first, inspect git status and resume first open item. Preserve user edits. No decoder runs, scientific data, optimizer updates, confirmation, holdout or ledger changes without separate applicable authorization. Synthetic engineering only. No merge or force push.

- [x] Bootstrap Blood on Android and compile native FP32 projected feature and residual gradient kernels; compare every element with experiments/lite_stage_b_worker.py, include invalid inputs.
- [x] Port remaining latent forward, gates, gradients, numerics and tensor validation with reference tests.
- [ ] Port tokenizer, encoder, retrieval, persistence, checkpoint integrity and recovery. Test process restart, corruption and concurrency.
  - ACTIVE: exact MiniLM tokenizer identified as uncased BERT BasicTokenizer + WordPiece from `lite/encoder/tokenizer.py`; authoritative vocab SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`. Frozen fixtures for 10 ordinary, Unicode, punctuation, numeric, empty, whitespace, long, special-token and unknown-word cases are in `native/tokenizer_fixtures.json`. Native tokenizer implementation and exact parity tests remain incomplete.
  - ACTIVE: local Android Termux ONNX Runtime is available at `/data/data/com.termux/files/usr/lib/libonnxruntime.so` (19,809,824 bytes), headers under `/data/data/com.termux/files/usr/include/onnxruntime`, pkg-config `-lonnxruntime`. The pinned MiniLM artifact is `model_qint8_arm64.onnx`, SHA-256 `4278337fd0ff3c68bfb1042cad8ab363e1d9fbc43dcb499fe91c871902474`. A native C API smoke executable compiled with Clang, loaded the model, and verified three inputs: `input_ids`, `attention_mask`, `token_type_ids`. Blood bindings and inference parity remain incomplete.
- [ ] Native CPU decoder and causal scoring; reference parity and provenance gates.
- [ ] Native latent learning and resource controller, receipts and exact settlement; separate authorized scientific validation.
- [ ] Audit complete Python feature coverage, standalone clean Android rebuild, full parity, runtime/RSS/storage measurements and independent acceptance. No prototype completion.

For each item compile, test, compare with Python and measure, diagnose failures before altering tests, update evidence and next command, commit and push verified changes. For missing language support inspect ~/blood compiler + std and follow AGENTS.md; minimal verified extension and regressions only on NewportRiver/blood compat/memorilla-lite-android. Continue through open items.

Next: implement latent_slot in native/latent.blood, compare against experiments/lite_stage_b_worker.py on synthetic data and rerun below. Seed v0.0.26 linux-arm64 SHA256 archive 5dfb7513c951b806aa32caf6c2bfedefd07e509571634624f5f27062ad219870. Extract blood, share and std-store together to ~/blood-seed. Termux clang 21.1.8 via BLOOD_CC. From repo root:

    sh native/bc.sh build latent --emit cdylib --target android-arm64 -o latent.so && PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 45 ~/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python native/parity.py

Android 30 AArch64 native shared library 52b64a15b3a85f85a70fa72609155c2dfe4c88343b166e63d4f8d6db3cb67d0c. First NaN test failed; corrected finite checks in Blood. Four seeds passed including short buffers and nonfinite cases. Max gradient abs error 1.669e-6 (rounded), combined ABI calls including Python wrappers 28437–31563 ns; peak 219160 KiB includes Torch oracle. Not standalone performance. Discard output on false; buffers must not alias.
