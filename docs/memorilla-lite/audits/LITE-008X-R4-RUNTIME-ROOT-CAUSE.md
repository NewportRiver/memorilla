# LITE-008X-R4 runtime root cause

R3 reported ModuleNotFoundError because its supervised command used the system interpreter. The previously qualified environment existed at ~/.cache/memorilla-lite/LITE-008D-R4/venv/bin/python and contained Transformers 4.57.6.

R4 preflight passed with Python 3.13.13, PyTorch 2.11.0, NumPy 2.4.4, ONNX Runtime 1.27.0, Transformers 4.57.6, Tokenizers 0.22.2 and Safetensors 0.8.0.

All scientific children now use the absolute interpreter path. PYTHONPATH is restricted to the repository for local imports. Shell activation and ambiguous `python` fallback are not used.

The supervisor also required a lifecycle correction: Android /proc telemetry can disappear during normal teardown. The supervisor now uses bounded waitid confirmation without Popen.poll reaping the child before wait4 accounting. A one-second telemetry grace is still fail-closed for active telemetry loss and preserves an explicit exit telemetry gap.
