# LITE-008Z-R3 resource execution contract

- Scientific RSS ceiling: 1,073,741,824 bytes
- Minimum available memory: 536,870,912 bytes
- CPU-only, one numerical thread, one child process
- Batch size: 1
- External memory slots: 1
- Maximum sequence length: 64
- Soft deadline: 240 seconds
- Hard deadline: 300 seconds
- Cumulative Z ledger limit: 1,800 seconds
- Optimizer updates: 0

R3 loads the immutable decoder in BF16 and converts only the current decoder layer to FP32. Each forward layer object is deleted before advancing. Backward recomputes one layer at a time from detached checkpoints; no list of simultaneous FP32 decoder layers is retained. Perturbation forwards use no-grad. Only candidate prediction positions are passed through the full vocabulary output head.

The parent supervisor enforces RSS, available-memory, process-count, thread-count, and deadline limits. A violating work unit is not acceptance evidence.
