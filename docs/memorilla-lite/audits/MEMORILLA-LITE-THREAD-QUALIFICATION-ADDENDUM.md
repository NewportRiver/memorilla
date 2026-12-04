# Owner-authorized thread qualification — completion-report addendum

The preceding completion report is retained unchanged. The owner's two-total-OS-thread, single-core, model-free diagnostic authorization was exercised. Two bounded work units (the second adding read-only stack-word symbolization) consumed 46.59449800796574 seconds combined, below 60 seconds. Each used the existing supervisor with max_threads=2, hard_seconds=60, soft_seconds=55; default scientific enforcement was never globally changed. Both completed with no survivors, no model loading, and zero optimizer updates.

## Observations

- First process main TID 14732; second thread TID 14746 appeared at the first backward. Its measured initialization CPU runtime was 611094 ns. It then accumulated exactly zero additional schedstat CPU-runtime nanoseconds across 152 repeated backward iterations and idle observations spanning 6.841653125011362 seconds.
- Second process main TID 15976; second thread TID 16046 appeared at first backward. Initialization runtime 871877 ns; zero measured additional runtime across 173 repeated iterations and idle observations spanning 6.879487031023018 seconds.
- All recorded second-thread states were sleeping (`S`) in `futex_wait_queue`, syscall 98 (AArch64 futex). Both threads' affinity was CPU 0. PyTorch intra-op/inter-op counts and OMP/MKL/OpenBLAS environment settings were all one.
- Leaf backward hooks executed only on each process's main TID. This does not instrument every native kernel or prove behavior on other workloads.
- The second thread persisted through post-backward idle observations. The parent reaped each process and reported no live group survivors.
- Peak sampled/HWM/wait4 RSS across these two units: 228724736 bytes. Existing memory reserve and scientific RSS enforcement remained enabled.

## Identity and decision

Android denied `/proc/self/task/TID/stack` access. No gdb or strace executable was available. A read-only scan of words at the sleeping thread's kernel-reported stack pointer found addresses resolving to pthread_cond_wait, C++ condition-variable wait, `torch::autograd::Engine::thread_main`, and `__kmp_create_worker`. These are candidate stack words, NOT a trustworthy unwind; stale words and data pointers are possible. The thread name was not used to classify its role.

Observed result: no additional numerical work detected in this toy workload. Role determination: INSUFFICIENT. A parked autograd or numerical worker is not thereby proven to be a nonnumerical auxiliary thread. We cannot establish that it would remain inactive on actual decoder backward.

Per the owner's explicit fail-closed instruction, the model-based confirmation was NOT RUN, no auxiliary-thread policy was adopted, and the ordinary one-total-thread supervisor policy remains in force. The narrow diagnostic entry point now refuses additional execution rather than silently reusing the exception. No further authorization is assumed. This is a resource-policy/identity blocker, not evidence of a decoder mathematical failure.

## Current mission state

G1 PARTIAL, G2 BLOCKED, G3–G12 NOT RUN. Optimizer attempts remain 0/128. Cumulative actual scientific accounting: 1436.284542890964 seconds, retained historical reservation 300 seconds, ceiling 10800 seconds. Peak RSS across the whole mission remains the earlier 323055616 bytes. No learning, generalization, persistence of learned parameters, or production readiness claim is supported.

Raw observations and receipt hashes are indexed in `MEMORILLA-LITE-THREAD-QUALIFICATION.json`. Raw files remain under `/data/data/com.termux/files/home/.cache/memorilla-lite/standalone-mission/`. Source is `experiments/lite_thread_qualification.py`; its stack-word scan is a read-only diagnostic, not a general unwinder. Numerical execution remains on the previously qualified absolute interpreter. Source and evidence are retained for review; rerunning requires resolving the policy/identity blocker, not merely a new output label.
