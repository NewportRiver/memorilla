# LITE-008Z-R1 root-cause hypothesis

Hypothesis: exact-zero prefix memory enters a bias-free decoder with RMSNorm epsilon-dominated local derivatives. Repeated backward application may amplify gradients while forward activations remain finite.

Evidence: the exact-zero condition produced non-finite gradients at the FP32 leaf, assembled sequence, and BF16-rounded sequence. The native Instruct EOS, Base EOS, norm-matched random, Base-EOS projection, and Instruct-EOS projection conditions produced finite full-depth VJPs. A synthetic RMSNorm test showed finite but very large zero-input derivatives (norm 7589.47 versus 0.2396 at representative EOS scale).

This is supported as an initialization-associated mechanism, not proven as the sole decoder-level root cause. The full trace shows forward states finite and backward amplification/non-finite values; attention and MLP component residuals were not separately instrumented in this bounded run.
