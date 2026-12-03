# LITE-008Z-R3 source correction

R2 is preserved unchanged and remains NO-GO. Its committed artifact labeled the candidates `[4461]` and `[2654]` as a complete two-token qualification, but those are single-token sequences. R3 corrects the reporting by using verified contextual continuations:

- A: `bright blue` -> token IDs `[5681, 4461]`
- B: `bright green` -> token IDs `[5681, 2654]`

Both candidates are scored at all causal continuation positions. The decoder query contains no factual color evidence. The memory slot is the only factual-information path.

R2's resource violation and all prior observations remain preserved. R3 does not retroactively upgrade R2.
