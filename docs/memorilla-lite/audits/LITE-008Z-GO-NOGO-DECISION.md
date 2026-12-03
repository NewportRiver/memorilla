# LITE-008Z GO / NO-GO

Decision: NO-GO for learning; GO for owner review.

True native-token versus inputs_embeds forward parity passed. Direct BF16 external-gradient execution failed with a zero gradient at the cast boundary. The qualified FP32 layerwise fallback passed reduced depths but failed full depth: VJP norms grow sharply, become infinite at depth 12, and are NaN from depth 16 through depth 30. Forward states remain finite, so the blocker is backward numerical instability rather than resource exhaustion.

Stage A and Stage B were not executed. Optimizer updates: 0/96. Decoder, encoder, original projection, historical soft prompt, and both decoders remain unmodified.

The next authorized work should diagnose the layerwise backward recurrence around layers 9-16. No gradient clipping or reduced-depth learning may substitute for full-depth qualification.
