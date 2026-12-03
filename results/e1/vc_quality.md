# E1 voice conversion quality (2026-12-02)

Word error rate is pooled over utterances and scored by faster-whisper medium against the reference text. F0 correlation is the Pearson correlation of log F0 between input and output after time alignment, and the shuffled column pairs each output with a different input. Speaker cosine is ECAPA similarity between output and input. Brackets are 95% bootstrap CIs over utterances.

| target | n | WER, input | WER, converted | F0 correlation | F0 correlation, shuffled | speaker cosine to input | duration ratio |
|---|---|---|---|---|---|---|---|
| elevenlabs_sts:stock_george | 40 | 4.0% [1.7, 6.4] | 4.2% [1.9, 6.7] | 0.87 [0.83, 0.91] | 0.10 [-0.03, 0.23] | 0.17 [0.14, 0.19] | 1.005 [1.004, 1.007] |
| elevenlabs_sts:jack_clone | 20 | 1.9% [0.0, 4.4] | 1.9% [0.0, 4.4] | 0.87 [0.80, 0.92] | 0.29 [0.08, 0.47] | 0.66 [0.63, 0.69] | 1.007 [1.005, 1.009] |
