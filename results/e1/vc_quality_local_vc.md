# E1 voice conversion quality (2026-12-02)

Word error rate is pooled over utterances and scored by faster-whisper medium against the reference text. F0 correlation is the Pearson correlation of log F0 between input and output after time alignment, and the shuffled column pairs each output with a different input. Speaker cosine is ECAPA similarity between output and input. Brackets are 95% bootstrap CIs over utterances.

| target | n | WER, input | WER, converted | F0 correlation | F0 correlation, shuffled | speaker cosine to input | duration ratio |
|---|---|---|---|---|---|---|---|
| knn_vc:librispeech_908 | 40 | 4.0% [1.7, 6.4] | 5.3% [2.7, 8.1] | 0.77 [0.70, 0.83] | 0.18 [0.06, 0.30] | 0.14 [0.12, 0.17] | 0.995 [0.994, 0.996] |
| knn_vc:jack | 20 | 1.9% [0.0, 4.4] | 2.5% [0.6, 5.2] | 0.67 [0.55, 0.76] | 0.32 [0.15, 0.47] | 0.70 [0.67, 0.73] | 0.993 [0.992, 0.993] |
