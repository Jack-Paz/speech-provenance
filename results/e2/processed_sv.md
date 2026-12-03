# E2c speaker verification after each operation (2026-12-03)

Mean ECAPA cosine against Jack's first-take recordings of the other 19 sentences. Brackets are 95% bootstrap CIs over the 20 clips. The row `none` is first-take audio scored against the same session. The single-utterance thresholds are 0.332 (FAR 1%) and 0.468 (FAR 0.1%).

| audio | n | score | share of clips above 0.468 |
|---|---|---|---|
| none | 20 | 0.626 [0.608, 0.643] | 100% |
| mp3_16k | 20 | 0.460 [0.429, 0.488] | 50% |
| opus_16k | 20 | 0.596 [0.575, 0.617] | 100% |
| noise_10dB | 20 | 0.397 [0.369, 0.426] | 20% |
| speed_1.1x | 20 | 0.434 [0.411, 0.454] | 25% |
| tempo_1.1x | 20 | 0.614 [0.596, 0.632] | 100% |
| elevenlabs_sts:stock_george | 20 | 0.168 [0.148, 0.188] | 0% |
| elevenlabs_sts:jack_clone | 20 | 0.547 [0.531, 0.562] | 100% |
| knn_vc:librispeech_908 | 20 | 0.055 [0.026, 0.085] | 0% |
| knn_vc:jack | 20 | 0.568 [0.550, 0.585] | 100% |
| real_take2 | 20 | 0.609 [0.593, 0.626] | 100% |
| clone_from_text | 20 | 0.524 [0.504, 0.542] | 95% |
