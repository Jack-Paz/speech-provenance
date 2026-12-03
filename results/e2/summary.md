# E2 speaker verification (2026-12-03)

Judge: speechbrain/spkrec-ecapa-voxceleb, cosine scoring. Calibration: LibriSpeech test-clean, 40 speakers, 200 utterances, 400 target and 19500 non-target trials.
EER 0.75% [0.00, 1.51] (95% bootstrap CI over speakers).

| operating point | threshold | false reject rate on calibration set |
|---|---|---|
| EER | 0.351 | 0.75% |
| FAR 1% | 0.332 | 0.75% |
| FAR 0.1% | 0.468 | 2.50% |

Trials against Jack's enrolment recordings (take 1). Accept rate is the share of trials at or above each threshold. CIs resample test utterances.

| condition | test utts | trials | score | accept @EER | accept @FAR 1% | accept @FAR 0.1% |
|---|---|---|---|---|---|---|
| real_take2 | 20 | 400 | 0.617 [0.602, 0.633] | 1.00 | 1.00 | 0.96 |
| elevenlabs_clone | 20 | 400 | 0.527 [0.508, 0.546] | 0.99 | 0.99 | 0.78 |
| elevenlabs_stock | 20 | 400 | 0.103 [0.088, 0.117] | 0.00 | 0.00 | 0.00 |
| librispeech_other | 200 | 4000 | 0.044 [0.034, 0.055] | 0.00 | 0.01 | 0.00 |
