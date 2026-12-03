# E2 hardening (2026-12-03)

## Averaged enrolment

Enrolment model: mean ECAPA embedding of 4 utterances. Calibration on LibriSpeech test-clean with 200 target and 7800 non-target trials: EER 0.06%, thresholds 0.480 (EER), 0.348 (FAR 1%), 0.488 (FAR 0.1%). Each test utterance is scored against 200 random enrolment sets from take 1 that exclude its own sentence. Score is mean [95% bootstrap CI over test utterances].

| test audio | n | score | accepted @EER | @FAR 1% | @FAR 0.1% |
|---|---|---|---|---|---|
| real_take2 | 20 | 0.719 [0.699, 0.738] | 100% | 100% | 100% |
| clone_from_text | 20 | 0.617 [0.594, 0.639] | 97% | 100% | 97% |
| take1_converted_to_clone | 20 | 0.646 [0.627, 0.663] | 100% | 100% | 100% |
| take1_converted_to_stock | 20 | 0.199 [0.176, 0.222] | 0% | 0% | 0% |
| stock_from_text | 20 | 0.121 [0.104, 0.137] | 0% | 0% | 0% |

## Spoofing countermeasures

Score is the bona fide logit, higher meaning more likely real. The threshold rejects 5% of 200 real LibriSpeech utterances. AUC is the probability that one of my real recordings (takes 1 and 2, n = 40) scores above a clip from the row, so 0.5 means the detector cannot tell them apart.

**aasist**, threshold -1.30

| audio | n | score | called real | AUC, my real speech against this |
|---|---|---|---|---|
| librispeech_real | 200 | 1.83 [1.62, 2.04] | 95% |  |
| real_take1 | 20 | 0.26 [-0.11, 0.60] | 90% |  |
| real_take2 | 20 | -0.05 [-0.36, 0.22] | 95% |  |
| clone_from_text | 20 | -1.52 [-1.88, -1.17] | 45% | 0.916 |
| take1_converted_to_clone | 20 | -0.08 [-0.54, 0.35] | 85% | 0.554 |
| take1_converted_to_stock | 20 | -1.10 [-1.62, -0.61] | 65% | 0.814 |
| stock_from_text | 20 | -2.86 [-3.33, -2.38] | 0% | 0.986 |

**w2v2_aasist**, threshold -1.33

| audio | n | score | called real | AUC, my real speech against this |
|---|---|---|---|---|
| librispeech_real | 200 | 2.99 [2.64, 3.31] | 95% |  |
| real_take1 | 20 | -2.64 [-3.59, -1.42] | 10% |  |
| real_take2 | 20 | -1.92 [-2.36, -1.55] | 40% |  |
| clone_from_text | 20 | -3.28 [-3.72, -2.85] | 0% | 0.682 |
| take1_converted_to_clone | 20 | -2.72 [-3.66, -1.57] | 20% | 0.608 |
| take1_converted_to_stock | 20 | -4.03 [-4.86, -2.94] | 5% | 0.814 |
| stock_from_text | 20 | -4.92 [-5.14, -4.68] | 0% | 0.943 |

## Verification and countermeasure together

Share of trials accepted when the averaged-enrolment score passes the FAR 1% threshold and the countermeasure calls the test clip real.

| test audio | verification only | with aasist | with w2v2_aasist |
|---|---|---|---|
| real_take2 | 100% | 95% | 40% |
| clone_from_text | 100% | 45% | 0% |
| take1_converted_to_clone | 100% | 85% | 20% |
| take1_converted_to_stock | 0% | 0% | 0% |
| stock_from_text | 0% | 0% | 0% |
