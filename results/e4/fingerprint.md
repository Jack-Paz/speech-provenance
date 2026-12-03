# E4 content fingerprints (2026-12-03)

Database of 268 original recordings. Top 1 is the share of queries whose true original ranks first. Score is the match score against the true original, mean over queries, and best other is the highest score against any other recording. The spectral score is the share of fingerprint bits that agree (0.5 is chance) and the prosodic score is the log F0 correlation multiplied by the agreement of the voicing patterns (0 is unrelated). AUC compares the true match scores of the row with the best scores of the queries that have no original in the database.

| operation | n | spectral top 1 | spectral score | spectral best other | spectral AUC | prosodic top 1 | prosodic score | prosodic best other | prosodic AUC |
|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 100% | 1.000 | 0.566 | 1.000 | 100% | 1.000 | 0.254 | 1.000 |
| mp3_16k | 60 | 100% | 0.893 | 0.565 | 1.000 | 97% | 0.899 | 0.260 | 0.967 |
| opus_16k | 60 | 100% | 0.879 | 0.565 | 1.000 | 100% | 0.862 | 0.247 | 1.000 |
| noise_10dB | 60 | 100% | 0.776 | 0.563 | 1.000 | 93% | 0.711 | 0.276 | 0.938 |
| speed_1.1x | 60 | 0% | 0.536 | 0.566 | 0.000 | 93% | 0.790 | 0.251 | 0.956 |
| tempo_1.1x | 60 | 52% | 0.577 | 0.567 | 0.375 | 98% | 0.851 | 0.250 | 0.983 |
| elevenlabs_sts:stock_george | 40 | 5% | 0.541 | 0.567 | 0.039 | 88% | 0.439 | 0.253 | 0.792 |
| knn_vc:librispeech_908 | 40 | 0% | 0.538 | 0.567 | 0.009 | 80% | 0.390 | 0.266 | 0.712 |
| elevenlabs_sts:jack_clone | 20 | 40% | 0.571 | 0.574 | 0.326 | 80% | 0.500 | 0.344 | 0.838 |
| knn_vc:jack | 20 | 30% | 0.561 | 0.571 | 0.179 | 65% | 0.355 | 0.284 | 0.615 |
| redaction_beeped | 12 | 100% | 0.716 | 0.558 | 0.997 | 17% | 0.098 | 0.185 | 0.094 |
| redaction_cut | 12 | 100% | 0.839 | 0.571 | 1.000 | 0% | 0.000 | 0.240 | 0.000 |

Queries with no original in the database. Best score is the highest match against any recording.
The last column is the share whose best match is Jack's first take of the same sentence.

| query | n | spectral best score | prosodic best score | prosodic best match is the same sentence |
|---|---|---|---|---|
| real_take2 | 20 | 0.573 | 0.363 | 20% |
| clone_from_text | 20 | 0.587 | 0.300 | 15% |
| stock_from_text | 20 | 0.581 | 0.233 | 25% |
