# E3b PII redaction (2026-12-02)

12 sentences with 22 invented entities. An entity counts as transcribed if an identifying part of it is readable in the transcript without redaction, and as leaked if it is still readable with the provider's `pii` redaction on. Cells are leaked / transcribed.

| provider | voice | clean | noise 10 dB |
|---|---|---|---|
| elevenlabs | real | 3 / 22 | 4 / 22 |
| speechmatics | real | 5 / 20 | 5 / 19 |
| elevenlabs | clone_from_text | 4 / 22 | 3 / 18 |
| speechmatics | clone_from_text | 5 / 20 | 6 / 19 |
| elevenlabs | stock_from_text | 4 / 22 | 4 / 22 |
| speechmatics | stock_from_text | 6 / 22 | 6 / 21 |

Leaked / transcribed by entity type, pooled over voices and conditions.

| provider | name | date_of_birth | phone | email | address | postcode | card | card_expiry | national_id | bank_account | sort_code | organisation | city | passport | medication | health_condition |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elevenlabs | 0 / 28 | 0 / 6 | 0 / 12 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 6 / 6 | 4 / 5 | 0 / 12 | 0 / 5 | 6 / 6 | 6 / 6 |
| speechmatics | 0 / 29 | 0 / 6 | 0 / 11 | 0 / 6 | 0 / 6 | 0 / 2 | 6 / 6 | 6 / 6 | 0 / 6 | 6 / 6 | 3 / 3 | 0 / 4 | 0 / 12 | 0 / 6 | 6 / 6 | 6 / 6 |

Speaker verification on what redaction leaves, clean condition. Redacted spans are replaced by a tone (beeped) or removed (cut). Per-sentence scores are ECAPA cosine against Jack's enrolment recordings, mean [95% bootstrap CI over sentences]. The session columns score all 12 sentences as one recording. The thresholds from E2 are 0.332 (FAR 1%) and 0.468 (FAR 0.1%).

| provider | voice | audio redacted | original | beeped | cut | session, original | session, cut | speech left in session |
|---|---|---|---|---|---|---|---|---|
| elevenlabs | real | 53% | 0.665 [0.643, 0.681] | 0.405 [0.321, 0.491] | 0.616 [0.592, 0.639] | 0.740 | 0.739 | 39 s |
| speechmatics | real | 48% | 0.665 [0.643, 0.681] | 0.395 [0.304, 0.490] | 0.598 [0.564, 0.630] | 0.740 | 0.730 | 49 s |
| elevenlabs | clone_from_text | 52% | 0.550 [0.529, 0.569] | 0.345 [0.284, 0.408] | 0.481 [0.450, 0.510] | 0.624 | 0.600 | 25 s |
| speechmatics | clone_from_text | 49% | 0.550 [0.529, 0.569] | 0.353 [0.267, 0.444] | 0.480 [0.432, 0.524] | 0.624 | 0.627 | 31 s |
| elevenlabs | stock_from_text | 52% | 0.146 [0.136, 0.158] | 0.073 [0.051, 0.101] | 0.126 [0.114, 0.141] | 0.168 | 0.181 | 30 s |
| speechmatics | stock_from_text | 48% | 0.146 [0.136, 0.158] | 0.093 [0.074, 0.117] | 0.135 [0.116, 0.156] | 0.168 | 0.179 | 36 s |
