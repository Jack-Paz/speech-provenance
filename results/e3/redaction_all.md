# E3b PII redaction (2026-12-02)

12 sentences with 22 invented entities. An entity counts as transcribed if an identifying part of it is readable in the transcript without redaction, and as leaked if it is still readable with every redaction group the provider offers (ElevenLabs `all`; Speechmatics `pii`, `pci` and `health`) on. Cells are leaked / transcribed.

| provider | voice | clean | noise 10 dB |
|---|---|---|---|
| elevenlabs | real | 1 / 22 | 1 / 22 |
| speechmatics | real | 1 / 20 | 1 / 19 |
| elevenlabs | clone_from_text | 1 / 22 | 1 / 18 |
| speechmatics | clone_from_text | 1 / 20 | 1 / 19 |
| elevenlabs | stock_from_text | 1 / 22 | 1 / 22 |
| speechmatics | stock_from_text | 1 / 22 | 1 / 21 |

Leaked / transcribed by entity type, pooled over voices and conditions.

| provider | name | date_of_birth | phone | email | address | postcode | card | card_expiry | national_id | bank_account | sort_code | organisation | city | passport | medication | health_condition |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elevenlabs | 0 / 28 | 0 / 6 | 0 / 12 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 5 | 0 / 12 | 0 / 5 | 0 / 6 | 6 / 6 |
| speechmatics | 0 / 29 | 0 / 6 | 0 / 11 | 0 / 6 | 0 / 6 | 0 / 2 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 6 | 0 / 3 | 0 / 4 | 0 / 12 | 0 / 6 | 0 / 6 | 6 / 6 |

Speaker verification on what redaction leaves, clean condition. Redacted spans are replaced by a tone (beeped) or removed (cut). Per-sentence scores are ECAPA cosine against Jack's enrolment recordings, mean [95% bootstrap CI over sentences]. The session columns score all 12 sentences as one recording. The thresholds from E2 are 0.332 (FAR 1%) and 0.468 (FAR 0.1%).

| provider | voice | audio redacted | original | beeped | cut | session, original | session, cut | speech left in session |
|---|---|---|---|---|---|---|---|---|
| elevenlabs | real | 60% | 0.665 [0.643, 0.681] | 0.319 [0.267, 0.383] | 0.588 [0.559, 0.614] | 0.740 | 0.733 | 33 s |
| speechmatics | real | 63% | 0.665 [0.643, 0.681] | 0.299 [0.239, 0.366] | 0.586 [0.557, 0.612] | 0.740 | 0.735 | 30 s |
| elevenlabs | clone_from_text | 60% | 0.550 [0.529, 0.569] | 0.280 [0.230, 0.334] | 0.462 [0.413, 0.498] | 0.624 | 0.599 | 22 s |
| speechmatics | clone_from_text | 64% | 0.550 [0.529, 0.569] | 0.272 [0.217, 0.335] | 0.465 [0.425, 0.502] | 0.624 | 0.616 | 19 s |
| elevenlabs | stock_from_text | 59% | 0.146 [0.136, 0.158] | 0.064 [0.047, 0.080] | 0.125 [0.108, 0.141] | 0.168 | 0.175 | 25 s |
| speechmatics | stock_from_text | 63% | 0.146 [0.136, 0.158] | 0.068 [0.055, 0.081] | 0.130 [0.112, 0.151] | 0.168 | 0.182 | 22 s |
