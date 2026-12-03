# E3c watermark under redaction (2026-12-02)

36 clips, pooled over voices. Redacted spans cover 55% of each clip on average. Detection AUC compares watermarked and clean files under the same edit. Brackets are 95% bootstrap CIs over clips.

| spans from | edit | n | detection AUC | detection score | bit accuracy, plain | bit accuracy, search |
|---|---|---|---|---|---|---|
| elevenlabs | untouched | 36 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| elevenlabs | beeped | 36 | 1.000 | 0.482 [0.433, 0.531] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| elevenlabs | cut | 36 | 1.000 | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| speechmatics | untouched | 30 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| speechmatics | beeped | 30 | 1.000 | 0.426 [0.371, 0.484] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| speechmatics | cut | 30 | 1.000 | 0.999 [0.997, 1.000] | 0.983 [0.950, 1.000] | 1.000 [1.000, 1.000] |

Per-sample detector output on the beeped files.

| spans from | n | probability outside redacted spans | inside | AUC, outside against inside |
|---|---|---|---|---|
| elevenlabs | 36 | 0.998 [0.997, 0.999] | 0.014 [0.002, 0.032] | 1.000 [1.000, 1.000] |
| speechmatics | 30 | 0.992 [0.987, 0.996] | 0.006 [0.002, 0.011] | 1.000 [1.000, 1.000] |
