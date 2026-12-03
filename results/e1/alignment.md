# E1 alignment sensitivity of the AudioSeal detector (2026-12-02)

40 LibriSpeech test-clean utterances, one per speaker. Plain detector, no attack other than the stated change. Mean [95% bootstrap CI]. Chance bit accuracy is 0.5.

| change | bit accuracy | detection score |
|---|---|---|
| delay 0 samples (0.00 ms) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| delay 1 samples (0.06 ms) | 0.992 [0.986, 0.998] | 1.000 [1.000, 1.000] |
| delay 2 samples (0.12 ms) | 0.800 [0.772, 0.827] | 0.943 [0.915, 0.967] |
| delay 3 samples (0.19 ms) | 0.636 [0.591, 0.683] | 0.662 [0.600, 0.723] |
| delay 4 samples (0.25 ms) | 0.805 [0.759, 0.844] | 0.967 [0.955, 0.978] |
| delay 8 samples (0.50 ms) | 0.309 [0.266, 0.355] | 0.772 [0.722, 0.819] |
| delay 16 samples (1.00 ms) | 0.744 [0.719, 0.769] | 0.997 [0.996, 0.998] |
| delay 40 samples (2.50 ms) | 0.598 [0.575, 0.623] | 0.944 [0.919, 0.967] |
| delay 80 samples (5.00 ms) | 0.527 [0.492, 0.561] | 0.838 [0.764, 0.903] |
| delay 160 samples (10.00 ms) | 0.666 [0.633, 0.698] | 0.992 [0.987, 0.996] |
| delay 240 samples (15.00 ms) | 0.441 [0.403, 0.477] | 0.527 [0.455, 0.597] |
| delay 319 samples (19.94 ms) | 0.998 [0.995, 1.000] | 0.996 [0.996, 0.996] |
| delay 320 samples (20.00 ms) | 1.000 [1.000, 1.000] | 0.997 [0.996, 0.997] |
| delay 321 samples (20.06 ms) | 0.989 [0.980, 0.997] | 0.995 [0.994, 0.995] |
| delay 480 samples (30.00 ms) | 0.708 [0.678, 0.739] | 0.996 [0.994, 0.997] |
| delay 640 samples (40.00 ms) | 1.000 [1.000, 1.000] | 0.994 [0.993, 0.994] |
| delay 960 samples (60.00 ms) | 1.000 [1.000, 1.000] | 0.991 [0.990, 0.991] |
| delay 1600 samples (100.00 ms) | 1.000 [1.000, 1.000] | 0.985 [0.984, 0.986] |
| polarity inverted | 0.173 [0.136, 0.217] | 0.761 [0.702, 0.814] |
