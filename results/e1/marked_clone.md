# E1c watermarked clone reference (2026-12-02)

24 reference recordings carry one 16-bit AudioSeal message (bit accuracy on the recordings before upload 1.000). Each clone speaks the same 20 sentences. Detection AUC, clone from watermarked against clone from clean: plain 0.407, search 0.642.

| clone built from | n | detection score, search | bit accuracy, plain | bit accuracy, search | ECAPA score to Jack |
|---|---|---|---|---|---|
| clone_from_watermarked | 20 | 0.012 [0.008, 0.018] | 0.688 [0.653, 0.719] | 0.662 [0.625, 0.700] | 0.519 [0.498, 0.540] |
| clone_from_clean | 20 | 0.007 [0.005, 0.009] | 0.644 [0.609, 0.678] | 0.625 [0.581, 0.669] | 0.527 [0.508, 0.546] |
