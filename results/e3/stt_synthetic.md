# E3a recognition of real and synthetic renditions (2026-12-02)

20 sentences, 159 reference words per rendition. Cells are pooled word error rate, then the difference from real_take1 in points with a paired 95% bootstrap CI over sentences.

| judge | real_take1 | real_take2 | clone_from_text | stock_from_text | take1_converted_to_clone | take1_converted_to_stock |
|---|---|---|---|---|---|---|
| faster-whisper-medium | 1.9% | 1.9% (+0.0 [-1.9, +1.9]) | 1.3% (-0.6 [-2.0, +0.0]) | 0.6% (-1.3 [-3.3, +0.0]) | 1.9% (+0.0 [+0.0, +0.0]) | 1.9% (+0.0 [-1.9, +1.9]) |
| elevenlabs | 1.3% | 0.6% (-0.6 [-2.0, +0.0]) | 0.6% (-0.6 [-2.0, +0.0]) | 0.6% (-0.6 [-2.0, +0.0]) | 1.3% (+0.0 [+0.0, +0.0]) | 1.9% (+0.6 [+0.0, +1.9]) |
| speechmatics | 1.3% | 1.3% (+0.0 [-1.9, +1.9]) | 0.6% (-0.6 [-1.9, +0.0]) | 0.6% (-0.6 [-1.9, +0.0]) | 1.3% (+0.0 [-1.9, +1.9]) | 1.9% (+0.6 [+0.0, +2.0]) |
