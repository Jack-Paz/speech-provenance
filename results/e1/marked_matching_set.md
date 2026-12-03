# E1d watermarked kNN-VC matching set (2026-12-03)

24 target recordings carry one 16-bit AudioSeal message. 20 unwatermarked recordings of the same speaker are converted with the watermarked and the clean matching set. AUC compares the two sets of outputs. Brackets are 95% bootstrap CIs over utterances.

| neighbours | matching set | n | detection score, search | bit accuracy, plain | bit accuracy, search | AUC plain | AUC search |
|---|---|---|---|---|---|---|---|
| 4 | watermarked | 20 | 0.064 [0.046, 0.085] | 0.675 [0.641, 0.709] | 0.619 [0.569, 0.669] | 0.420 | 0.670 |
| 4 | clean | 20 | 0.049 [0.033, 0.073] | 0.669 [0.641, 0.697] | 0.619 [0.575, 0.662] |  |  |
| 1 | watermarked | 20 | 0.060 [0.045, 0.076] | 0.697 [0.656, 0.734] | 0.559 [0.525, 0.594] | 0.487 | 0.647 |
| 1 | clean | 20 | 0.040 [0.033, 0.047] | 0.697 [0.662, 0.731] | 0.572 [0.528, 0.619] |  |  |
