# E1 watermark survival (2026-12-02)

Utterances: 60 ({'librispeech': 40, 'jack': 20}), mean length 5.7 s. Watermark: AudioSeal 16-bit, random message per utterance.
Watermarked vs clean audio: PESQ 4.40 [4.37, 4.42], SNR 27.2 dB [26.5, 28.0].

Bit accuracy, PESQ and STOI are mean [95% bootstrap CI over utterances]. AUC is the probability that a watermarked clip gets a higher detection score than a clean clip under the same attack. The plain detector is AudioSeal as shipped. The search detector tries 160 start offsets and both polarities and reads the message from the candidate with the most confident bits. PESQ and STOI compare the attacked watermarked audio with the unattacked watermarked audio and are n/a for attacks that change timing.

| attack | n | AUC, plain | bit acc, plain | AUC, search | bit acc, search | bit acc, clean audio, search (chance) | PESQ | STOI |
|---|---|---|---|---|---|---|---|---|
| none | 60 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.996 [0.988, 1.000] | 0.509 [0.476, 0.544] | 4.64 [4.64, 4.64] | 1.00 [1.00, 1.00] |
| knn_vc:librispeech_908 | 40 | 0.471 | 0.531 [0.494, 0.569] | 0.577 | 0.514 [0.477, 0.552] | 0.497 [0.456, 0.539] | n/a | n/a |
| knn_vc:jack | 20 | 0.400 | 0.550 [0.500, 0.597] | 0.465 | 0.503 [0.447, 0.562] | 0.506 [0.441, 0.572] | n/a | n/a |
