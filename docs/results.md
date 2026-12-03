# Detailed results

Full tables and the reasoning behind each number in the README summary. Raw outputs are in `results/`.

## Method notes

- Every number carries n and a 95% bootstrap confidence interval. Verification CIs resample speakers, as trials that share a speaker are correlated.
- Every attack is applied to watermarked and to clean audio. The clean pass gives the false positive behaviour and the empirical chance level under that attack.
- Paid API responses are cached on disk by a hash of the request and the input audio (`src/voicebench/cache.py`). Model names and settings are in `configs/providers.yaml`.
- The only cloned voice is my own (`CONSENT.md`).
- Provider terms on benchmarking are summarised in `docs/providers.md`. Results from providers whose terms restrict benchmarking are held until they give permission, which is why a diarisation check in the speaker experiment is not reported here.

### 1. The watermark survives signal processing, once the detector is aligned

Tables are in `results/e1/summary.md` and `results/e1/alignment.md`. Each of 60 utterances gets a random 16-bit message. The plain detector is AudioSeal as shipped. The search detector tries 160 start offsets and both polarities and reads the message from the candidate with the most confident bits.

| attack | bit accuracy, plain | bit accuracy, search | detection AUC, search | PESQ |
|---|---|---|---|---|
| none | 1.000 | 0.996 | 1.000 | 4.64 |
| delay of 8 samples (0.5 ms) | 0.322 [0.286, 0.358] | 0.996 | 1.000 | n/a |
| polarity inverted | 0.186 [0.152, 0.224] | 0.996 | 1.000 | n/a |
| MP3, 16 kbit/s | 1.000 | 1.000 | 1.000 | 2.55 |
| Opus, 32 kbit/s | 0.469 [0.436, 0.502] | 0.995 | 1.000 | 4.52 |
| Opus, 8 kbit/s | 0.467 [0.441, 0.494] | 0.777 [0.728, 0.825] | 1.000 | 2.88 |
| white noise, 10 dB SNR | 0.800 [0.767, 0.831] | 0.684 [0.633, 0.734] | 0.991 | 1.11 |
| speed 1.1x (resampled) | 0.519 [0.487, 0.551] | 0.511 [0.481, 0.543] | 0.791 | n/a |
| tempo 1.1x (pitch kept) | 0.989 | 0.975 | 1.000 | n/a |

The shipped detector reads the message only when the audio starts on its 20 ms frame grid. A delay of 8 samples takes bit accuracy from 1.000 to below chance, and it returns to 1.000 at delays of 320, 640 and 960 samples. Detection is unaffected. This explains the Opus rows. Opus at 32 kbit/s sounds close to the original and looks like it destroys the message, while MP3 at 16 kbit/s sounds far worse and keeps it. The ffmpeg Opus round trip adds a 69-sample delay, and the search detector recovers the message.

With alignment handled, the message degrades with audio quality as expected. Clean audio through the search detector stays at chance (0.48 to 0.53 across attacks), so the search does not inflate bit accuracy. The one signal attack that removes the watermark from usable speech is a resampled speed change of 10%.

Any system that adds delay or flips polarity defeats message decoding with the shipped detector, and voice conversion output has arbitrary delay. All later watermark results use the search detector, so that a loss reflects the audio being resynthesised. We have not yet checked whether this alignment dependence is documented for the AudioSeal 0.2.1 checkpoints.

### 2. Voice conversion removes the watermark and keeps the speech

Tables are in `results/e1/summary.md`, `summary_local_vc.md`, `vc_quality.md` and `vc_quality_local_vc.md`. Each utterance is converted twice, once watermarked and once clean. The commercial converter is ElevenLabs speech to speech (`eleven_multilingual_sts_v2`, default settings). The open converter is kNN-VC, which replaces each frame of WavLM features with its nearest neighbours from the target speaker's recordings and vocodes the result.

| converter | target voice | n | detection AUC | bit accuracy, watermarked | bit accuracy, clean | WER before | WER after | F0 correlation | speaker cosine to input |
|---|---|---|---|---|---|---|---|---|---|
| ElevenLabs | stock voice | 40 | 0.527 | 0.511 [0.463, 0.559] | 0.495 [0.456, 0.533] | 4.0% | 4.2% | 0.87 [0.83, 0.91] | 0.17 |
| ElevenLabs | my own clone | 20 | 0.475 | 0.537 [0.494, 0.584] | 0.534 [0.487, 0.581] | 1.9% | 1.9% | 0.87 [0.80, 0.92] | 0.66 [0.63, 0.69] |
| kNN-VC | another speaker | 40 | 0.577 | 0.514 [0.477, 0.552] | 0.497 [0.456, 0.539] | 4.0% | 5.3% | 0.77 [0.70, 0.83] | 0.14 |
| kNN-VC | my own recordings | 20 | 0.465 | 0.503 [0.447, 0.562] | 0.506 [0.441, 0.572] | 1.9% | 2.5% | 0.67 [0.55, 0.76] | 0.70 [0.67, 0.73] |

After conversion the detector cannot tell watermarked audio from clean audio, for both converters and every target. The speech itself survives. Word error rate is unchanged within its interval, and output duration is within 1% of the input. F0 correlation is the correlation of log pitch between input and output after time alignment, and it is 0.67 to 0.87 against 0.10 to 0.32 for mismatched pairs, so the intonation of the input carries over. Result 5 uses this as a fingerprint.

The rows with my own voice as the target are the informative ones. The output still scores 0.66 to 0.70 against the input, above every verification threshold, and the watermark is gone. A listener and a speaker verification system both hear the same person saying the same words in the same way, and the provenance signal has been removed.

### 3. A watermark on the source recordings does not reach generated speech

Tables are in `results/e1/marked_clone.md` and `results/e1/marked_matching_set.md`. All 24 of my clone reference recordings were given the same 16-bit message. An ElevenLabs instant clone was built from them and spoke 20 sentences. Separately, kNN-VC converted 20 unwatermarked recordings using the watermarked recordings as its target set, which is the favourable case, as kNN-VC builds its output from frames of the target.

| generator | source recordings | n | detection score | bit accuracy |
|---|---|---|---|---|
| ElevenLabs instant clone | watermarked | 20 | 0.012 [0.008, 0.018] | 0.662 [0.625, 0.700] |
| ElevenLabs instant clone | clean | 20 | 0.007 [0.005, 0.009] | 0.625 [0.581, 0.669] |
| kNN-VC | watermarked | 20 | 0.064 [0.046, 0.085] | 0.619 [0.569, 0.669] |
| kNN-VC | clean | 20 | 0.049 [0.033, 0.073] | 0.619 [0.575, 0.662] |

The detection score of watermarked audio is close to 1, and it is below 0.1 everywhere here. Bit accuracy is the same for watermarked and clean sources within the intervals. It sits above 0.5 because every file is compared with one fixed message and the detector has a bias on unmarked audio. kNN-VC selects frames of WavLM features and a vocoder generates the waveform, so no samples of the target are copied.

A speaker cannot mark the speech of a clone by marking the recordings it is built from. Scores are slightly higher for the watermarked sources in each comparison, which 20 clips cannot separate from noise.

### 4. A public watermark can be copied onto clone speech

Table in `results/e1/copy_attack.md`. The speaker watermarks every recording. The attacker holds one watermarked recording and a clone of the speaker. AudioSeal's generator and detector are public, so the attacker reads the message with the detector and embeds it into the clone's speech with the generator.

| audio | n | detection score | bit accuracy against the speaker's message |
|---|---|---|---|
| clone speech, untouched | 20 | 0.001 | 0.522 [0.469, 0.575] |
| clone speech, message copied | 20 | 1.000 | 1.000 |

The forgery is exact. With a public embedder the presence of a speaker's watermark says nothing about who made the audio. A watermark with a secret key would force the attacker to estimate the mark from examples, which we have not tested.

### 5. Fingerprints: a spectral hash survives edits, a pitch contour survives voice conversion

Table in `results/e4/fingerprint.md`. The database holds 268 original recordings, which are 236 LibriSpeech utterances, my 20 test sentences and my 12 PII recordings. The spectral fingerprint is the robust hash of Haitsma and Kalker (2002), 32 bits per frame from the signs of energy differences between neighbouring bands and frames. The prosodic fingerprint is the pitch track. Its match score is the correlation of log F0 multiplied by the agreement of the voiced and unvoiced pattern, after a linear stretch to equal length.

| query | n | spectral, top 1 | prosodic, top 1 |
|---|---|---|---|
| untouched | 60 | 100% | 100% |
| MP3, 16 kbit/s | 60 | 100% | 97% |
| Opus, 16 kbit/s | 60 | 100% | 100% |
| white noise, 10 dB SNR | 60 | 100% | 93% |
| speed 1.1x | 60 | 0% | 93% |
| tempo 1.1x | 60 | 52% | 98% |
| redacted spans replaced by a tone | 12 | 100% | 17% |
| redacted spans cut out | 12 | 100% | 0% |
| ElevenLabs conversion to a stock voice | 40 | 5% | 88% |
| ElevenLabs conversion to my clone | 20 | 40% | 80% |
| kNN-VC conversion to another speaker | 40 | 0% | 80% |
| kNN-VC conversion to my recordings | 20 | 30% | 65% |

The two fingerprints fail in opposite places. The spectral hash identifies the recording through codecs, noise and redaction, and loses it under voice conversion. The pitch contour finds the original after conversion by either system, including conversion to a different voice. A recording that has been re-voiced to strip its watermark can therefore still be traced to its source by a fingerprint built on what conversion keeps.

Three kinds of query have no original in the database. They are my second take of the same 20 sentences, my clone speaking them and a stock voice speaking them. Their best match scores are low for both fingerprints (spectral 0.57 to 0.59 against 0.78 or more for a true match under codecs and noise, and prosodic 0.23 to 0.36 against 0.36 to 0.50 for a true match after conversion). The fingerprints therefore tell two takes of one sentence by one speaker apart, which speaker verification cannot. The prosodic margin after conversion is small, so it ranks the original first far more reliably than it could decide whether an original exists.

Both fingerprints are simple baselines. The prosodic match was revised once on these queries, as a first version with dynamic time warping ranked unrelated recordings too highly.

### 6. An instant clone passes open speaker verification

Tables are in `results/e2/summary.md` and `results/e2/hardening.md`. Enrolment is my first take of 20 sentences. Test audio is 20 clips per row. The single column enrols on one utterance at a time. The averaged column enrols on the mean embedding of 4 utterances that exclude the test sentence, with thresholds recalibrated for that. AASIST is an open spoofing countermeasure trained on ASVspoof 2019 LA, with a threshold that rejects 5% of real LibriSpeech utterances.

| test audio | ECAPA score | accepted at FAR 0.1%, single | accepted at FAR 0.1%, averaged | called real by AASIST |
|---|---|---|---|---|
| my second take | 0.617 [0.602, 0.633] | 96% | 100% | 95% |
| my clone, from text | 0.527 [0.508, 0.546] | 78% | 97% | 45% |
| my first take converted to my clone | not run | not run | 100% | 85% |
| stock voice, from text | 0.103 | 0% | 0% | 0% |

The clone scores lower than my real voice and is accepted in 78% of trials at the strictest threshold. Averaged enrolment is the standard way to make verification more reliable, and it helps the clone more than it helps me, taking the clone to 97%.

AASIST separates my real speech from clone speech generated from text (AUC 0.92) and does not separate it from my own speech converted to the clone (AUC 0.55). We have not tested why. One candidate is that converted speech inherits the timing and pauses of a real recording. A second countermeasure, wav2vec 2.0 with AASIST, rejects 60% to 90% of my real recordings at a threshold set on LibriSpeech, so its operating point does not transfer to my microphone.

With these countermeasures, converting real speech to the clone is the stronger attack, and it is also the one that removes the watermark in result 2. The countermeasures were trained on 2019 attacks and see clips of about 3 seconds repeated to 4, so this is a floor for what a current detector would do.

The verification judge itself reaches an equal error rate of 0.75% [0.00, 1.51] on 40 LibriSpeech speakers (400 target and 19,500 non-target trials).

### 7. Redaction removes the details and leaves the speaker and the watermark

Tables are in `results/e3/`. A script of 12 sentences with 22 invented personal details was spoken by me, by my instant clone and by a stock voice, clean and with white noise at 10 dB SNR. ElevenLabs Scribe (`scribe_v3`) and Speechmatics (`enhanced`) transcribed each clip with redaction off and on. An entity counts as leaked if it was transcribed with redaction off and is still readable with it on.

| redaction setting | ElevenLabs, my voice | Speechmatics, my voice |
|---|---|---|
| the `pii` group only | 3 / 22 leaked | 5 / 20 leaked |
| every group offered | 1 / 22 | 1 / 20 |

Inside the `pii` group neither provider missed anything. Every name, contact detail and identity number was redacted in every clip, for all three voices and both noise conditions. The leaks under `pii` are categories that sit in other groups, such as card numbers, bank details and health details. With every group on, the one remaining item for both providers is the word "cholesterol" in "for my cholesterol". The practical risk is in configuration, as a user who switches on `pii` and stops there leaves financial and health details in the transcript.

We then built the redacted audio from each provider's word timings, with every redacted span either replaced by a tone or cut out, and scored what was left.

| redaction setting | audio removed | ECAPA score of the remaining speech, as one session | watermark bit accuracy | watermark detection AUC |
|---|---|---|---|---|
| none | 0% | 0.740 | 1.000 | 1.000 |
| `pii` only | 48% to 53% | 0.730 to 0.739 | 0.98 to 1.00 | 1.000 |
| every group | 60% to 63% | 0.733 to 0.735 | not run | not run |

With about 30 seconds of speech left from 12 sentences, the speaker score is unchanged and far above the strictest threshold of 0.468. An AudioSeal watermark also survives. AudioSeal gives a detection probability for every sample, and on the tone-replaced files it is 0.99 outside the replaced spans and 0.01 inside them, so the watermark shows where the audio was edited.

Two caveats apply. Neither provider returned redacted audio, so the edits are ours and a provider's own audio redaction may differ. The script was written for this test and is too small to estimate a miss rate.

As a check on the transcription itself, six renditions of 20 plain sentences (real, cloned and converted) were transcribed by both providers and by Whisper. Every one had 1 to 3 word errors in 159 (`results/e3/stt_synthetic.md`), so recognition does not distinguish real from synthetic speech here.
