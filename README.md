# Speech provenance study

Suppose a speaker publishes recordings of themself and wants listeners to be able to check where a recording came from. This is provenance: who made the recording and what processing has been applied to it. This study explains how metadata, fingerprinting and watermarking can be used for audio provenance, and what happens to these technologies under platform processing (compression, noise, speed change, and redaction) and adversarial attacks (voice cloning, voice conversion, watermark spoofing).

## Summary

The main takeaways are:
 - AudioSeal watermarks survive most platform processing, even redaction, but fail for speed changes. 
 - The spectral fingerprint survives redaction; the prosodic fingerprint survives speed and tempo changes. So the two are complementary, and both survive encoding.
 - A removal attack can successfully strip the watermark via voice conversion, preserving word error rate. The spectral fingerprint is destroyed, but the prosodic fingerprint can be preserved by up to 88% rank-1 identification. 
 - Voice conversion to the cloned voice achieves high speaker score, so the removal attacker has effectively stripped the watermark and preserved identity and content.
 - The forgery attack succeeds at every step: cloning a voice from watermarked speech destroys the watermark; they can copy the watermark to newly generated content; and achieves 78% speaker verification at a strict 0.1% false accept threshold. 

## Introduction
Provenance is becoming harder to establish as high-quality voice cloning and voice conversion systems become widely available. Processing also occurs when media is uploaded to platforms such as social media websites, which might alter the content and destroy provenance information, without malicious intent. Some actors do have malicious intent though, and so two attackers are considered in this study: one who tries to strip provenance from a genuine recording, and one who tries to attach provenance to a forged recording.

This study is framed in the three pillars of provenance of Collomosse and Parsons (IEEE CG&A, 2024), which are:
- **Metadata**: A signed record of who made the recording, with a hard binding (a hash of the exact audio). This is stored in a database.
- **Watermark**: An imperceptible bit string hidden in the audio that can be extracted and used to query the database for the metadata record.
- **Fingerprint**: A soft binding, used to check if the recording is a copy of a known one in the database.

We also add speaker verification, which checks if the speaker is known. This is not a content binding, but is a part of verification systems like voiceID and provides useful insights about what conversion does to an audio signal. 

The metadata lookup and hard binding are not considered: metadata is trivially removable and often happens upon uploading to a given platform, and the hard binding breaks if any re-encoding happens to the audio, which would also probably happen at the point of upload. 

For watermarking we use AudioSeal with a 16bit watermark, for fingerprinting we use a spectral hash and pitch contour matching, to leverage the fact that voice conversion preserves most of the original utterance's prosodic features, and for speaker verification we use ECAPA-TDNN.

The commercial systems deployed here are ElevenLabs (cloning, voice conversion, transcription with redaction) and Speechmatics (transcription with redaction). The only cloned voice is my own. All runs are from 2026-12-02 and 2026-12-03. This project is independent and is not affiliated with or endorsed by any provider. Other experiments are planned with more providers pending ToS approval.

## Setting and attackers

A speaker records an utterance, attaches a provenance record and uploads it to a platform. The platform is not hostile, and it still changes the audio. It strips the metadata and compresses the file. It may also edit the content, for example by redacting personal details from a call recording. A provenance signal must survive this ordinary processing before any adversarial attacks are worth considering.

Two attackers then act on the published recordings. Each has access to the recordings and to public voice cloning and voice conversion systems.

- The removal attacker has an existing recording and wants a copy with no trace of its provenance. They re-voice it with a voice converter, which keeps the words and the delivery.
- The forgery attacker wants new speech in the speaker's voice that is accepted as the speaker's own. They clone the voice from the published recordings, with three key considerations:
  1. The clone is built from watermarked recordings. If the watermark carried into the clone's speech, every forgery would be traceable to its source.
  2. A host that expects the speaker's watermark has to be satisfied, so the forgery attacker copies the watermark from a real recording onto the clone's speech.
  3. A voice check has to be passed, which is speaker verification with or without a spoofing countermeasure.

The two attacks are opposites with respect to the watermark, as the removal attacker removes one and the forgery attacker adds one.

The audience holds one recording and can read a watermark offline, look up a record online, compare the clip with a known recording by fingerprint, and run speaker verification.

## Method

1. Recordings. We use 40 LibriSpeech test-clean utterances, one per speaker, and recordings of my own voice: 20 test sentences read twice, 24 clone reference recordings and 12 sentences of invented personal details. A consumer laptop microphone was used.
2. Watermark. Every utterance gets a random 16-bit AudioSeal message. Each later operation is applied to the watermarked audio and to the clean audio, so that detection is always compared with a clean clip under the same operation.
3. Fingerprint database. The spectral and prosodic fingerprints of 268 original recordings are stored. A processed clip is a query, and the fingerprint has to rank its original first.
4. Platform processing. Signal operations run locally with ffmpeg: MP3 and Opus at several bitrates, added noise, and changes of speed and tempo (17 in total). Opus is the codec used by most messaging and calling apps, so it is the closest case to what a platform does on upload. For redaction, ElevenLabs Scribe and Speechmatics transcribe the PII sentences with redaction on, and we replace each redacted span with a tone or cut it out.
5. Voice conversion. Each utterance is converted by ElevenLabs speech to speech and by kNN-VC, an open converter, to an unrelated voice and to my own voice.
6. Cloning. An ElevenLabs instant clone of my voice is built from the reference recordings and speaks the 20 test sentences from text. A second clone is built from watermarked reference recordings.
7. Scoring. After each operation we read the watermark, query both fingerprints and score the clip with speaker verification against my other recordings. For converted speech we also measure word error rate and pitch correlation, to confirm that the output is still usable speech.

Brackets in all tables are 95% bootstrap confidence intervals. The settings of every system are in `configs/`.

## Results
The full results are presented here

Watermark AUC is detection of watermarked against clean clips (0.5 is chance), and bit accuracy is the share of the 16 message bits recovered (0.5 is chance). Fingerprint columns are the rank-1 identification rate, which is the percentage of queries whose original ranks first of 268. Speaker score is the ECAPA cosine against my other recordings, where the strictest acceptance threshold is 0.468. Speaker scores use my own recordings only (20 clips, or 12 for redaction). The other columns use 12 to 60 clips per row.

### Platform processing

| operation | watermark AUC | watermark bit accuracy | spectral fingerprint | prosodic fingerprint | speaker score |
|---|---|---|---|---|---|
| none | 1.000 | 0.996 | 100 | 100 | 0.626 |
| MP3, 16 kbit/s | 1.000 | 1.000 | 100 | 97 | 0.460 |
| Opus, 16 kbit/s | 1.000 | 0.975 | 100 | 100 | 0.596 |
| white noise, 10 dB SNR | 0.991 | 0.684 | 100 | 93 | 0.397 |
| speed 1.1x | 0.791 | 0.511 | 0 | 93 | 0.434 |
| tempo 1.1x | 1.000 | 0.975 | 52 | 98 | 0.614 |
| redaction, spans replaced by a tone | 1.000 | 1.000 | 100 | 17 | 0.405 |
| redaction, spans cut out | 1.000 | 1.000 | 100 | 0 | 0.616 |

A speed change plays the clip faster, so it is shorter and every frequency rises by 10%. A tempo change shortens the clip and leaves the pitch where it was.

- The watermark survives compression, noise and redaction, and is lost under a speed change. It survives a tempo change of the same size, so the shift in frequency is the likely cause, which we have not tested directly. The shipped AudioSeal detector needs an alignment search first, as a delay of 0.5 ms takes its bit accuracy from 1.000 to 0.32 ([result 1](docs/results.md)).
- The spectral fingerprint finds the original in every row except the changes of speed and tempo. The prosodic fingerprint is the reverse, and fails only under redaction.
- After redaction removes half the audio, the watermark's per-sample output is 0.99 outside the edited spans and 0.01 inside them, so it also shows where the clip was edited ([result 7](docs/results.md)).

### The removal attack

The removal attacker re-voices a watermarked recording with a voice converter.

| conversion | watermark AUC | watermark bit accuracy | spectral fingerprint | prosodic fingerprint | speaker score |
|---|---|---|---|---|---|
| ElevenLabs, to another voice | 0.527 | 0.511 | 5 | 88 | 0.168 |
| ElevenLabs, to my clone | 0.475 | 0.537 | 40 | 80 | 0.547 |
| kNN-VC, to another voice | 0.577 | 0.514 | 0 | 80 | 0.055 |
| kNN-VC, to my voice | 0.465 | 0.503 | 30 | 65 | 0.568 |

- The watermark is at chance after conversion by either system, while word error rate is unchanged ([result 2](docs/results.md)).
- The spectral fingerprint is lost with it. The prosodic fingerprint still ranks the original first for 65% to 88% of converted clips ([result 5](docs/results.md)).
- Conversion to the speaker's own voice keeps the speaker score above the acceptance threshold, so the output is a recording of the same person saying the same words with no watermark.

### The forgery attack

The forgery attacker generates new speech from a clone, so there is no original recording to compare with and the results do not fit the table above. The attack succeeds at every step.

1. The watermark does not carry into the clone. Speech from a clone built on watermarked recordings has a detection score of 0.012, against 0.007 for a clone built on clean ones and about 1 for watermarked audio ([result 3](docs/results.md)).
2. The watermark can be copied. Clone speech with the speaker's message copied onto it has a detection score of 1.000 and a bit accuracy of 1.000 ([result 4](docs/results.md)).
3. The voice check passes. Clone speech is accepted by speaker verification in 78% of trials at a false accept rate of 0.1%, and in 97% with averaged enrolment. An open spoofing countermeasure calls 85% of real speech converted to the clone real ([result 6](docs/results.md)).

The forgery matches no known recording under either fingerprint, which is the one check it fails ([result 5](docs/results.md)).

A host that checks only that a watermark is present accepts the forgery, and a host that checks only the speaker accepts the clone. The forged clip is caught by following the watermark to its record and comparing the audio with the recording the record describes, which needs a lookup and a fingerprint.

## Conclusion and implications

Audio watermarks such as AudioSeal which are embedded in the waveform are trivially stripped by voice conversion, which completely replaces this channel. A prosodic fingerprint remains, which could be used to trace the original recording. Voice cloning from text is good enough to fool speaker verification 78% of the time at a very strict threshold, and an open watermark can be trivially applied to any content, which one argument for why systems like Google's SynthID are closed-source.

From these findings follow some general recommendations:

<!-- Prosody survives, 

No single signal held against both attackers. The watermark and the spectral fingerprint follow the waveform, so they survive platform processing and are lost when a system regenerates the audio. The prosodic fingerprint follows the delivery, so it survives regeneration. Speaker verification follows the voice, so it accepts a clone. -->

For a platform that checks provenance:

- Treat a watermark as a pointer to a record and never as proof by itself. It is removed by any voice converter and copied by anyone with a public embedder, so the lookup and a comparison with the recorded original have to follow.
- Both spectral and prosodic fingerprints are useful. A spectral hash confirms a compressed or redacted copy, and a pitch-based match finds the source of a voice converted utterance.
- Do not accept speaker verification as evidence that the speaker made a recording.

For providers of watermarking and voice cloning:

- Bind the watermark message to the content, for example by storing a fingerprint in the record it points to, so that a copied watermark fails the comparison.
- Watermark at the point of generation. A speaker cannot mark a clone by marking the recordings it is built from.
- Ship a detector that searches for alignment. The message was unreadable after a 0.5 ms delay while the watermark itself was intact.

A key finding for our hypothetical speaker in the introduction: watermarking published recordings (at least with AudioSeal) does not protect the voice from being cloned, as the resulting cloned voice will sound natural, and will not bear the watermark. Registering fingerprints of those recordings would let a voice converted copy be traced.

The good news is that even an attacker who clones the speaker's voice and applies a watermark that points to a real database entry, they should not be able to actually edit a database entry, and the hash would point to a mismatched record. Although we didnt test this here, in theory as long as the listener has access to the internet to look up the provenance in the database, they should be able to verify that this is not a true recording. This shows why all three of the pillars of provenance must be used for content authenticity to be reliable.

Detailed results for each experiment are in [docs/results.md](docs/results.md).

## Limitations

 - One cloned speaker, recorded in one session on one microphone. 
 - One watermark, one verification model and countermeasures trained on 2019 attacks. 
  - Most conditions have 20 clips of 2 to 4 seconds, so intervals are wide and a difference of a few points between rows should not be read as real. 
 - The fingerprint database is small. A 16-bit message addresses 65,536 records, which is too few for a real database and leaves no spare bits for error correction. A lookup needs every bit to be right, and all 16 were recovered in 82% of clips after Opus at 16 kbit/s and in 7% after noise at 10 dB SNR, where mean bit accuracy was 0.975 and 0.684. 
 - LibriSpeech is clean read speech. 
 - Vendor models change without notice, so every result file is dated.

## Reproduce

Experiment modules are named `e1` (watermark), `e2` (speaker verification), `e3` (redaction) and `e4` (fingerprints).

```
conda create -n voicebench python=3.11 && conda activate voicebench
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e . tabulate pytest
# LibriSpeech test-clean into data/raw/librispeech/ (https://www.openslr.org/12)

pytest
python -m voicebench.experiments.e1_alignment            # local
python -m voicebench.experiments.e1_watermark            # local, about 15 minutes on one GPU
python -m voicebench.experiments.e1_watermark --local-vc # local, downloads kNN-VC through torch.hub
python -m voicebench.experiments.e2_clone_sv             # local, calibrates speaker verification

cp .env.example .env                                     # add API keys
python scripts/smoke_test.py                             # one cheap call per provider
python scripts/record.py configs/sentences_test.txt data/raw/jack/test_take1
python scripts/prepare_recordings.py
python scripts/generate_voices.py --stock-voice <id>     # then put the clone voice id in configs/e1_vc.yaml

# paid, cached after the first run
python -m voicebench.experiments.e1_watermark --vc
python -m voicebench.experiments.e1_marked_clone
python -m voicebench.experiments.e3_stt_synthetic
python -m voicebench.experiments.e3_redaction            # add --all-groups for every redaction group

# local, reading the cached responses
python -m voicebench.experiments.e1_vc_quality
python -m voicebench.experiments.e1_marked_matching_set
python -m voicebench.experiments.e1_copy_attack
python -m voicebench.experiments.e2_hardening
python -m voicebench.experiments.e2_processed_sv
python -m voicebench.experiments.e3_redaction_watermark
python -m voicebench.experiments.e4_fingerprint
```

Recordings, generated audio and cached API responses are not in the repository. With `VOICEBENCH_OFFLINE=1` a cache miss raises, so an analysis cannot spend money.

## References

- J. Collomosse and A. Parsons, "To Authenticity, and Beyond! Building safe and fair generative AI upon the three pillars of provenance", IEEE Computer Graphics and Applications 44(3), 82-90, 2024.
- J. Haitsma and T. Kalker, "A highly robust audio fingerprinting system", ISMIR 2002.
- M. Baas, B. van Niekerk and H. Kamper, "Voice conversion with just nearest neighbors", Interspeech 2023.
