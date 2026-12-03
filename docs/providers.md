# Provider terms, pricing and API notes

Checked against each provider's own pages on 2026-12-02. Prices are USD list prices. This is a reading of the published terms and is not legal advice.

## Terms on benchmarking

| Provider | Clause | Source |
|---|---|---|
| Deepgram | Section 2.4 forbids use "for competitive purposes, including model training, benchmarking and other competitive analysis, or developing competing models, products or services". | https://deepgram.com/terms (updated 2026-08-06) |
| AssemblyAI | Section 2.4(f) forbids use "to develop a product or service that is competitive with any AssemblyAI product or service, or engage in competitive analysis or benchmarking". The same section requires that material uploaded "for purpose of testing, evaluating, or benchmarking" is created by the customer or fully licensed. | https://www.assemblyai.com/legal/terms-of-service (effective 2026-07-01) |
| ElevenLabs | No benchmarking clause found. The Prohibited Use Policy forbids using the services "to research or develop products or services that compete with ours" and using the name or trademarks "without our written consent". | https://elevenlabs.io/terms-of-use, https://elevenlabs.io/use-policy (updated 2026-10-09) |
| Speechmatics | No benchmarking clause found. Section 4.3 forbids use "to create, train, or improve (directly or indirectly) a similar or competing product or service". The licence in Section 3.1 is granted for building integrated products, and Section 4.1 requires written approval for other uses. | https://www.speechmatics.com/legal/terms-of-service |

Deepgram lists benchmarking as an example of a competitive purpose, so an independent benchmark by a non-competitor may fall outside the clause. AssemblyAI's wording has no such qualifier. Written permission from both is needed before any result naming them is published.

## Pricing and free credit

| Provider | Free credit | Rates used here |
|---|---|---|
| ElevenLabs | Free plan: 10k credits per month, no voice cloning. Starter ($6 per month, $1 first month until 15 Dec) adds Instant Voice Cloning and 30k credits. | TTS $0.08 per 1k characters (v4, v3, Multilingual v2). Voice Changer $0.12 per minute. Scribe $0.20 per hour. |
| Deepgram | $200, no expiry, no card. | Nova-3 pre-recorded $0.0043 per minute, diarisation included. Aura-2 $0.030 per 1k characters. |
| AssemblyAI | $50. | AssemblyAI-STT-3.7 $0.21 per hour. Speaker labels $0.02 per hour. Sentiment $0.02 per hour. |
| Speechmatics | $100, valid 12 months. | Enhanced $0.75 per hour, diarisation included. TTS preview $0.011 per 1k characters. |

Expected spend for the full plan is the ElevenLabs Starter month. The other three stay inside their sign-up credit.

Speechmatics offers a 33% discount in exchange for training rights on uploaded audio. It is off by default and should stay off. AssemblyAI's terms allow it to train on customer data unless the plan has an opt-out.

## API notes

Settings sent to each provider are in `configs/providers.yaml`.

- ElevenLabs has no API for its AI Speech Classifier. The web tool at https://elevenlabs.io/ai-speech-classifier needs no login, uses the first minute of a clip, and states that it does not reliably classify Eleven v3 audio.
- ElevenLabs audio tags such as `[laughs]` and `[excited]` are inline text for `eleven_v3` and `eleven_v4`. They are the route for E3b.
- Deepgram deprecated `diarize=true` in favour of `diarize_model`.
- AssemblyAI replaced `speech_model` with the `speech_models` array.
- Speechmatics replaced `operating_point` with `model`. It has a TTS preview with four stock voices and no cloning.
- Speechmatics audio events cover applause, laughter and music. ElevenLabs Scribe tags audio events inline. Both matter for E3a.

## Speechmatics roles

The careers page on 2026-12-02 lists Senior Machine Learning Engineer (London, Cambridge) and Machine Learning Graduate (London, Cambridge). No role is titled Research.
