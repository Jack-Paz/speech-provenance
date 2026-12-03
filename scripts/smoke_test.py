#!/usr/bin/env python3
"""One cheap call per provider to confirm keys, endpoints and response parsing.

    python scripts/smoke_test.py                 # every provider with a key in .env
    python scripts/smoke_test.py deepgram        # one provider

Sends one LibriSpeech utterance (about 5 s) to each speech-to-text API and one short
sentence to each text-to-speech API. Responses are cached, so a second run is free.
"""
import sys

from voicebench.audio import load
from voicebench.data import librispeech_utterances
from voicebench.providers.assemblyai import AssemblyAI
from voicebench.providers.base import MissingKey
from voicebench.providers.deepgram import Deepgram
from voicebench.providers.elevenlabs import ElevenLabs
from voicebench.providers.speechmatics import Speechmatics

SENTENCE = "The birch canoe slid on the smooth planks."


def show(t) -> None:
    print(f"    model={t.model} words={len(t.words)} speakers={t.speakers}")
    print(f"    text: {t.text[:100]}")


def main() -> None:
    wanted = set(sys.argv[1:])
    utt = min(librispeech_utterances(4.0, 6.0), key=lambda u: u.utt_id)
    wav = load(utt.path)
    print(f"input: {utt.utt_id} ({utt.duration:.1f} s)\n  ref: {utt.text}\n")

    steps = {
        "deepgram": [("stt", lambda c: show(c.transcribe(wav))),
                     ("tts", lambda c: print(f"    {len(c.tts(SENTENCE)) / 16000:.1f} s of audio"))],
        "assemblyai": [("stt", lambda c: show(c.transcribe(wav)))],
        "speechmatics": [("stt", lambda c: show(c.transcribe(wav)))],
        "elevenlabs": [("stt", lambda c: show(c.transcribe(wav))),
                       ("voices", lambda c: print(f"    {len(c.list_voices())} premade voices"))],
    }
    clients = {"deepgram": Deepgram, "assemblyai": AssemblyAI,
               "speechmatics": Speechmatics, "elevenlabs": ElevenLabs}
    failed = False
    for name, cls in clients.items():
        if wanted and name not in wanted:
            continue
        client = cls()
        for op, fn in steps[name]:
            print(f"{name} {op}")
            try:
                fn(client)
            except MissingKey as e:
                print(f"    skipped: {e}")
                break
            except Exception as e:
                failed = True
                print(f"    FAILED: {e}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
