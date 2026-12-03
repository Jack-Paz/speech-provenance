#!/usr/bin/env python3
"""Clone Jack's voice and synthesise the 20 test sentences in each condition.

    python scripts/generate_voices.py --stock-voice <elevenlabs_voice_id>

Writes data/generated/<condition>/NN.wav for:
    elevenlabs_clone   instant voice clone built from data/processed/jack/clone_ref
    elevenlabs_stock   an ElevenLabs premade voice (impostor baseline)
    deepgram_stock     a Deepgram Aura voice (impostor baseline)

Paid and cached. About 900 characters per condition. The clone is built only from
Jack's own recordings, which he made for this purpose (see CONSENT.md).
"""
import argparse

from voicebench import DATA, ROOT
from voicebench.audio import load, save, wav_files
from voicebench.providers.base import MissingKey
from voicebench.providers.deepgram import Deepgram
from voicebench.providers.elevenlabs import ElevenLabs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-voice", help="ElevenLabs premade voice id for the impostor baseline")
    args = ap.parse_args()

    sentences = [l.strip() for l in (ROOT / "configs" / "sentences_test.txt").read_text().splitlines() if l.strip()]
    gen = DATA / "generated"

    def write(cond: str, synth) -> None:
        for i, text in enumerate(sentences, 1):
            save(gen / cond / f"{i:02d}.wav", synth(text))
        print(f"{cond}: {len(sentences)} files")

    try:
        el = ElevenLabs()
        refs = wav_files((DATA / "processed" / "jack" / "clone_ref"))
        if not refs:
            raise SystemExit("No reference recordings in data/processed/jack/clone_ref. Run scripts/record.py first.")
        clone_id = el.clone_voice("voicebench-jack", [load(p) for p in refs])
        print(f"clone voice id: {clone_id}")
        write("elevenlabs_clone", lambda t: el.tts(t, clone_id))
        if args.stock_voice:
            write("elevenlabs_stock", lambda t: el.tts(t, args.stock_voice))
    except MissingKey as e:
        print(f"skipping ElevenLabs: {e}")

    try:
        dg = Deepgram()
        write("deepgram_stock", dg.tts)
    except MissingKey as e:
        print(f"skipping Deepgram: {e}")


if __name__ == "__main__":
    main()
