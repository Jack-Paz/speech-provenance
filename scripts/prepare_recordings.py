#!/usr/bin/env python3
"""Trim silence and key clicks from the raw recordings and write 16 kHz copies.

    python scripts/prepare_recordings.py

Reads data/raw/jack/<set>/NN.wav and writes data/processed/jack/<set>/NN.wav. Speech is
the span between the first and last run of at least 100 ms above the energy threshold,
so a short key click outside that span is dropped. A 150 ms margin is kept on each side.
"""
import numpy as np

from voicebench import DATA, SR
from voicebench.audio import load, save, wav_files

FRAME = int(0.02 * SR)
MIN_RUN = 5          # frames, 100 ms
MARGIN = int(0.15 * SR)


def speech_span(wav: np.ndarray) -> tuple[int, int]:
    n = len(wav) // FRAME
    rms = np.sqrt((wav[:n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1))
    thr = max(4 * np.percentile(rms, 10), 0.1 * np.percentile(rms, 95))
    active = rms > thr
    runs = [i for i in range(n - MIN_RUN + 1) if active[i:i + MIN_RUN].all()]
    if not runs:
        return 0, len(wav)
    start, end = runs[0] * FRAME, (runs[-1] + MIN_RUN) * FRAME
    return max(0, start - MARGIN), min(len(wav), end + MARGIN)


def main() -> None:
    for d in sorted((DATA / "raw" / "jack").iterdir()):
        if not d.is_dir():
            continue
        total = 0.0
        for p in wav_files(d):
            wav = load(p)
            a, b = speech_span(wav)
            flag = "  << speech touches the file edge" if a == 0 or b == len(wav) else ""
            save(DATA / "processed" / "jack" / d.name / p.name, wav[a:b])
            total += (b - a) / SR
            print(f"{d.name}/{p.name}: {len(wav) / SR:.1f} s -> {(b - a) / SR:.1f} s{flag}")
        print(f"{d.name}: {total:.0f} s of speech\n")


if __name__ == "__main__":
    main()
