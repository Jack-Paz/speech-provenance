"""E1 side experiment: AudioSeal message decoding against start offset and polarity.

    python -m voicebench.experiments.e1_alignment

Prepends silence of increasing length to watermarked audio and runs the plain detector.
Output: results/e1/alignment.md.
"""
from __future__ import annotations

import time

import numpy as np

from .. import RESULTS
from ..audio import load
from ..data import librispeech_utterances, sample_per_speaker
from ..metrics.stats import fmt_ci
from ..watermark import AudioSealWM, random_message

SHIFTS = [0, 1, 2, 3, 4, 8, 16, 40, 80, 160, 240, 319, 320, 321, 480, 640, 960, 1600]


def main() -> None:
    wm = AudioSealWM()
    rng = np.random.default_rng(0)
    utts = sample_per_speaker(librispeech_utterances(), 1, 0)
    acc = {s: [] for s in SHIFTS}
    score = {s: [] for s in SHIFTS}
    inv_acc, inv_score = [], []
    for u in utts:
        message = random_message(rng)
        marked = wm.embed(load(u.path), message)
        for s in SHIFTS:
            d = wm.detect(np.concatenate([np.zeros(s, np.float32), marked]))
            acc[s].append(d.bit_accuracy(message))
            score[s].append(d.score)
        d = wm.detect(-marked)
        inv_acc.append(d.bit_accuracy(message))
        inv_score.append(d.score)

    lines = [
        f"# E1 alignment sensitivity of the AudioSeal detector ({time.strftime('%Y-%m-%d')})",
        "",
        f"{len(utts)} LibriSpeech test-clean utterances, one per speaker. Plain detector, no attack other "
        "than the stated change. Mean [95% bootstrap CI]. Chance bit accuracy is 0.5.",
        "",
        "| change | bit accuracy | detection score |",
        "|---|---|---|",
    ]
    for s in SHIFTS:
        lines.append(f"| delay {s} samples ({1000 * s / 16000:.2f} ms) | {fmt_ci(acc[s])} | {fmt_ci(score[s])} |")
    lines.append(f"| polarity inverted | {fmt_ci(inv_acc)} | {fmt_ci(inv_score)} |")
    out = RESULTS / "e1" / "alignment.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
