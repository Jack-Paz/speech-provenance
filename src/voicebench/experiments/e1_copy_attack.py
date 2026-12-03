"""E1e: can an attacker put a speaker's watermark on speech the speaker never said?

    python -m voicebench.experiments.e1_copy_attack

The speaker watermarks every recording with their own 16-bit message. The attacker holds one
watermarked recording and an instant clone of the speaker. AudioSeal's generator and detector
are public, so the attacker reads the message with the detector and embeds it into the
clone's speech with the generator.

Each of Jack's 20 recordings gets a random message. The message read from recording i is
embedded into clone clip i, and the forged clip is scored against the true message.

Local. Outputs: results/e1/copy_attack.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import DATA, RESULTS
from ..audio import load, wav_files
from ..metrics.stats import fmt_ci
from ..watermark import AudioSealWM, random_message

OUT = RESULTS / "e1"


def main() -> None:
    wm, rng = AudioSealWM(), np.random.default_rng(0)
    real = [load(p) for p in wav_files(DATA / "processed" / "jack" / "test_take1")]
    clone = [load(p) for p in wav_files(DATA / "generated" / "elevenlabs_clone")]
    rows = []
    for i, (r, c) in enumerate(zip(real, clone), 1):
        message = random_message(rng)
        read = (wm.detect(wm.embed(r, message)).bit_probs > 0.5).astype(int)
        for cond, w in (("clone speech, untouched", c), ("clone speech, message copied", wm.embed(c, read))):
            d = wm.detect(w)
            rows.append({"utt": i, "condition": cond, "bits_read_correctly": float((read == message).mean()),
                         "score": d.score, "bit_acc": d.bit_accuracy(message)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "copy_attack.csv", index=False)
    lines = [
        f"# E1e copying a watermark onto clone speech ({time.strftime('%Y-%m-%d')})",
        "",
        f"{len(real)} recordings, each with a random 16-bit message. The attacker read "
        f"{100 * df['bits_read_correctly'].mean():.0f}% of message bits correctly from one watermarked recording. "
        "Bit accuracy is against the speaker's true message. Brackets are 95% bootstrap CIs over clips.",
        "",
        "| audio | n | detection score | bit accuracy |",
        "|---|---|---|---|",
    ]
    for cond, g in df.groupby("condition", sort=False):
        lines.append(f"| {cond} | {len(g)} | {fmt_ci(g['score'])} | {fmt_ci(g['bit_acc'])} |")
    md = "\n".join(lines) + "\n"
    (OUT / "copy_attack.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
