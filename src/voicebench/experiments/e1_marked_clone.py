"""E1c: if the reference recordings are watermarked before cloning, is the clone's speech watermarked?

    python -m voicebench.experiments.e1_marked_clone

Every clone reference recording gets the same 16-bit AudioSeal message. A second instant clone
is built from the watermarked recordings and speaks the 20 test sentences. Its output is
compared with the output of the clone built from the clean recordings (data/generated/
elevenlabs_clone), which is the negative class. Speaker similarity to Jack's enrolment
recordings checks that the watermark did not change the clone itself.

Paid and cached: one voice clone and about 900 characters of speech.

Outputs: data/generated_extra/elevenlabs_clone_wmref/, results/e1/marked_clone.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import DATA, RESULTS, ROOT
from ..audio import load, save, wav_files
from ..metrics.stats import fmt_ci
from ..providers.elevenlabs import ElevenLabs
from ..speaker import Ecapa
from ..watermark import AudioSealWM, random_message
from .e1_watermark import auc

OUT = RESULTS / "e1"
MARKED = DATA / "generated_extra" / "elevenlabs_clone_wmref"
CLEAN = DATA / "generated" / "elevenlabs_clone"


def main() -> None:
    wm, sv, el = AudioSealWM(), Ecapa(), ElevenLabs()
    message = random_message(np.random.default_rng(1))
    refs = [load(p) for p in wav_files((DATA / "processed" / "jack" / "clone_ref"))]
    marked_refs = [wm.embed(r, message) for r in refs]
    ref_acc = [wm.detect(r).bit_accuracy(message) for r in marked_refs]

    voice_id = el.clone_voice("voicebench-jack-wmref", marked_refs)
    sentences = [l.strip() for l in (ROOT / "configs" / "sentences_test.txt").read_text().splitlines() if l.strip()]
    for i, text in enumerate(sentences, 1):
        save(MARKED / f"{i:02d}.wav", el.tts(text, voice_id))

    enrol = np.stack([sv.embed(load(p)) for p in wav_files((DATA / "processed" / "jack" / "test_take1"))])
    rows = []
    for cond, d in (("clone_from_watermarked", MARKED), ("clone_from_clean", CLEAN)):
        for p in wav_files(d):
            w = load(p)
            plain, search = wm.detect(w), wm.detect_aligned(w)
            rows.append({"condition": cond, "utt": p.stem,
                         "score": plain.score, "bit_acc": plain.bit_accuracy(message),
                         "score_search": search.score, "bit_acc_search": search.bit_accuracy(message),
                         "sv_score": float((enrol @ sv.embed(w)).mean())})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "marked_clone.csv", index=False)

    pos, neg = (df[df["condition"] == c] for c in ("clone_from_watermarked", "clone_from_clean"))
    lines = [
        f"# E1c watermarked clone reference ({time.strftime('%Y-%m-%d')})",
        "",
        f"{len(refs)} reference recordings carry one 16-bit AudioSeal message (bit accuracy on the "
        f"recordings before upload {np.mean(ref_acc):.3f}). Each clone speaks the same {len(sentences)} sentences. "
        f"Detection AUC, clone from watermarked against clone from clean: plain "
        f"{auc(pos['score'].to_numpy(), neg['score'].to_numpy()):.3f}, search "
        f"{auc(pos['score_search'].to_numpy(), neg['score_search'].to_numpy()):.3f}.",
        "",
        "| clone built from | n | detection score, search | bit accuracy, plain | bit accuracy, search | ECAPA score to Jack |",
        "|---|---|---|---|---|---|",
    ]
    for cond, g in df.groupby("condition", sort=False):
        lines.append(f"| {cond} | {len(g)} | {fmt_ci(g['score_search'])} | {fmt_ci(g['bit_acc'])} "
                     f"| {fmt_ci(g['bit_acc_search'])} | {fmt_ci(g['sv_score'])} |")
    md = "\n".join(lines) + "\n"
    (OUT / "marked_clone.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
