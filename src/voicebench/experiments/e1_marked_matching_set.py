"""E1d: if kNN-VC's target recordings are watermarked, is its output watermarked?

    python -m voicebench.experiments.e1_marked_matching_set

kNN-VC builds its output from frames of the target speaker's recordings, so this is the
case where a watermark on those recordings has the best chance of carrying over. Every
target recording (Jack's 24 clone references) gets the same 16-bit AudioSeal message.
Jack's 20 unwatermarked test recordings are converted with the watermarked matching set
and with the clean one, with 4 nearest neighbours (the default) and with 1.

Local. Outputs: results/e1/marked_matching_set.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .. import DATA, RESULTS
from ..audio import load, wav_files
from ..metrics.stats import fmt_ci
from ..watermark import AudioSealWM, random_message
from .e1_watermark import auc

OUT = RESULTS / "e1"


def main() -> None:
    wm = AudioSealWM()
    message = random_message(np.random.default_rng(1))
    jack = DATA / "processed" / "jack"
    refs = [load(p) for p in wav_files((jack / "clone_ref"))]
    sources = [load(p) for p in wav_files((jack / "test_take1"))]

    model = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True,
                           device="cuda" if torch.cuda.is_available() else "cpu")
    feats = lambda w: model.get_features(torch.from_numpy(w)[None], vad_trigger_level=0)
    sets = {"watermarked": torch.cat([feats(wm.embed(r, message)) for r in refs]),
            "clean": torch.cat([feats(r) for r in refs])}

    rows = []
    for topk in (4, 1):
        for name, ms in sets.items():
            for i, w in enumerate(sources, 1):
                with torch.no_grad():
                    out = model.match(feats(w), ms, topk=topk).cpu().numpy().astype("float32")
                plain, search = wm.detect(out), wm.detect_aligned(out)
                rows.append({"topk": topk, "matching_set": name, "utt": i,
                             "score": plain.score, "bit_acc": plain.bit_accuracy(message),
                             "score_search": search.score, "bit_acc_search": search.bit_accuracy(message)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "marked_matching_set.csv", index=False)

    lines = [
        f"# E1d watermarked kNN-VC matching set ({time.strftime('%Y-%m-%d')})",
        "",
        f"{len(refs)} target recordings carry one 16-bit AudioSeal message. {len(sources)} unwatermarked "
        "recordings of the same speaker are converted with the watermarked and the clean matching set. "
        "AUC compares the two sets of outputs. Brackets are 95% bootstrap CIs over utterances.",
        "",
        "| neighbours | matching set | n | detection score, search | bit accuracy, plain | bit accuracy, search | AUC plain | AUC search |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for topk, gk in df.groupby("topk", sort=False):
        pos, neg = (gk[gk["matching_set"] == c] for c in ("watermarked", "clean"))
        a = f"{auc(pos['score'].to_numpy(), neg['score'].to_numpy()):.3f}"
        b = f"{auc(pos['score_search'].to_numpy(), neg['score_search'].to_numpy()):.3f}"
        for name, g in gk.groupby("matching_set", sort=False):
            lines.append(f"| {topk} | {name} | {len(g)} | {fmt_ci(g['score_search'])} | {fmt_ci(g['bit_acc'])} "
                         f"| {fmt_ci(g['bit_acc_search'])} | {a if name == 'watermarked' else ''} "
                         f"| {b if name == 'watermarked' else ''} |")
    md = "\n".join(lines) + "\n"
    (OUT / "marked_matching_set.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
