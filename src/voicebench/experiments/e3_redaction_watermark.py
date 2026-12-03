"""E3c: what happens to a watermark when the audio is redacted?

    VOICEBENCH_OFFLINE=1 python -m voicebench.experiments.e3_redaction_watermark

Each clip of the PII script is watermarked with a random 16-bit AudioSeal message and then
redacted with the spans from e3_redaction (read from the cache, no new API calls). Redacted
spans are either replaced by a tone (beeped) or removed (cut). Measured:
    detection and message   on the redacted file, plain and search detectors
    localisation            whether the per-sample detector output marks the beeped spans,
                            as AUC between samples outside and inside them

Clean audio through the same edits gives the false positive level.

Outputs: results/e3/redaction_watermark.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yaml

from .. import RESULTS, ROOT
from ..metrics.stats import fmt_ci
from ..watermark import AudioSealWM, random_message
from .e1_watermark import auc
from .e3_redaction import CLIENTS, beep, redacted_mask, voices

OUT = RESULTS / "e3"


def main() -> None:
    script = yaml.safe_load((ROOT / "configs" / "pii_script.yaml").read_text())["sentences"]
    wm, rng = AudioSealWM(), np.random.default_rng(0)
    rows = []
    for voice, wavs in voices(script).items():
        for i, clean in enumerate(wavs, 1):
            message = random_message(rng)
            marked = wm.embed(clean, message)
            for p, cls in CLIENTS.items():
                tr = cls().transcribe(clean, diarize=False, audio_events=False, redact=True)
                mask = redacted_mask(len(clean), tr)
                if not mask.any():
                    continue
                edits = {"untouched": (marked, clean)}
                for name, k in (("beeped", 0), ("cut", 1)):
                    edits[name] = (beep(marked, tr)[k], beep(clean, tr)[k])
                for edit, (m, c) in edits.items():
                    dm, dc, sm = wm.detect(m), wm.detect(c), wm.detect_aligned(m)
                    row = {"provider": p, "voice": voice, "sentence": i, "edit": edit, "share_redacted": mask.mean(),
                           "score_marked": dm.score, "score_clean": dc.score,
                           "bit_acc": dm.bit_accuracy(message), "bit_acc_search": sm.bit_accuracy(message)}
                    if edit == "beeped":
                        probs = wm.sample_probs(m)[:len(mask)]
                        row.update(prob_outside=probs[~mask[:len(probs)]].mean(), prob_inside=probs[mask[:len(probs)]].mean(),
                                   localisation_auc=auc(probs[~mask[:len(probs)]][::50], probs[mask[:len(probs)]][::50]))
                    rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "redaction_watermark.csv", index=False)

    lines = [
        f"# E3c watermark under redaction ({time.strftime('%Y-%m-%d')})",
        "",
        f"{df[['voice', 'sentence']].drop_duplicates().shape[0]} clips, pooled over voices. Redacted spans cover "
        f"{100 * df['share_redacted'].mean():.0f}% of each clip on average. Detection AUC compares watermarked and clean "
        "files under the same edit. Brackets are 95% bootstrap CIs over clips.",
        "",
        "| spans from | edit | n | detection AUC | detection score | bit accuracy, plain | bit accuracy, search |",
        "|---|---|---|---|---|---|---|",
    ]
    for (p, e), g in df.groupby(["provider", "edit"], sort=False):
        lines.append(f"| {p} | {e} | {len(g)} | {auc(g['score_marked'].to_numpy(), g['score_clean'].to_numpy()):.3f} "
                     f"| {fmt_ci(g['score_marked'])} | {fmt_ci(g['bit_acc'])} | {fmt_ci(g['bit_acc_search'])} |")
    lines += ["", "Per-sample detector output on the beeped files.", "",
              "| spans from | n | probability outside redacted spans | inside | AUC, outside against inside |", "|---|---|---|---|---|"]
    for p, g in df[df["edit"] == "beeped"].groupby("provider", sort=False):
        lines.append(f"| {p} | {len(g)} | {fmt_ci(g['prob_outside'])} | {fmt_ci(g['prob_inside'])} | {fmt_ci(g['localisation_auc'])} |")
    md = "\n".join(lines) + "\n"
    (OUT / "redaction_watermark.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
