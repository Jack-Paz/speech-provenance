"""E2c: speaker verification score after each operation, on one footing.

    VOICEBENCH_OFFLINE=1 python -m voicebench.experiments.e2_processed_sv

Jack's first take of 20 sentences is put through each signal operation and each voice
converter. Every output is scored against his 19 first-take recordings of the other sentences
(mean ECAPA cosine), so the same enrolment applies to every row. His second take and his
clone speaking from text are scored the same way. Conversions are read from the cache.

Outputs: results/e2/processed_sv.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import DATA, RESULTS
from ..attacks import SIGNAL_ATTACKS
from ..audio import load, wav_files
from ..metrics.stats import fmt_ci
from ..speaker import Ecapa
from .e1_voice_conversion import local_vc_attacks, vc_attacks

OUT = RESULTS / "e2"
SIGNAL = ("none", "mp3_16k", "opus_16k", "noise_10dB", "speed_1.1x", "tempo_1.1x")


def main() -> None:
    sv = Ecapa()
    take1 = [load(p) for p in wav_files(DATA / "processed" / "jack" / "test_take1")]
    enrol = np.stack([sv.embed(w) for w in take1])
    conds = {a.name: [a.fn(w) for w in take1]
             for a in [a for a in SIGNAL_ATTACKS if a.name in SIGNAL] + vc_attacks() + local_vc_attacks()
             if a.sources is None or "jack" in a.sources}
    conds["real_take2"] = [load(p) for p in wav_files(DATA / "processed" / "jack" / "test_take2")]
    conds["clone_from_text"] = [load(p) for p in wav_files(DATA / "generated" / "elevenlabs_clone")]
    rows = []
    for cond, wavs in conds.items():
        for i, w in enumerate(wavs):
            others = np.delete(enrol, i, axis=0)
            rows.append({"condition": cond, "sentence": i + 1, "score": float((others @ sv.embed(w)).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "processed_sv.csv", index=False)
    lines = [f"# E2c speaker verification after each operation ({time.strftime('%Y-%m-%d')})", "",
             "Mean ECAPA cosine against Jack's first-take recordings of the other 19 sentences. "
             "Brackets are 95% bootstrap CIs over the 20 clips. The row `none` is first-take audio scored "
             "against the same session. The single-utterance thresholds are 0.332 (FAR 1%) and 0.468 (FAR 0.1%).",
             "", "| audio | n | score | share of clips above 0.468 |", "|---|---|---|---|"]
    for cond, g in df.groupby("condition", sort=False):
        lines.append(f"| {cond} | {len(g)} | {fmt_ci(g['score'])} | {100 * (g['score'] >= 0.468).mean():.0f}% |")
    md = "\n".join(lines) + "\n"
    (OUT / "processed_sv.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
