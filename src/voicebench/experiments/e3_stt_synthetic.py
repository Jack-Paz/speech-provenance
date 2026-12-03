"""E3a: do recognisers transcribe synthetic versions of a speaker as well as the real one?

    python -m voicebench.experiments.e3_stt_synthetic [--providers elevenlabs speechmatics]

The same 20 sentences in six renditions: Jack's two real takes, his instant clone and a stock
voice speaking from text, and take 1 voice-converted to the clone and to the stock voice.
Each is transcribed by a local Whisper model and by the listed providers. Word error rate is
pooled over sentences, and the difference from real take 1 is a paired bootstrap over sentences.

Paid and cached. About 2 minutes of audio per provider.

Outputs: results/e3/stt_synthetic.{csv,md}.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .. import DATA, RESULTS, ROOT
from ..audio import load, wav_files
from ..metrics.speech import Whisper, word_errors
from ..providers.assemblyai import AssemblyAI
from ..providers.deepgram import Deepgram
from ..providers.elevenlabs import ElevenLabs
from ..providers.speechmatics import Speechmatics

OUT = RESULTS / "e3"
CLIENTS = {"elevenlabs": ElevenLabs, "speechmatics": Speechmatics, "deepgram": Deepgram, "assemblyai": AssemblyAI}
BASELINE = "real_take1"


def renditions() -> dict[str, list[np.ndarray]]:
    jack, gen = DATA / "processed" / "jack", DATA / "generated"
    wavs = lambda d: [load(p) for p in wav_files(d)]
    out = {"real_take1": wavs(jack / "test_take1"), "real_take2": wavs(jack / "test_take2"),
           "clone_from_text": wavs(gen / "elevenlabs_clone"), "stock_from_text": wavs(gen / "elevenlabs_stock")}
    targets = yaml.safe_load((ROOT / "configs" / "e1_vc.yaml").read_text())["targets"]
    el = ElevenLabs()
    for label, key in (("take1_converted_to_clone", "jack_clone"), ("take1_converted_to_stock", "stock_george")):
        out[label] = [el.speech_to_speech(w, targets[key]["voice_id"]) for w in out["real_take1"]]
    return out


def run(providers: list[str]) -> pd.DataFrame:
    refs = [l.strip() for l in (ROOT / "configs" / "sentences_test.txt").read_text().splitlines() if l.strip()]
    rend = renditions()
    whisper = Whisper()
    judges = {whisper.name: whisper.transcribe}
    for p in providers:
        c = CLIENTS[p]()
        judges[p] = lambda w, c=c: c.transcribe(w, diarize=False, audio_events=False).text
    rows = []
    for judge, fn in judges.items():
        for cond, wavs in rend.items():
            if judge == whisper.name:
                hyps = [fn(w) for w in wavs]
            else:
                with ThreadPoolExecutor(8) as ex:
                    hyps = list(ex.map(fn, wavs))
            for i, (ref, hyp) in enumerate(zip(refs, hyps), 1):
                err, n = word_errors(ref, hyp)
                rows.append({"judge": judge, "condition": cond, "sentence": i, "errors": err, "n_words": n, "hyp": hyp})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, n_boot: int = 5000) -> str:
    rng = np.random.default_rng(0)
    conds = list(dict.fromkeys(df["condition"]))
    lines = [
        f"# E3a recognition of real and synthetic renditions ({time.strftime('%Y-%m-%d')})",
        "",
        f"20 sentences, {df[df.condition == BASELINE].groupby('judge')['n_words'].sum().iloc[0]} reference words per "
        f"rendition. Cells are pooled word error rate, then the difference from {BASELINE} in points with a "
        "paired 95% bootstrap CI over sentences.",
        "",
        "| judge | " + " | ".join(conds) + " |",
        "|---|" + "---|" * len(conds),
    ]
    for judge, g in df.groupby("judge", sort=False):
        piv_e = g.pivot(index="sentence", columns="condition", values="errors")
        n = g[g.condition == BASELINE].set_index("sentence")["n_words"].loc[piv_e.index].to_numpy()
        idx = rng.integers(0, len(n), size=(n_boot, len(n)))
        base = piv_e[BASELINE].to_numpy()
        cells = []
        for c in conds:
            e = piv_e[c].to_numpy()
            wer = 100 * e.sum() / n.sum()
            if c == BASELINE:
                cells.append(f"{wer:.1f}%")
                continue
            d = 100 * (e[idx].sum(1) - base[idx].sum(1)) / n[idx].sum(1)
            lo, hi = np.quantile(d, [0.025, 0.975])
            cells.append(f"{wer:.1f}% ({wer - 100 * base.sum() / n.sum():+.1f} [{lo:+.1f}, {hi:+.1f}])")
        lines.append(f"| {judge} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", nargs="*", default=["elevenlabs", "speechmatics"], choices=list(CLIENTS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = run(args.providers)
    df.to_csv(OUT / "stt_synthetic.csv", index=False)
    md = summarise(df)
    (OUT / "stt_synthetic.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
