"""E1: did the speech survive the voice conversion that removed the watermark?

    VOICEBENCH_OFFLINE=1 python -m voicebench.experiments.e1_vc_quality

Rebuilds the watermarked inputs of `e1_watermark --vc` and reads the converted audio from
the cache. For each utterance and target it measures:
    word error rate   local Whisper against the reference text, before and after conversion
    F0 correlation    log F0 of input and output after time alignment
    speaker cosine    ECAPA similarity of output to input (did the voice change?)
    duration ratio    output length over input length

A shuffled pairing gives the F0 correlation expected from two unrelated utterances.

Outputs: results/e1/vc_quality.csv and results/e1/vc_quality.md.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import RESULTS, ROOT
from ..audio import load
from ..data import librispeech_utterances
from ..metrics.speech import Whisper, f0_correlation, word_errors
from ..metrics.stats import bootstrap_ci, fmt_ci
from ..speaker import Ecapa
from ..watermark import AudioSealWM, random_message
from .e1_voice_conversion import local_vc_attacks, vc_attacks
from .e1_watermark import inputs

OUT = RESULTS / "e1"


def reference_texts() -> dict[str, str]:
    texts = {u.utt_id: u.text for u in librispeech_utterances()}
    lines = [l.strip() for l in (ROOT / "configs" / "sentences_test.txt").read_text().splitlines() if l.strip()]
    texts.update({f"jack-{i:02d}": t for i, t in enumerate(lines, 1)})
    return texts


def run(seed: int = 0, local: bool = False) -> pd.DataFrame:
    wm, asr, sv = AudioSealWM(), Whisper(), Ecapa()
    texts = reference_texts()
    attacks = local_vc_attacks() if local else vc_attacks()
    rng = np.random.default_rng(seed)
    seen: dict[str, int] = {}
    rows, kept = [], []
    for utt_id, source, path in inputs(seed):
        seen[source] = seen.get(source, 0) + 1
        clean = load(path)
        marked = wm.embed(clean, random_message(rng))  # same message sequence as e1_watermark
        todo = [a for a in attacks if source in a.sources
                and (a.max_per_source is None or seen[source] <= a.max_per_source)]
        if not todo:
            continue
        err_in, n_words = word_errors(texts[utt_id], asr.transcribe(marked))
        e_in = sv.embed(marked)
        for atk in todo:
            out = atk.fn(marked)
            err_out, _ = word_errors(texts[utt_id], asr.transcribe(out))
            r, frames = f0_correlation(marked, out)
            rows.append({"utt_id": utt_id, "source": source, "attack": atk.name, "n_words": n_words,
                         "errors_in": err_in, "errors_out": err_out, "f0_corr": r, "f0_frames": frames,
                         "speaker_cosine": float(e_in @ sv.embed(out)),
                         "duration_ratio": len(out) / len(marked)})
            kept.append((atk.name, marked, out))
    df = pd.DataFrame(rows)

    # Chance level for F0 correlation: each output against a different utterance's input.
    shuffled = []
    for name in df["attack"].unique():
        pairs = [(m, o) for n, m, o in kept if n == name]
        shuffled += [f0_correlation(pairs[(i + 1) % len(pairs)][0], o)[0] for i, (_, o) in enumerate(pairs)]
    df["f0_corr_shuffled"] = shuffled
    return df


def pooled_wer(g: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    e, n = g[col].to_numpy(), g["n_words"].to_numpy()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = e[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return f"{100 * e.sum() / n.sum():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def summarise(df: pd.DataFrame, asr_name: str) -> str:
    lines = [
        f"# E1 voice conversion quality ({time.strftime('%Y-%m-%d')})",
        "",
        f"Word error rate is pooled over utterances and scored by {asr_name} against the reference text. "
        "F0 correlation is the Pearson correlation of log F0 between input and output after time "
        "alignment, and the shuffled column pairs each output with a different input. Speaker cosine is "
        "ECAPA similarity between output and input. Brackets are 95% bootstrap CIs over utterances.",
        "",
        "| target | n | WER, input | WER, converted | F0 correlation | F0 correlation, shuffled "
        "| speaker cosine to input | duration ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, g in df.groupby("attack", sort=False):
        lines.append(f"| {name} | {len(g)} | {pooled_wer(g, 'errors_in')} | {pooled_wer(g, 'errors_out')} "
                     f"| {fmt_ci(g['f0_corr'].dropna(), 2)} | {fmt_ci(g['f0_corr_shuffled'].dropna(), 2)} "
                     f"| {fmt_ci(g['speaker_cosine'], 2)} | {fmt_ci(g['duration_ratio'], 3)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="score the open kNN-VC converter instead of ElevenLabs")
    args = ap.parse_args()
    tag = "_local_vc" if args.local else ""
    OUT.mkdir(parents=True, exist_ok=True)
    df = run(local=args.local)
    df.to_csv(OUT / f"vc_quality{tag}.csv", index=False)
    md = summarise(df, "faster-whisper medium")
    (OUT / f"vc_quality{tag}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
