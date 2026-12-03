"""E1: does an AudioSeal watermark survive signal attacks and commercial voice conversion?

    python -m voicebench.experiments.e1_watermark            # signal attacks only (local, free)
    python -m voicebench.experiments.e1_watermark --vc       # add ElevenLabs speech-to-speech (paid, cached)

Every utterance is processed twice per attack, once watermarked and once clean. The clean
pass gives the detector's false positive rate and the empirical chance level of bit
accuracy under the same attack, so a surviving watermark is distinguishable from a
detector that fires on everything.

Outputs: results/e1/rows.csv (one row per utterance and attack) and results/e1/summary.md.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .. import DATA, RESULTS
from ..attacks import SIGNAL_ATTACKS, Attack
from ..audio import load, wav_files
from ..data import librispeech_utterances, sample_per_speaker
from ..metrics.quality import pesq_wb, snr_db, stoi
from ..metrics.stats import bootstrap_ci, fmt_ci
from ..watermark import AudioSealWM, random_message

OUT = RESULTS / "e1"


def inputs(seed: int) -> list[tuple[str, str, object]]:
    """(utt_id, source, path) for one LibriSpeech utterance per speaker plus Jack's recordings."""
    items = [(u.utt_id, "librispeech", u.path)
             for u in sample_per_speaker(librispeech_utterances(), 1, seed)]
    jack = DATA / "processed" / "jack" / "test_take1"
    if jack.exists():
        items += [(f"jack-{p.stem}", "jack", p) for p in wav_files(jack)]
    return items


def run(attacks: list[Attack], seed: int = 0) -> pd.DataFrame:
    wm = AudioSealWM()
    rng = np.random.default_rng(seed)
    rows = []
    seen: dict[str, int] = {}
    for utt_id, source, path in inputs(seed):
        seen[source] = seen.get(source, 0) + 1
        clean = load(path)
        message = random_message(rng)
        marked = wm.embed(clean, message)
        base = {"utt_id": utt_id, "source": source, "seconds": len(clean) / 16000,
                "wm_pesq": pesq_wb(clean, marked), "wm_snr_db": snr_db(clean, marked)}
        for atk in attacks:
            if atk.sources is not None and source not in atk.sources:
                continue
            if atk.max_per_source is not None and seen[source] > atk.max_per_source:
                continue
            a_marked, a_clean = atk.fn(marked), atk.fn(clean)
            d_marked, d_clean = wm.detect(a_marked), wm.detect(a_clean)
            s_marked, s_clean = wm.detect_aligned(a_marked), wm.detect_aligned(a_clean)
            rows.append({
                **base, "attack": atk.name,
                "score_marked": d_marked.score,
                "score_clean": d_clean.score,
                "bit_acc_marked": d_marked.bit_accuracy(message),
                "bit_acc_clean": d_clean.bit_accuracy(message),
                "score_marked_search": s_marked.score,
                "score_clean_search": s_clean.score,
                "bit_acc_marked_search": s_marked.bit_accuracy(message),
                "bit_acc_clean_search": s_clean.bit_accuracy(message),
                "pesq": pesq_wb(marked, a_marked) if atk.aligned else np.nan,
                "stoi": stoi(marked, a_marked) if atk.aligned else np.nan,
            })
    return pd.DataFrame(rows)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a watermarked clip scores above a clean one (ties count half)."""
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def summarise(df: pd.DataFrame) -> str:
    order = list(dict.fromkeys(df["attack"]))
    lines = [
        "| attack | n | AUC, plain | bit acc, plain | AUC, search | bit acc, search "
        "| bit acc, clean audio, search (chance) | PESQ | STOI |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in order:
        g = df[df["attack"] == name]
        lines.append(
            f"| {name} | {len(g)} "
            f"| {auc(g['score_marked'].to_numpy(), g['score_clean'].to_numpy()):.3f} "
            f"| {fmt_ci(g['bit_acc_marked'])} "
            f"| {auc(g['score_marked_search'].to_numpy(), g['score_clean_search'].to_numpy()):.3f} "
            f"| {fmt_ci(g['bit_acc_marked_search'])} | {fmt_ci(g['bit_acc_clean_search'])} "
            f"| {fmt_ci(g['pesq'], 2)} | {fmt_ci(g['stoi'], 2)} |")
    first = df.drop_duplicates("utt_id")
    p, plo, phi = bootstrap_ci(first["wm_pesq"])
    s, slo, shi = bootstrap_ci(first["wm_snr_db"])
    header = [
        f"# E1 watermark survival ({time.strftime('%Y-%m-%d')})",
        "",
        f"Utterances: {len(first)} ({first['source'].value_counts().to_dict()}), "
        f"mean length {first['seconds'].mean():.1f} s. Watermark: AudioSeal 16-bit, random message per utterance.",
        f"Watermarked vs clean audio: PESQ {p:.2f} [{plo:.2f}, {phi:.2f}], SNR {s:.1f} dB [{slo:.1f}, {shi:.1f}].",
        "",
        "Bit accuracy, PESQ and STOI are mean [95% bootstrap CI over utterances]. AUC is the probability "
        "that a watermarked clip gets a higher detection score than a clean clip under the same attack. "
        "The plain detector is AudioSeal as shipped. The search detector tries 160 start offsets and both "
        "polarities and reads the message from the candidate with the most confident bits. PESQ and STOI compare the "
        "attacked watermarked audio with the unattacked watermarked audio and are n/a for attacks that "
        "change timing.",
        "",
    ]
    return "\n".join(header + lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", action="store_true", help="include ElevenLabs speech-to-speech (paid)")
    ap.add_argument("--local-vc", action="store_true",
                    help="run only the open kNN-VC converter (local, free) and write *_local_vc files")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tag = ""
    if args.local_vc:
        from .e1_voice_conversion import local_vc_attacks
        attacks, tag = [SIGNAL_ATTACKS[0]] + local_vc_attacks(), "_local_vc"
    else:
        attacks = list(SIGNAL_ATTACKS)
    if args.vc:
        from .e1_voice_conversion import vc_attacks
        attacks += vc_attacks()

    OUT.mkdir(parents=True, exist_ok=True)
    df = run(attacks, args.seed)
    df.to_csv(OUT / f"rows{tag}.csv", index=False)
    summary = summarise(df)
    (OUT / f"summary{tag}.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
