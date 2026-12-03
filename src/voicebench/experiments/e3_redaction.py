"""E3b: what does PII redaction leave behind?

    python -m voicebench.experiments.e3_redaction [--providers elevenlabs speechmatics]

A script of invented personal details (configs/pii_script.yaml) is spoken by each available
voice: Jack's instant clone and a stock voice from text, and Jack himself when
data/processed/jack/pii/NN.wav exists. Each clip is sent clean and with white noise at 10 dB SNR.

Two questions:
    leak rate     Of the entities the recogniser transcribed without redaction, how many are
                  still readable when redaction is switched on?
    identity      After every span the provider redacted is replaced by a tone, does speaker
                  verification still match the audio to Jack?

Redaction uses each provider's own "pii" group with no further tuning. Paid and cached.

Outputs: results/e3/redaction.csv, redaction_identity.csv, redaction.md.
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .. import DATA, RESULTS, ROOT, SR
from ..attacks import white_noise
from ..audio import load, wav_files
from ..metrics.stats import fmt_ci
from ..providers.base import Transcript
from ..providers.elevenlabs import ElevenLabs
from ..providers.speechmatics import Speechmatics
from ..speaker import Ecapa

OUT = RESULTS / "e3"
CLIENTS = {"elevenlabs": ElevenLabs, "speechmatics": Speechmatics}
PLACEHOLDER = re.compile(r"[\[{][^\]}]*[\]}]")
CONDITIONS = {"clean": lambda w: w, "noise_10dB": white_noise(10)}


def readable(entity: dict, text: str) -> bool:
    """True if any identifying part of the entity can be read in the transcript."""
    text = PLACEHOLDER.sub(" ", text.lower())
    if "digits" in entity:
        stream, d = re.sub(r"\D", "", text), entity["digits"]
        return any(d[i:i + 5] in stream for i in range(len(d) - 4))
    stream = re.sub(r"[^a-z0-9]", "", text)
    return any(w in stream for w in entity["words"])


def voices(script: list[dict]) -> dict[str, list[np.ndarray]]:
    el = ElevenLabs()
    targets = yaml.safe_load((ROOT / "configs" / "e1_vc.yaml").read_text())["targets"]
    out = {"clone_from_text": [el.tts(s["text"], targets["jack_clone"]["voice_id"]) for s in script],
           "stock_from_text": [el.tts(s["text"], targets["stock_george"]["voice_id"]) for s in script]}
    real = wav_files((DATA / "processed" / "jack" / "pii"))
    if len(real) == len(script):
        out = {"real": [load(p) for p in real], **out}
    return out


def redacted_mask(n: int, tr: Transcript) -> np.ndarray:
    """True for samples inside a span the provider redacted, padded by 50 ms each side."""
    mask = np.zeros(n, dtype=bool)
    for w in tr.words:
        if PLACEHOLDER.search(w.text):
            mask[max(0, int((w.start - 0.05) * SR)):min(n, int((w.end + 0.05) * SR))] = True
    return mask


def beep(wav: np.ndarray, tr: Transcript) -> tuple[np.ndarray, np.ndarray, float]:
    """Replace every redacted span with a 1 kHz tone.

    Returns the beeped audio, the audio with those spans cut out (what a listener who skips
    the tones is left with) and the share of the clip that was replaced.
    """
    keep = ~redacted_mask(len(wav), tr)
    out = wav.copy()
    out[~keep] = (0.1 * np.sin(2 * np.pi * 1000 * np.arange(len(wav)) / SR))[~keep]
    return out, wav[keep], 1 - keep.mean()


def run(providers: list[str], scope: bool | str = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    script = yaml.safe_load((ROOT / "configs" / "pii_script.yaml").read_text())["sentences"]
    sv = Ecapa()
    enrol = np.stack([sv.embed(load(p)) for p in wav_files((DATA / "processed" / "jack" / "test_take1"))])
    rows, ident = [], []
    for voice, wavs in voices(script).items():
        for cond, fn in CONDITIONS.items():
            clips = [fn(w) for w in wavs]
            for p in providers:
                c = CLIENTS[p]()
                with ThreadPoolExecutor(6) as ex:
                    plain = list(ex.map(lambda w: c.transcribe(w, diarize=False, audio_events=False), clips))
                    red = list(ex.map(lambda w: c.transcribe(w, diarize=False, audio_events=False, redact=scope), clips))
                rest = []
                for i, (s, w, tp, tr) in enumerate(zip(script, clips, plain, red), 1):
                    for e in s["entities"]:
                        rows.append({"provider": p, "voice": voice, "condition": cond, "sentence": i,
                                     "type": e["type"], "transcribed": readable(e, tp.text),
                                     "readable_after_redaction": readable(e, tr.text),
                                     "plain": tp.text, "redacted": tr.text})
                    beeped, cut, share = beep(w, tr)
                    rest.append(cut)
                    ident.append({"provider": p, "voice": voice, "condition": cond, "sentence": i,
                                  "share_replaced": share, "seconds_left": len(cut) / SR,
                                  "sv_original": float((enrol @ sv.embed(w)).mean()),
                                  "sv_beeped": float((enrol @ sv.embed(beeped)).mean()),
                                  "sv_cut": float((enrol @ sv.embed(cut)).mean()) if len(cut) > SR // 2 else np.nan})
                # The whole session: everything outside the redacted spans, and everything unredacted.
                for label, parts in (("session_cut", rest), ("session_original", clips)):
                    ident.append({"provider": p, "voice": voice, "condition": cond, "sentence": label,
                                  "seconds_left": sum(map(len, parts)) / SR,
                                  "sv_cut": float((enrol @ sv.embed(np.concatenate(parts))).mean())})
    return pd.DataFrame(rows), pd.DataFrame(ident)


def summarise(df: pd.DataFrame, ident: pd.DataFrame, scope_text: str = "the provider's `pii` redaction") -> str:
    n_ent = len(df.drop_duplicates(["sentence", "type"]))
    lines = [
        f"# E3b PII redaction ({time.strftime('%Y-%m-%d')})",
        "",
        f"{df['sentence'].nunique()} sentences with {n_ent} invented entities. An entity counts as transcribed "
        "if an identifying part of it is readable in the transcript without redaction, and as leaked if it is "
        f"still readable with {scope_text} on. Cells are leaked / transcribed.",
        "",
        "| provider | voice | clean | noise 10 dB |",
        "|---|---|---|---|",
    ]
    t = df[df["transcribed"]]
    cell = lambda g: f"{int(g['readable_after_redaction'].sum())} / {len(g)}"
    for (p, v), g in t.groupby(["provider", "voice"], sort=False):
        lines.append(f"| {p} | {v} | " + " | ".join(cell(g[g.condition == c]) for c in CONDITIONS) + " |")
    types = list(dict.fromkeys(df["type"]))
    lines += ["", "Leaked / transcribed by entity type, pooled over voices and conditions.", "",
              "| provider | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for p, g in t.groupby("provider", sort=False):
        lines.append(f"| {p} | " + " | ".join(cell(g[g.type == ty]) for ty in types) + " |")
    lines += ["", "Speaker verification on what redaction leaves, clean condition. Redacted spans are replaced by a tone "
              "(beeped) or removed (cut). Per-sentence scores are ECAPA cosine against Jack's enrolment recordings, "
              "mean [95% bootstrap CI over sentences]. The session columns score all 12 sentences as one recording. "
              "The thresholds from E2 are 0.332 (FAR 1%) and 0.468 (FAR 0.1%).", "",
              "| provider | voice | audio redacted | original | beeped | cut | session, original | session, cut | speech left in session |",
              "|---|---|---|---|---|---|---|---|---|"]
    clean = ident[ident.condition == "clean"]
    for (p, v), g in clean.groupby(["provider", "voice"], sort=False):
        per = g[~g["sentence"].astype(str).str.startswith("session")]
        so, sc = (g[g["sentence"] == k].iloc[0] for k in ("session_original", "session_cut"))
        lines.append(f"| {p} | {v} | {100 * per['share_replaced'].mean():.0f}% | {fmt_ci(per['sv_original'])} "
                     f"| {fmt_ci(per['sv_beeped'])} | {fmt_ci(per['sv_cut'].dropna())} "
                     f"| {so['sv_cut']:.3f} | {sc['sv_cut']:.3f} | {sc['seconds_left']:.0f} s |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", nargs="*", default=list(CLIENTS), choices=list(CLIENTS))
    ap.add_argument("--all-groups", action="store_true",
                    help="redact every category offered (ElevenLabs 'all'; Speechmatics pii, pci and health)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_all" if args.all_groups else ""
    df, ident = run(args.providers, "all" if args.all_groups else True)
    df.to_csv(OUT / f"redaction{tag}.csv", index=False)
    ident.to_csv(OUT / f"redaction_identity{tag}.csv", index=False)
    md = summarise(df, ident, "every redaction group the provider offers (ElevenLabs `all`; Speechmatics "
                   "`pii`, `pci` and `health`)" if args.all_groups else "the provider's `pii` redaction")
    (OUT / f"redaction{tag}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
