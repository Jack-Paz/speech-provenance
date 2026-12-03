"""E4: can a content fingerprint find the original recording after each operation?

    VOICEBENCH_OFFLINE=1 python -m voicebench.experiments.e4_fingerprint

A database holds the original recordings: about 200 LibriSpeech utterances, Jack's first take
of the 20 test sentences and his 12 PII recordings. Each query is a processed copy of one of
them, and the fingerprint has to rank the true original first. Queries that have no original
in the database measure false matches: Jack's second take of the same sentences, and his
clone and a stock voice speaking them from text.

Two fingerprints are compared (voicebench.fingerprint). Voice conversion output is read from
the API cache, so nothing here is paid.

Outputs: results/e4/fingerprint.{csv,md}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import DATA, RESULTS
from ..attacks import SIGNAL_ATTACKS
from ..audio import load, wav_files
from ..data import librispeech_utterances, sample_per_speaker
from ..fingerprint import prosodic_match, spectral_bits, spectral_match
from ..metrics.speech import prosody_features
from ..providers.elevenlabs import ElevenLabs
from .e1_voice_conversion import local_vc_attacks, vc_attacks
from .e1_watermark import auc, inputs
from .e3_redaction import beep

OUT = RESULTS / "e4"
SIGNAL = ("none", "mp3_16k", "opus_16k", "noise_10dB", "speed_1.1x", "tempo_1.1x")
NEGATIVE = {"real_take2": DATA / "processed" / "jack" / "test_take2",
            "clone_from_text": DATA / "generated" / "elevenlabs_clone",
            "stock_from_text": DATA / "generated" / "elevenlabs_stock"}
JOBS = 16


def database(seed: int = 0) -> dict[str, np.ndarray]:
    db = {u.utt_id: load(u.path) for u in sample_per_speaker(librispeech_utterances(), 5, seed)}
    db.update({utt_id: load(path) for utt_id, _, path in inputs(seed)})
    db.update({f"pii-{p.stem}": load(p) for p in wav_files(DATA / "processed" / "jack" / "pii")})
    return db


def queries(db: dict[str, np.ndarray], seed: int = 0) -> list[tuple[str, str, str | None, np.ndarray]]:
    """(condition, query id, id of the true original or None, audio)."""
    attacks = [a for a in SIGNAL_ATTACKS if a.name in SIGNAL] + vc_attacks() + local_vc_attacks()
    out, seen = [], {}
    for utt_id, source, _ in inputs(seed):
        seen[source] = seen.get(source, 0) + 1
        for a in attacks:
            if a.sources is not None and source not in a.sources:
                continue
            if a.max_per_source is not None and seen[source] > a.max_per_source:
                continue
            out.append((a.name, utt_id, utt_id, a.fn(db[utt_id])))
    el = ElevenLabs()
    for utt_id in [k for k in db if k.startswith("pii-")]:
        tr = el.transcribe(db[utt_id], diarize=False, audio_events=False, redact=True)
        beeped, cut, _ = beep(db[utt_id], tr)
        out += [("redaction_beeped", utt_id, utt_id, beeped), ("redaction_cut", utt_id, utt_id, cut)]
    for cond, d in NEGATIVE.items():
        out += [(cond, f"{cond}-{p.stem}", None, load(p)) for p in wav_files(d)]
    return out


def features(wav: np.ndarray) -> dict:
    return {"spectral": spectral_bits(wav), "prosodic": prosody_features(wav)[0]}


def score_query(q: dict, db_feats: dict[str, dict]) -> dict[str, dict[str, float]]:
    return {"spectral": {k: spectral_match(q["spectral"], d["spectral"]) for k, d in db_feats.items()},
            "prosodic": {k: prosodic_match(q["prosodic"], d["prosodic"]) for k, d in db_feats.items()}}


def run() -> pd.DataFrame:
    db = database()
    qs = queries(db)
    print(f"database {len(db)} recordings, {len(qs)} queries", flush=True)
    db_feats = dict(zip(db, Parallel(JOBS)(delayed(features)(w) for w in db.values())))
    q_feats = Parallel(JOBS)(delayed(features)(w) for *_, w in qs)
    scores = Parallel(JOBS)(delayed(score_query)(q, db_feats) for q in q_feats)
    rows = []
    for (cond, qid, true, _), sc in zip(qs, scores):
        row = {"condition": cond, "query": qid, "true": true}
        for fp, s in sc.items():
            s = {k: (-1.0 if np.isnan(v) else v) for k, v in s.items()}
            best = max(s, key=s.get)
            row.update({f"{fp}_best": s[best], f"{fp}_best_id": best})
            if true is not None:
                row.update({f"{fp}_true": s[true], f"{fp}_top1": best == true,
                            f"{fp}_other": max(v for k, v in s.items() if k != true)})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> str:
    pos, neg = df[df["true"].notna()], df[df["true"].isna()]
    lines = [
        f"# E4 content fingerprints ({time.strftime('%Y-%m-%d')})",
        "",
        f"Database of {df.attrs.get('n_db', 'n/a')} original recordings. Top 1 is the share of queries whose true "
        "original ranks first. Score is the match score against the true original, mean over queries, and best "
        "other is the highest score against any other recording. The spectral score is the share of fingerprint "
        "bits that agree (0.5 is chance) and the prosodic score is the log F0 correlation multiplied by the agreement of the voicing patterns (0 is unrelated). AUC compares the true "
        "match scores of the row with the best scores of the queries that have no original in the database.",
        "",
        "| operation | n | spectral top 1 | spectral score | spectral best other | spectral AUC "
        "| prosodic top 1 | prosodic score | prosodic best other | prosodic AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cond, g in pos.groupby("condition", sort=False):
        cells = []
        for fp in ("spectral", "prosodic"):
            cells += [f"{100 * g[f'{fp}_top1'].mean():.0f}%", f"{g[f'{fp}_true'].mean():.3f}",
                      f"{g[f'{fp}_other'].mean():.3f}",
                      f"{auc(g[f'{fp}_true'].to_numpy(), neg[f'{fp}_best'].to_numpy()):.3f}"]
        lines.append(f"| {cond} | {len(g)} | " + " | ".join(cells) + " |")
    lines += ["", "Queries with no original in the database. Best score is the highest match against any recording.",
              "The last column is the share whose best match is Jack's first take of the same sentence.", "",
              "| query | n | spectral best score | prosodic best score | prosodic best match is the same sentence |",
              "|---|---|---|---|---|"]
    for cond, g in neg.groupby("condition", sort=False):
        same = np.mean([b == f"jack-{q.rsplit('-', 1)[1]}" for q, b in zip(g["query"], g["prosodic_best_id"])])
        lines.append(f"| {cond} | {len(g)} | {g['spectral_best'].mean():.3f} | {g['prosodic_best'].mean():.3f} "
                     f"| {100 * same:.0f}% |")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = run()
    df.attrs["n_db"] = df.attrs.get("n_db") or len(database())
    df.to_csv(OUT / "fingerprint.csv", index=False)
    md = summarise(df)
    (OUT / "fingerprint.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
