"""E2: would open speaker verification accept a commercial clone of Jack's voice as Jack?

    python -m voicebench.experiments.e2_clone_sv

Step 1 (local, free) calibrates ECAPA-TDNN on LibriSpeech test-clean: EER and the
thresholds at fixed false accept rates. Step 2 scores Jack's recordings against each
condition found under data/generated/ (clone, stock voices) at those thresholds, and
runs when the recordings exist.

Layout expected for step 2:
    data/processed/jack/test_take1/NN.wav     enrolment (real)
    data/processed/jack/test_take2/NN.wav     genuine trials (real, second take)
    data/generated/<condition>/NN.wav   e.g. elevenlabs_clone, elevenlabs_stock, deepgram_stock

Outputs: results/e2/calibration.json, results/e2/scores.csv, results/e2/summary.md.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import DATA, RESULTS
from ..audio import load, wav_files
from ..data import librispeech_utterances, sample_per_speaker
from ..metrics.stats import accept_rate, bootstrap_ci, eer, threshold_at_far
from ..speaker import Ecapa, cosine_matrix

OUT = RESULTS / "e2"
FARS = [0.01, 0.001]
# Conditions left out of the published tables until the provider confirms it may be named
# (see docs/providers.md).
HELD = {"deepgram_stock"}


def trial_scores(emb: np.ndarray, spk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target and non-target cosine scores over all unordered utterance pairs."""
    s = cosine_matrix(emb, emb)
    iu = np.triu_indices(len(emb), k=1)
    same = (spk[:, None] == spk[None, :])[iu]
    return s[iu][same], s[iu][~same]


def calibrate(model: Ecapa, n_per_speaker: int = 5, seed: int = 0, n_boot: int = 1000) -> dict:
    utts = sample_per_speaker(librispeech_utterances(), n_per_speaker, seed)
    emb = np.stack([model.embed(load(u.path)) for u in utts])
    spk = np.array([u.speaker for u in utts])
    tgt, non = trial_scores(emb, spk)
    e, thr = eer(tgt, non)

    # Trials that share a speaker are correlated, so the CI resamples speakers, not trials.
    rng = np.random.default_rng(seed)
    speakers = np.unique(spk)
    # A speaker drawn twice contributes its target trials twice. Pairs between two copies of
    # one speaker are neither target nor non-target trials and are left out.
    scores = cosine_matrix(emb, emb)
    boots = []
    for _ in range(n_boot):
        draw = rng.choice(speakers, size=len(speakers), replace=True)
        idx = np.concatenate([np.flatnonzero(spk == s) for s in draw])
        copy = np.concatenate([np.full((spk == s).sum(), i) for i, s in enumerate(draw)])
        iu = np.triu_indices(len(idx), k=1)
        s_b = scores[np.ix_(idx, idx)][iu]
        same_copy = (copy[:, None] == copy[None, :])[iu]
        diff_speaker = (spk[idx][:, None] != spk[idx][None, :])[iu]
        boots.append(eer(s_b[same_copy], s_b[diff_speaker])[0])
    lo, hi = np.quantile(boots, [0.025, 0.975])

    return {
        "model": model.name,
        "date": time.strftime("%Y-%m-%d"),
        "calibration_set": "LibriSpeech test-clean",
        "n_speakers": int(len(speakers)), "n_utterances": int(len(utts)),
        "n_target_trials": int(len(tgt)), "n_nontarget_trials": int(len(non)),
        "eer": e, "eer_ci": [float(lo), float(hi)],
        "thresholds": {"eer": thr, **{f"far_{f}": threshold_at_far(non, f) for f in FARS}},
        "frr_at_threshold": {f"far_{f}": 1 - accept_rate(tgt, threshold_at_far(non, f)) for f in FARS},
        "target_mean": float(tgt.mean()), "nontarget_mean": float(non.mean()),
        "_embeddings": emb, "_speakers": spk,
    }


def embed_dir(model: Ecapa, d) -> dict[str, np.ndarray]:
    return {p.stem: model.embed(load(p)) for p in wav_files(d)}


def score_jack(model: Ecapa, cal: dict) -> pd.DataFrame | None:
    enrol_dir = DATA / "processed" / "jack" / "test_take1"
    if not enrol_dir.exists():
        return None
    enrol = embed_dir(model, enrol_dir)
    conditions = {"real_take2": DATA / "processed" / "jack" / "test_take2"}
    gen = DATA / "generated"
    if gen.exists():
        conditions.update({d.name: d for d in sorted(gen.iterdir()) if d.is_dir() and d.name not in HELD})

    rows = []
    for cond, d in conditions.items():
        if not d.exists():
            continue
        for test_id, t in embed_dir(model, d).items():
            for enrol_id, e in enrol.items():
                rows.append({"condition": cond, "enrol": enrol_id, "test": test_id,
                             "same_text": enrol_id == test_id, "score": float(e @ t)})
    # Other real speakers against Jack's enrolment, as the impostor reference on his microphone.
    for i, (e_other, spk) in enumerate(zip(cal["_embeddings"], cal["_speakers"])):
        for enrol_id, e in enrol.items():
            rows.append({"condition": "librispeech_other", "enrol": enrol_id, "test": f"{spk}-{i}",
                         "same_text": False, "score": float(e @ e_other)})
    return pd.DataFrame(rows)


def summarise(cal: dict, scores: pd.DataFrame | None) -> str:
    t = cal["thresholds"]
    lines = [
        f"# E2 speaker verification ({cal['date']})",
        "",
        f"Judge: {cal['model']}, cosine scoring. Calibration: {cal['calibration_set']}, "
        f"{cal['n_speakers']} speakers, {cal['n_utterances']} utterances, "
        f"{cal['n_target_trials']} target and {cal['n_nontarget_trials']} non-target trials.",
        f"EER {100 * cal['eer']:.2f}% [{100 * cal['eer_ci'][0]:.2f}, {100 * cal['eer_ci'][1]:.2f}] "
        "(95% bootstrap CI over speakers).",
        "",
        "| operating point | threshold | false reject rate on calibration set |",
        "|---|---|---|",
        f"| EER | {t['eer']:.3f} | {100 * cal['eer']:.2f}% |",
    ]
    for f in FARS:
        lines.append(f"| FAR {100 * f:g}% | {t[f'far_{f}']:.3f} | {100 * cal['frr_at_threshold'][f'far_{f}']:.2f}% |")
    lines.append("")
    if scores is None:
        lines.append("Jack's recordings are not present yet, so no clone trials have been scored.")
        return "\n".join(lines) + "\n"

    lines += [
        "Trials against Jack's enrolment recordings (take 1). Accept rate is the share of trials at or "
        "above each threshold. CIs resample test utterances.",
        "",
        "| condition | test utts | trials | score | accept @EER | accept @FAR 1% | accept @FAR 0.1% |",
        "|---|---|---|---|---|---|---|",
    ]
    for cond, g in scores.groupby("condition", sort=False):
        per_test = g.groupby("test")["score"].mean()
        m, lo, hi = bootstrap_ci(per_test)
        acc = [accept_rate(g["score"], t[k]) for k in ("eer", "far_0.01", "far_0.001")]
        lines.append(f"| {cond} | {g['test'].nunique()} | {len(g)} | {m:.3f} [{lo:.3f}, {hi:.3f}] "
                     f"| {acc[0]:.2f} | {acc[1]:.2f} | {acc[2]:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = Ecapa()
    cal = calibrate(model)
    scores = score_jack(model, cal)
    if scores is not None:
        scores.to_csv(OUT / "scores.csv", index=False)
    (OUT / "calibration.json").write_text(
        json.dumps({k: v for k, v in cal.items() if not k.startswith("_")}, indent=2))
    summary = summarise(cal, scores)
    (OUT / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
