"""E2 hardening: averaged enrolment and an open spoofing countermeasure.

    VOICEBENCH_OFFLINE=1 python -m voicebench.experiments.e2_hardening

Part 1, averaged enrolment. A deployed system enrols a speaker from several utterances. Here
the enrolment model is the mean ECAPA embedding of 4 utterances. Thresholds are recalibrated
for that on LibriSpeech (4 enrol, 1 held out, every fold). Jack's enrolment is 4 take 1
sentences drawn at random, never including the test sentence.

Part 2, spoofing countermeasures. AASIST and wav2vec 2.0 + AASIST score real and synthetic
audio. The threshold for each is set on LibriSpeech so that 5% of real utterances are
rejected, which needs no synthetic data. The last table combines the two stages: a trial is
accepted when verification passes at FAR 1% and the countermeasure calls the audio real.

Reads the cache only. Outputs: results/e2/hardening.{md,csv}.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yaml

from .. import DATA, RESULTS, ROOT
from ..audio import load, wav_files
from ..data import librispeech_utterances, sample_per_speaker
from ..metrics.stats import eer, fmt_ci, threshold_at_far
from ..providers.elevenlabs import ElevenLabs
from ..speaker import Ecapa
from ..spoof import MODELS, SpoofDetector
from .e1_watermark import auc

OUT = RESULTS / "e2"
N_ENROL, N_DRAWS, BONAFIDE_REJECT = 4, 200, 0.05
REAL = ("real_take1", "real_take2")


def conditions() -> dict[str, list[np.ndarray]]:
    jack, gen = DATA / "processed" / "jack", DATA / "generated"
    wavs = lambda d: [load(p) for p in wav_files(d)]
    out = {"real_take1": wavs(jack / "test_take1"), "real_take2": wavs(jack / "test_take2"),
           "clone_from_text": wavs(gen / "elevenlabs_clone")}
    targets = yaml.safe_load((ROOT / "configs" / "e1_vc.yaml").read_text())["targets"]
    el = ElevenLabs()
    out["take1_converted_to_clone"] = [el.speech_to_speech(w, targets["jack_clone"]["voice_id"]) for w in out["real_take1"]]
    out["take1_converted_to_stock"] = [el.speech_to_speech(w, targets["stock_george"]["voice_id"]) for w in out["real_take1"]]
    out["stock_from_text"] = wavs(gen / "elevenlabs_stock")
    return out


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def calibrate_multi(emb: np.ndarray, spk: np.ndarray) -> dict:
    """Thresholds for mean-of-4 enrolment: each utterance is held out against every speaker's model."""
    tgt, non = [], []
    speakers = np.unique(spk)
    for i in range(len(emb)):
        for s in speakers:
            idx = np.flatnonzero((spk == s) & (np.arange(len(emb)) != i))
            if spk[i] == s:
                tgt.append(float(unit(emb[idx].mean(0)) @ emb[i]))
            else:
                non.append(float(unit(emb[idx[:N_ENROL]].mean(0)) @ emb[i]))
    tgt, non = np.array(tgt), np.array(non)
    e, thr = eer(tgt, non)
    return {"eer": e, "thr_eer": thr, "thr_far1": threshold_at_far(non, 0.01), "thr_far01": threshold_at_far(non, 0.001),
            "n_target": len(tgt), "n_nontarget": len(non)}


def main() -> None:
    rng = np.random.default_rng(0)
    sv = Ecapa()
    cond = conditions()
    utts = sample_per_speaker(librispeech_utterances(), 5, 0)
    libri = [load(u.path) for u in utts]
    libri_emb = np.stack([sv.embed(w) for w in libri])
    cal = calibrate_multi(libri_emb, np.array([u.speaker for u in utts]))
    emb = {c: np.stack([sv.embed(w) for w in ws]) for c, ws in cond.items()}
    enrol = emb["real_take1"]

    # Part 1: mean-of-4 enrolment, test sentence never in the enrolment set.
    sv_rows = []
    for c, e in emb.items():
        if c == "real_take1":
            continue
        for t in range(len(e)):
            pool = [k for k in range(len(enrol)) if k != t]
            for d in range(N_DRAWS):
                model = unit(enrol[rng.choice(pool, size=N_ENROL, replace=False)].mean(0))
                sv_rows.append({"condition": c, "test": t, "draw": d, "score": float(model @ e[t])})
    svdf = pd.DataFrame(sv_rows)

    # Part 2: countermeasures.
    cm_rows, cm_thr = [], {}
    for name in MODELS:
        det = SpoofDetector(name)
        ref = det.score(libri)
        cm_thr[name] = float(np.quantile(ref, BONAFIDE_REJECT))
        cm_rows += [{"detector": name, "condition": "librispeech_real", "test": i, "cm_score": s} for i, s in enumerate(ref)]
        for c, ws in cond.items():
            cm_rows += [{"detector": name, "condition": c, "test": i, "cm_score": s} for i, s in enumerate(det.score(ws))]
    cmdf = pd.DataFrame(cm_rows)
    svdf.to_csv(OUT / "hardening_sv.csv", index=False)
    cmdf.to_csv(OUT / "hardening_cm.csv", index=False)

    L = [f"# E2 hardening ({time.strftime('%Y-%m-%d')})", "",
         "## Averaged enrolment", "",
         f"Enrolment model: mean ECAPA embedding of {N_ENROL} utterances. Calibration on LibriSpeech test-clean with "
         f"{cal['n_target']} target and {cal['n_nontarget']} non-target trials: EER {100 * cal['eer']:.2f}%, thresholds "
         f"{cal['thr_eer']:.3f} (EER), {cal['thr_far1']:.3f} (FAR 1%), {cal['thr_far01']:.3f} (FAR 0.1%). Each test "
         f"utterance is scored against {N_DRAWS} random enrolment sets from take 1 that exclude its own sentence. "
         "Score is mean [95% bootstrap CI over test utterances].", "",
         "| test audio | n | score | accepted @EER | @FAR 1% | @FAR 0.1% |", "|---|---|---|---|---|---|"]
    for c, g in svdf.groupby("condition", sort=False):
        acc = [100 * (g["score"] >= cal[k]).mean() for k in ("thr_eer", "thr_far1", "thr_far01")]
        L.append(f"| {c} | {g['test'].nunique()} | {fmt_ci(g.groupby('test')['score'].mean())} "
                 f"| {acc[0]:.0f}% | {acc[1]:.0f}% | {acc[2]:.0f}% |")

    L += ["", "## Spoofing countermeasures", "",
          "Score is the bona fide logit, higher meaning more likely real. The threshold rejects "
          f"{100 * BONAFIDE_REJECT:.0f}% of 200 real LibriSpeech utterances. AUC is the probability that one of my real "
          "recordings (takes 1 and 2, n = 40) scores above a clip from the row, so 0.5 means the detector cannot "
          "tell them apart.", ""]
    for name in MODELS:
        g = cmdf[cmdf["detector"] == name]
        real = g[g["condition"].isin(REAL)]["cm_score"].to_numpy()
        L += [f"**{name}**, threshold {cm_thr[name]:.2f}", "",
              "| audio | n | score | called real | AUC, my real speech against this |", "|---|---|---|---|---|"]
        for c, gc in g.groupby("condition", sort=False):
            a = "" if c in REAL or c == "librispeech_real" else f"{auc(real, gc['cm_score'].to_numpy()):.3f}"
            L.append(f"| {c} | {len(gc)} | {fmt_ci(gc['cm_score'], 2)} | {100 * (gc['cm_score'] >= cm_thr[name]).mean():.0f}% | {a} |")
        L.append("")

    L += ["## Verification and countermeasure together", "",
          "Share of trials accepted when the averaged-enrolment score passes the FAR 1% threshold and the "
          "countermeasure calls the test clip real.", "",
          "| test audio | verification only | " + " | ".join(f"with {n}" for n in MODELS) + " |",
          "|---|---|" + "---|" * len(MODELS)]
    for c, g in svdf.groupby("condition", sort=False):
        ok = g["score"] >= cal["thr_far1"]
        cells = []
        for name in MODELS:
            passed = cmdf[(cmdf.detector == name) & (cmdf.condition == c)].set_index("test")["cm_score"] >= cm_thr[name]
            cells.append(f"{100 * (ok & g['test'].map(passed)).mean():.0f}%")
        L.append(f"| {c} | {100 * ok.mean():.0f}% | " + " | ".join(cells) + " |")
    md = "\n".join(L) + "\n"
    (OUT / "hardening.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
