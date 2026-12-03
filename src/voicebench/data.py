"""Deterministic utterance selection from local datasets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import DATA

LIBRISPEECH = DATA / "raw" / "librispeech" / "LibriSpeech" / "test-clean"


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    speaker: str
    path: Path
    text: str
    duration: float


def librispeech_utterances(min_s: float = 4.0, max_s: float = 12.0) -> list[Utterance]:
    """All LibriSpeech test-clean utterances with duration in [min_s, max_s], sorted by id."""
    utts = []
    for trans in sorted(LIBRISPEECH.glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            utt_id, text = line.split(" ", 1)
            path = trans.parent / f"{utt_id}.flac"
            info = sf.info(str(path))
            dur = info.frames / info.samplerate
            if min_s <= dur <= max_s:
                utts.append(Utterance(utt_id, utt_id.split("-")[0], path, text.lower(), dur))
    return utts


def sample_per_speaker(utts: list[Utterance], n_per_speaker: int, seed: int = 0) -> list[Utterance]:
    """Pick `n_per_speaker` utterances from every speaker with a fixed seed."""
    rng = np.random.default_rng(seed)
    by_spk: dict[str, list[Utterance]] = {}
    for u in utts:
        by_spk.setdefault(u.speaker, []).append(u)
    out = []
    for spk in sorted(by_spk):
        pool = by_spk[spk]
        idx = rng.choice(len(pool), size=min(n_per_speaker, len(pool)), replace=False)
        out.extend(pool[i] for i in sorted(idx))
    return out
