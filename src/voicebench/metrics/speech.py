"""Measures of whether speech survived a transformation that changes the speaker or timing.

Word error rate against the reference text says whether the words survived. F0 correlation
after time alignment says whether the intonation survived. Both run locally.
"""
from __future__ import annotations

import re

import numpy as np

from .. import SR

HOP = 160  # 10 ms


def normalise(text: str) -> str:
    text = text.lower().replace("-", " ")
    return " ".join(re.sub(r"[^a-z' ]", "", text).split())


class Whisper:
    """Local Whisper (faster-whisper), used as a judge that belongs to no provider under test."""

    def __init__(self, size: str = "medium"):
        from faster_whisper import WhisperModel
        self.name = f"faster-whisper-{size}"
        try:
            self.model = WhisperModel(size, device="cuda", compute_type="float16")
            self.transcribe(np.zeros(SR, dtype=np.float32))
        except Exception:
            self.model = WhisperModel(size, device="cpu", compute_type="int8")

    def transcribe(self, wav: np.ndarray) -> str:
        segments, _ = self.model.transcribe(wav.astype(np.float32), language="en", beam_size=5,
                                            condition_on_previous_text=False)
        return normalise(" ".join(s.text for s in segments))


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """(errors, reference words) so that rates can be pooled over utterances."""
    import jiwer
    ref, hyp = normalise(ref), normalise(hyp)
    out = jiwer.process_words(ref, hyp)
    return out.substitutions + out.deletions + out.insertions, len(ref.split())


def prosody_features(wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F0 per 10 ms frame with NaN where unvoiced, MFCCs for time alignment)."""
    import librosa
    f0, _, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=SR, hop_length=HOP, frame_length=1024)
    return f0, librosa.feature.mfcc(y=wav, sr=SR, n_mfcc=13, hop_length=HOP, n_fft=1024)[1:]


def f0_match(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[float, int]:
    """`f0_correlation` on features from `prosody_features`."""
    import librosa
    (f0a, ma), (f0b, mb) = a, b
    _, path = librosa.sequence.dtw(X=ma, Y=mb, metric="euclidean")
    ia, ib = path[::-1, 0], path[::-1, 1]
    fa, fb = f0a[np.minimum(ia, len(f0a) - 1)], f0b[np.minimum(ib, len(f0b) - 1)]
    ok = ~np.isnan(fa) & ~np.isnan(fb)
    if ok.sum() < 20:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(np.log(fa[ok]), np.log(fb[ok]))[0, 1]), int(ok.sum())


def f0_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Pearson correlation of log F0 between two renditions of the same words.

    The clips are aligned by dynamic time warping on MFCCs, and the correlation uses the
    aligned frames that are voiced in both. Returns (correlation, frames used). The mean is
    removed by the correlation, so a change of speaker pitch does not lower it.
    """
    return f0_match(prosody_features(a), prosody_features(b))
