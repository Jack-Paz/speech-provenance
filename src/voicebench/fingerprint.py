"""Content fingerprints: identify a particular recording, as opposed to its speaker.

Two fingerprints with different invariances.

spectral    The robust hash of Haitsma and Kalker (ISMIR 2002). 32 bits per 11.6 ms frame,
            each the sign of an energy difference between neighbouring frequency bands and
            neighbouring frames. Built to survive codecs and noise.
prosodic    The pitch contour and the pattern of voiced and unvoiced frames, compared on a
            common time axis. Built on what voice conversion keeps.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, stft

from . import SR

N_FFT, HOP_FP, BANDS = 4096, 185, 33


def spectral_bits(wav: np.ndarray) -> np.ndarray:
    """(frames, 32) array of +1/-1."""
    f, _, z = stft(wav, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_FP, boundary=None, padded=False)
    power = np.abs(z) ** 2
    edges = np.geomspace(300, 2000, BANDS + 1)
    energy = np.stack([power[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(edges[:-1], edges[1:])])
    d = energy[:-1] - energy[1:]                      # across bands
    return np.where(d[:, 1:] - d[:, :-1] > 0, 1.0, -1.0).T.astype(np.float32)   # across frames


def spectral_match(q: np.ndarray, d: np.ndarray, min_overlap: float = 0.5) -> float:
    """Share of fingerprint bits that agree at the best time offset. 0.5 is chance.

    Offsets are searched wherever at least `min_overlap` of the shorter clip overlaps.
    """
    if min(len(q), len(d)) < 8:
        return float("nan")
    corr = sum(fftconvolve(q[:, b], d[::-1, b], mode="full") for b in range(q.shape[1]))
    n = fftconvolve(np.ones(len(q)), np.ones(len(d)), mode="full") * q.shape[1]
    ok = n >= min_overlap * min(len(q), len(d)) * q.shape[1] - 0.5
    return float(((corr[ok] / n[ok]) + 1).max() / 2)


def prosodic_match(a: np.ndarray, b: np.ndarray, max_stretch: float = 0.2, max_lag: int = 30) -> float:
    """Match two F0 tracks (10 ms frames, NaN where unvoiced). 1 is identical, 0 is unrelated.

    The query is stretched linearly to the length of the other track, which absorbs a uniform
    change of speed, and offsets of up to `max_lag` frames are searched. The score is the
    correlation of log F0 where both are voiced, multiplied by the correlation of the two
    voicing patterns. Clips whose lengths differ by more than `max_stretch` score 0.
    """
    if not len(a) or not len(b) or abs(np.log(len(a) / len(b))) > np.log(1 + max_stretch):
        return 0.0
    a = a[np.minimum((np.arange(len(b)) * len(a) / len(b)).astype(int), len(a) - 1)]
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        vx, vy = ~np.isnan(x), ~np.isnan(y)
        both = vx & vy
        if both.sum() < 30 or vx.all() or vy.all() or not vx.any() or not vy.any():
            continue
        lx, ly = np.log(x[both]), np.log(y[both])
        if lx.std() == 0 or ly.std() == 0:
            continue
        r, phi = np.corrcoef(lx, ly)[0, 1], np.corrcoef(vx, vy)[0, 1]
        if r > 0 and phi > 0:
            best = max(best, float(r * phi))
    return best
