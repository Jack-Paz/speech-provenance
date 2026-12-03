"""Signal quality relative to a reference.

PESQ and STOI compare a degraded signal to a time-aligned reference. They are valid for
the signal attacks that keep alignment and are returned as NaN otherwise. Voice
conversion changes the speaker, so its quality is measured elsewhere (intelligibility by
ASR word error rate, prosody by F0 correlation).
"""
from __future__ import annotations

import numpy as np

from .. import SR
from ..audio import match_length


def pesq_wb(ref: np.ndarray, deg: np.ndarray) -> float:
    from pesq import pesq, PesqError
    ref, deg = match_length(ref, deg)
    try:
        return float(pesq(SR, ref, deg, "wb", on_error=PesqError.RETURN_VALUES))
    except Exception:
        return float("nan")


def stoi(ref: np.ndarray, deg: np.ndarray) -> float:
    from pystoi import stoi as _stoi
    ref, deg = match_length(ref, deg)
    return float(_stoi(ref, deg, SR, extended=False))


def snr_db(ref: np.ndarray, deg: np.ndarray) -> float:
    ref, deg = match_length(ref, deg)
    noise = deg - ref
    return float(10 * np.log10((np.mean(ref ** 2) + 1e-12) / (np.mean(noise ** 2) + 1e-12)))
