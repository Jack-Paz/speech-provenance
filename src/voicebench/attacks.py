"""Signal-level attacks used as context for the voice conversion results.

Every attack maps mono float32 audio at 16 kHz to mono float32 audio at 16 kHz.
`aligned` records whether the output is sample-aligned with the input, which decides
whether intrusive quality metrics (PESQ, STOI) are meaningful for it.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import SR
from .audio import decode, resample, to_wav_bytes


def _codec(wav: np.ndarray, codec_args: list[str], container: str) -> np.ndarray:
    """Encode with ffmpeg, decode back to 16 kHz, and trim codec padding to the input length."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / f"x.{container}"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", *codec_args, str(out)],
            input=to_wav_bytes(wav), check=True, capture_output=True,
        )
        dec = decode(out.read_bytes())
    return _fit(dec, len(wav))


def _fit(wav: np.ndarray, n: int) -> np.ndarray:
    if len(wav) >= n:
        return wav[:n]
    return np.pad(wav, (0, n - len(wav)))


def mp3(kbps: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda w: _codec(w, ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"], "mp3")


def opus(kbps: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda w: _codec(w, ["-c:a", "libopus", "-b:a", f"{kbps}k"], "ogg")


def band_limit(sr_low: int) -> Callable[[np.ndarray], np.ndarray]:
    """Downsample to `sr_low` and back, which removes everything above sr_low / 2."""
    return lambda w: _fit(resample(resample(w, SR, sr_low), sr_low, SR), len(w))


def white_noise(snr_db: float, seed: int = 0) -> Callable[[np.ndarray], np.ndarray]:
    def f(w: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p_sig = float(np.mean(w ** 2)) + 1e-12
        noise = rng.standard_normal(len(w)).astype(np.float32)
        noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)))
        return (w + noise).astype(np.float32)
    return f


def speed(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    """Play back `factor` times faster by resampling. Pitch shifts with tempo."""
    return lambda w: resample(w, int(round(SR * factor)), SR)


def tempo(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    """Time-stretch with ffmpeg atempo. Pitch is preserved."""
    def f(w: np.ndarray) -> np.ndarray:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-filter:a", f"atempo={factor}",
             "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
            input=to_wav_bytes(w), check=True, capture_output=True,
        ).stdout
        return np.frombuffer(out, dtype=np.float32).copy()
    return f


def gain(db: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda w: (w * 10 ** (db / 20)).astype(np.float32)


@dataclass(frozen=True)
class Attack:
    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    aligned: bool = True
    sources: tuple[str, ...] | None = None   # restrict to these input sources (None = all)
    max_per_source: int | None = None        # cap on utterances per source, for paid attacks


SIGNAL_ATTACKS: list[Attack] = [
    Attack("none", lambda w: w),
    Attack("gain_-12dB", gain(-12)),
    Attack("invert_polarity", lambda w: -w, aligned=False),
    Attack("delay_8_samples", lambda w: np.concatenate([np.zeros(8, np.float32), w]), aligned=False),
    Attack("mp3_64k", mp3(64)),
    Attack("mp3_32k", mp3(32)),
    Attack("mp3_16k", mp3(16)),
    Attack("opus_32k", opus(32)),
    Attack("opus_16k", opus(16)),
    Attack("opus_8k", opus(8)),
    Attack("band_limit_8k", band_limit(8000)),
    Attack("noise_20dB", white_noise(20)),
    Attack("noise_10dB", white_noise(10)),
    Attack("noise_0dB", white_noise(0)),
    Attack("speed_1.1x", speed(1.1), aligned=False),
    Attack("speed_0.9x", speed(0.9), aligned=False),
    Attack("tempo_1.1x", tempo(1.1), aligned=False),
    Attack("tempo_0.9x", tempo(0.9), aligned=False),
]
