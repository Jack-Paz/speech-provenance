"""Audio I/O. Everything inside the benchmark is mono float32 at 16 kHz."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import SR


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    """Load any file ffmpeg or libsndfile can read as mono float32 at `sr`."""
    path = Path(path)
    try:
        wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if file_sr != sr:
            wav = resample(wav, file_sr, sr)
        return wav
    except sf.LibsndfileError:
        return decode(path.read_bytes(), sr)


def wav_files(d: str | Path) -> list[Path]:
    """Sorted .wav files in a directory, skipping the hidden ._ files macOS leaves behind."""
    return sorted(p for p in Path(d).glob("*.wav") if not p.name.startswith("."))


def save(path: str | Path, wav: np.ndarray, sr: int = SR) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wav
    import librosa
    return librosa.resample(wav, orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq").astype(np.float32)


def to_wav_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    """16-bit PCM WAV bytes, the upload format used for every provider."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def decode(data: bytes, sr: int = SR) -> np.ndarray:
    """Decode encoded audio bytes (mp3, opus, wav, ...) to mono float32 at `sr` with ffmpeg."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"],
        input=data, capture_output=True, check=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def pcm16_to_float(data: bytes) -> np.ndarray:
    """Raw little-endian 16-bit PCM (what several TTS APIs return) to float32."""
    return (np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)


def match_length(ref: np.ndarray, deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(deg))
    return ref[:n], deg[:n]
