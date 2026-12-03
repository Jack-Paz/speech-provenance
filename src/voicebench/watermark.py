"""AudioSeal embed and detect (Meta, MIT licence), 16-bit message, 16 kHz."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import SR

N_BITS = 16


@dataclass
class Detection:
    score: float          # mean per-sample watermark probability over the clip
    bit_probs: np.ndarray  # (16,) probability that each message bit is 1

    def bit_accuracy(self, message: np.ndarray) -> float:
        return float(np.mean((self.bit_probs > 0.5).astype(int) == message))


class AudioSealWM:
    def __init__(self, device: str | None = None):
        from audioseal import AudioSeal
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = AudioSeal.load_generator("audioseal_wm_16bits").to(self.device).eval()
        self.detector = AudioSeal.load_detector("audioseal_detector_16bits").to(self.device).eval()

    def _t(self, wav: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None, None].to(self.device)

    @torch.no_grad()
    def embed(self, wav: np.ndarray, message: np.ndarray) -> np.ndarray:
        x = self._t(wav)
        msg = torch.from_numpy(message.astype(np.int64))[None].to(self.device)
        wm = self.generator.get_watermark(x, SR, message=msg)
        return (x + wm)[0, 0].cpu().numpy()

    @torch.no_grad()
    def detect(self, wav: np.ndarray) -> Detection:
        result, msg = self.detector(self._t(wav), SR)
        return Detection(score=float(result[0, 1].mean()), bit_probs=msg[0].cpu().numpy())

    @torch.no_grad()
    def sample_probs(self, wav: np.ndarray) -> np.ndarray:
        """Per-sample probability that the watermark is present."""
        result, _ = self.detector(self._t(wav), SR)
        return result[0, 1].cpu().numpy()

    @torch.no_grad()
    def detect_aligned(self, wav: np.ndarray, step: int = 2, batch: int = 80) -> Detection:
        """Detect after searching over time offset and polarity.

        With these checkpoints the decoded message is only correct when the audio starts
        on the detector's 320-sample frame grid, and it flips with signal polarity (see
        results/e1/alignment.md). Any processing that adds delay breaks the plain
        detector for that reason alone. This search crops 0..319 samples from the start
        and tries both polarities. The message is read from the candidate whose bit
        probabilities are furthest from 0.5 on average, and the detection score is the
        highest over candidates. Neither choice uses the true message, so the search
        cannot inflate bit accuracy, and clean audio put through the same search gives
        the chance level.
        """
        n = len(wav) - HOP
        if n < HOP:
            return self.detect(wav)
        offsets = list(range(0, HOP, step))
        base = np.stack([wav[o:o + n] for o in offsets]).astype(np.float32)
        best_score, best_conf, best_bits = -1.0, -1.0, None
        for sign in (1.0, -1.0):
            x = torch.from_numpy(sign * base)[:, None]
            for i in range(0, len(x), batch):
                result, msg = self.detector(x[i:i + batch].to(self.device), SR)
                best_score = max(best_score, float(result[:, 1].mean(dim=1).max()))
                conf = (msg - 0.5).abs().mean(dim=1)
                j = int(conf.argmax())
                if float(conf[j]) > best_conf:
                    best_conf, best_bits = float(conf[j]), msg[j].cpu().numpy()
        return Detection(score=best_score, bit_probs=best_bits)


HOP = 320  # detector frame hop in samples at 16 kHz, measured in results/e1/alignment.md


def random_message(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=N_BITS)
