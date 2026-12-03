"""Speaker embeddings from SpeechBrain ECAPA-TDNN (VoxCeleb), scored by cosine similarity."""
from __future__ import annotations

import numpy as np
import torch

from . import ROOT


class Ecapa:
    name = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(self, device: str | None = None):
        from speechbrain.inference.speaker import EncoderClassifier
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = EncoderClassifier.from_hparams(
            source=self.name,
            savedir=str(ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"),
            run_opts={"device": self.device},
        )

    @torch.no_grad()
    def embed(self, wav: np.ndarray) -> np.ndarray:
        """Unit-norm 192-d embedding of mono 16 kHz audio."""
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None].to(self.device)
        e = self.model.encode_batch(x)[0, 0].cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-12)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine scores between rows of unit-norm embedding matrices."""
    return a @ b.T
