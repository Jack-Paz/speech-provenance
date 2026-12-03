"""Open spoofing countermeasures, run locally from ONNX exports.

AASIST (Jung et al., ICASSP 2022) and wav2vec 2.0 + AASIST (Tak et al., Odyssey 2022), both
trained on ASVspoof 2019 LA, from the SpeechAntiSpoofingBenchmarks mirrors on Hugging Face.
The score is the bona fide logit, so higher means more likely to be real speech. Input is the
first 64600 samples at 16 kHz, with shorter clips repeated to that length, as in the
original evaluation code.
"""
from __future__ import annotations

import numpy as np

MODELS = {
    "aasist": ("SpeechAntiSpoofingBenchmarks/AASIST", "aasist.onnx"),
    "w2v2_aasist": ("SpeechAntiSpoofingBenchmarks/W2V2-AASIST", "w2v2-aasist.onnx"),
}
CUT = 64600


def pad_fixed(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x[:CUT] if len(x) >= CUT else np.tile(x, CUT // len(x) + 1)[:CUT]


class SpoofDetector:
    def __init__(self, name: str):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        self.name = name
        self.session = ort.InferenceSession(hf_hub_download(*MODELS[name]), providers=["CPUExecutionProvider"])

    def score(self, wavs: list[np.ndarray], batch: int = 8) -> np.ndarray:
        out = []
        for i in range(0, len(wavs), batch):
            x = np.stack([pad_fixed(w) for w in wavs[i:i + batch]])
            out.append(self.session.run(None, {"wav": x})[0][:, 1])
        return np.concatenate(out)
