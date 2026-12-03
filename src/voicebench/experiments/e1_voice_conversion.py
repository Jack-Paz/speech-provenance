"""Voice conversion as a watermark attack, for `e1_watermark --vc`.

Targets are listed in configs/e1_vc.yaml with the input sources each one applies to. Speech to
speech is billed per minute of input and every utterance is converted twice per target
(watermarked and clean), so check the printed estimate before a first run.
"""
from __future__ import annotations

import yaml

from .. import ROOT
from ..attacks import Attack
from ..providers.elevenlabs import ElevenLabs


def vc_attacks() -> list[Attack]:
    targets = yaml.safe_load((ROOT / "configs" / "e1_vc.yaml").read_text())["targets"]
    client = ElevenLabs()
    return [
        Attack(f"elevenlabs_sts:{name}", lambda w, v=t["voice_id"]: client.speech_to_speech(w, v),
               aligned=False, sources=tuple(t["sources"]), max_per_source=t.get("max_per_source"))
        for name, t in targets.items()
    ]


def local_vc_attacks(max_per_source: int = 20) -> list[Attack]:
    """kNN-VC (Baas et al., Interspeech 2023), an open converter that runs locally.

    Each frame of WavLM features is replaced by the mean of its 4 nearest frames from the
    target speaker's recordings and vocoded with HiFi-GAN. Targets mirror the ElevenLabs
    ones: an unrelated speaker (the last LibriSpeech test-clean speaker, about 3 minutes)
    and Jack's own clone reference recordings.
    """
    import torch

    from .. import DATA
    from ..audio import load, wav_files
    from ..data import librispeech_utterances

    model = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True,
                           device="cuda" if torch.cuda.is_available() else "cpu")
    feats = lambda w: model.get_features(torch.from_numpy(w)[None], vad_trigger_level=0)

    utts = librispeech_utterances()
    speaker = sorted({u.speaker for u in utts})[-1]
    other = [load(u.path) for u in utts if u.speaker == speaker][:25]
    own = [load(p) for p in wav_files((DATA / "processed" / "jack" / "clone_ref"))]
    sets = {f"librispeech_{speaker}": (torch.cat([feats(w) for w in other]), ("jack", "librispeech")),
            "jack": (torch.cat([feats(w) for w in own]), ("jack",))}

    def convert(w, ms):
        with torch.no_grad():
            return model.match(feats(w), ms, topk=4).cpu().numpy().astype("float32")

    return [Attack(f"knn_vc:{name}", lambda w, ms=ms: convert(w, ms), aligned=False,
                   sources=sources, max_per_source=max_per_source)
            for name, (ms, sources) in sets.items()]
