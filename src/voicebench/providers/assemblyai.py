"""AssemblyAI: upload, create transcript, poll."""
from __future__ import annotations

import json
import time

import httpx
import numpy as np

from ..audio import to_wav_bytes
from .base import TIMEOUT, Client, Transcript, Word, check


class AssemblyAI(Client):
    name = "assemblyai"
    key_env = "ASSEMBLYAI_API_KEY"

    def _headers(self) -> dict:
        return {"authorization": self.key}

    def transcribe(self, wav: np.ndarray, diarize: bool = True, sentiment: bool = False) -> Transcript:
        audio = to_wav_bytes(wav)
        body = {"speech_models": self.cfg["speech_models"], "language_code": "en",
                "speaker_labels": diarize, "sentiment_analysis": sentiment}
        base = self.cfg["base_url"]

        def call() -> bytes:
            up = check(httpx.post(base + "/v2/upload", content=audio, timeout=TIMEOUT,
                                  headers={**self._headers(), "Content-Type": "application/octet-stream"})).json()
            job = check(httpx.post(base + "/v2/transcript", headers=self._headers(), timeout=TIMEOUT,
                                   json={**body, "audio_url": up["upload_url"]})).json()
            while True:
                resp = check(httpx.get(f"{base}/v2/transcript/{job['id']}",
                                       headers=self._headers(), timeout=TIMEOUT))
                status = resp.json()["status"]
                if status == "completed":
                    return resp.content
                if status == "error":
                    raise RuntimeError(f"AssemblyAI transcript {job['id']} failed: {resp.json().get('error')}")
                time.sleep(self.cfg["poll_seconds"])

        raw = json.loads(self.cache.get_or_call(self.name, "stt", body, audio, call, "json"))
        words = [Word(w["text"], w["start"] / 1000, w["end"] / 1000, w.get("speaker"))
                 for w in raw.get("words") or []]
        model = raw.get("speech_model_used") or ",".join(body["speech_models"])
        return Transcript(self.name, model, raw.get("text") or "", words, raw)
