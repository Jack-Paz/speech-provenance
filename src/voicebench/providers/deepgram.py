"""Deepgram: pre-recorded speech to text (Nova) and Aura text to speech."""
from __future__ import annotations

import json

import httpx
import numpy as np

from ..audio import decode, to_wav_bytes
from .base import TIMEOUT, Client, Transcript, Word, check


class Deepgram(Client):
    name = "deepgram"
    key_env = "DEEPGRAM_API_KEY"

    def _headers(self) -> dict:
        return {"Authorization": f"Token {self.key}"}

    def transcribe(self, wav: np.ndarray, diarize: bool = True, sentiment: bool = False) -> Transcript:
        audio = to_wav_bytes(wav)
        query = {"model": self.cfg["stt_model"], "language": "en", "smart_format": "true",
                 "utterances": "true"}
        if diarize:
            query["diarize_model"] = self.cfg["diarize_model"]
        if sentiment:
            query["sentiment"] = "true"

        def call() -> bytes:
            return check(httpx.post(
                self.cfg["base_url"] + "/v1/listen", params=query, content=audio, timeout=TIMEOUT,
                headers={**self._headers(), "Content-Type": "audio/wav"},
            )).content

        raw = json.loads(self.cache.get_or_call(self.name, "stt", query, audio, call, "json"))
        alt = raw["results"]["channels"][0]["alternatives"][0]
        words = [Word(w.get("punctuated_word", w["word"]), w["start"], w["end"],
                      str(w["speaker"]) if "speaker" in w else None)
                 for w in alt.get("words", [])]
        return Transcript(self.name, query["model"], alt.get("transcript", ""), words, raw)

    def tts(self, text: str, voice: str | None = None) -> np.ndarray:
        """Synthesise `text` with an Aura stock voice. Returns mono float32 at 16 kHz."""
        query = {"model": voice or self.cfg["tts_model"], "encoding": "linear16",
                 "container": "wav", "sample_rate": str(self.cfg["tts_sample_rate"])}
        params = {**query, "text": text}

        def call() -> bytes:
            return check(httpx.post(
                self.cfg["base_url"] + "/v1/speak", params=query, json={"text": text},
                headers=self._headers(), timeout=TIMEOUT,
            )).content

        return decode(self.cache.get_or_call(self.name, "tts", params, None, call, "wav"))
