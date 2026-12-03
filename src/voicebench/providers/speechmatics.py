"""Speechmatics: batch jobs API."""
from __future__ import annotations

import json
import time

import httpx
import numpy as np

from ..audio import to_wav_bytes
from .base import TIMEOUT, Client, Transcript, Word, check


class Speechmatics(Client):
    name = "speechmatics"
    key_env = "SPEECHMATICS_API_KEY"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    def transcribe(self, wav: np.ndarray, diarize: bool = True, audio_events: bool = True,
                   redact: bool | str = False) -> Transcript:
        audio = to_wav_bytes(wav)
        config = {"type": "transcription",
                  "transcription_config": {"language": self.cfg["language"], "model": self.cfg["model"],
                                           "diarization": "speaker" if diarize else "none"}}
        if audio_events:
            config["audio_events_config"] = {}
        if redact:  # True: the "pii" group. "all": the three data-type groups. Replaced by [entity_class].
            config["transcription_config"]["enable_redaction"] = True
            config["transcription_config"]["redaction_config"] = {
                "entity_classes": ["pii", "pci", "health"] if redact == "all" else ["pii"]}
        base = self.cfg["base_url"]

        def call() -> bytes:
            job = check(httpx.post(base + "/jobs", headers=self._headers(), timeout=TIMEOUT,
                                   files={"data_file": ("audio.wav", audio, "audio/wav")},
                                   data={"config": json.dumps(config)})).json()
            while True:
                info = check(httpx.get(f"{base}/jobs/{job['id']}", headers=self._headers(),
                                       timeout=TIMEOUT)).json()["job"]
                if info["status"] == "done":
                    break
                if info["status"] != "running":
                    raise RuntimeError(f"Speechmatics job {job['id']} {info['status']}: {info.get('errors')}")
                time.sleep(self.cfg["poll_seconds"])
            return check(httpx.get(f"{base}/jobs/{job['id']}/transcript", params={"format": "json-v2"},
                                   headers=self._headers(), timeout=TIMEOUT)).content

        raw = json.loads(self.cache.get_or_call(self.name, "stt", config, audio, call, "json"))
        words, parts = [], []
        for r in raw.get("results", []):
            alt = r["alternatives"][0]
            if r["type"] == "punctuation":
                if parts:
                    parts[-1] += alt["content"]
                continue
            parts.append(alt["content"])
            words.append(Word(alt["content"], r["start_time"], r["end_time"], alt.get("speaker")))
        for e in raw.get("audio_events", []):
            words.append(Word(e["type"], e["start_time"], e["end_time"], None, "audio_event"))
        return Transcript(self.name, config["transcription_config"]["model"], " ".join(parts), words, raw)
