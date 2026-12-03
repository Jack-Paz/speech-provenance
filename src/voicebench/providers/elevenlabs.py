"""ElevenLabs: text to speech, speech to speech, instant voice cloning, Scribe speech to text."""
from __future__ import annotations

import json

import httpx
import numpy as np

from ..audio import pcm16_to_float, to_wav_bytes
from .base import TIMEOUT, Client, Transcript, Word, check


class ElevenLabs(Client):
    name = "elevenlabs"
    key_env = "ELEVENLABS_API_KEY"

    def _headers(self) -> dict:
        return {"xi-api-key": self.key}

    def _url(self, path: str) -> str:
        return self.cfg["base_url"] + path

    # --- generation -------------------------------------------------------------------

    def tts(self, text: str, voice_id: str, model: str | None = None) -> np.ndarray:
        """Synthesise `text`. Returns mono float32 at 16 kHz."""
        params = {"voice_id": voice_id, "text": text, "model_id": model or self.cfg["tts_model"],
                  "output_format": self.cfg["tts_output_format"],
                  "voice_settings": self.cfg["voice_settings"], "seed": self.cfg["seed"]}

        def call() -> bytes:
            return check(httpx.post(
                self._url(f"/v1/text-to-speech/{voice_id}"),
                params={"output_format": params["output_format"]},
                headers=self._headers(), timeout=TIMEOUT,
                json={"text": text, "model_id": params["model_id"],
                      "voice_settings": params["voice_settings"], "seed": params["seed"]},
            )).content

        return pcm16_to_float(self.cache.get_or_call(self.name, "tts", params, None, call, "pcm"))

    def speech_to_speech(self, wav: np.ndarray, voice_id: str) -> np.ndarray:
        """Convert `wav` (16 kHz) to the target voice. Returns mono float32 at 16 kHz."""
        audio = to_wav_bytes(wav)
        params = {"voice_id": voice_id, "model_id": self.cfg["sts_model"],
                  "output_format": self.cfg["sts_output_format"],
                  "voice_settings": self.cfg["voice_settings"], "seed": self.cfg["seed"],
                  "remove_background_noise": False}

        def call() -> bytes:
            return check(httpx.post(
                self._url(f"/v1/speech-to-speech/{voice_id}"),
                params={"output_format": params["output_format"]},
                headers=self._headers(), timeout=TIMEOUT,
                files={"audio": ("audio.wav", audio, "audio/wav")},
                data={"model_id": params["model_id"],
                      "voice_settings": json.dumps(params["voice_settings"]),
                      "seed": str(params["seed"]),
                      "remove_background_noise": "false"},
            )).content

        return pcm16_to_float(self.cache.get_or_call(self.name, "sts", params, audio, call, "pcm"))

    # --- voices -----------------------------------------------------------------------

    def clone_voice(self, name: str, wavs: list[np.ndarray]) -> str:
        """Create an instant voice clone from 16 kHz reference clips and return its voice id.

        Only clone a voice you own or have consent for. The id is cached, so the voice is
        created once per set of reference clips.
        """
        files = [to_wav_bytes(w) for w in wavs]
        params = {"name": name, "remove_background_noise": False, "n_files": len(files)}

        def call() -> bytes:
            return check(httpx.post(
                self._url("/v1/voices/add"), headers=self._headers(), timeout=TIMEOUT,
                data={"name": name, "remove_background_noise": "false"},
                files=[("files", (f"ref_{i:02d}.wav", f, "audio/wav")) for i, f in enumerate(files)],
            )).content

        body = self.cache.get_or_call(self.name, "clone", params, b"".join(files), call, "json")
        return json.loads(body)["voice_id"]

    def list_voices(self, category: str = "premade") -> list[dict]:
        """Not cached, as the voice library changes."""
        voices, token = [], None
        while True:
            q = {"page_size": 100, "category": category}
            if token:
                q["next_page_token"] = token
            page = check(httpx.get(self._url("/v2/voices"), params=q,
                                   headers=self._headers(), timeout=TIMEOUT)).json()
            voices += page["voices"]
            token = page.get("next_page_token")
            if not page.get("has_more") or not token:
                return voices

    # --- recognition ------------------------------------------------------------------

    def transcribe(self, wav: np.ndarray, diarize: bool = True, audio_events: bool = True,
                   redact: bool | str = False) -> Transcript:
        audio = to_wav_bytes(wav)
        params = {"model_id": self.cfg["stt_model"], "diarize": diarize,
                  "tag_audio_events": audio_events, "language_code": "en"}
        extra = {}
        if redact:  # True: the provider's "pii" group. "all": every entity category it offers.
            scope = "all" if redact == "all" else "pii"
            extra = {"entity_detection": scope, "entity_redaction": scope, "entity_redaction_mode": "entity_type"}
            params = {**params, **extra}

        def call() -> bytes:
            return check(httpx.post(
                self._url("/v1/speech-to-text"), headers=self._headers(), timeout=TIMEOUT,
                files={"file": ("audio.wav", audio, "audio/wav")},
                data={"model_id": params["model_id"], "diarize": str(diarize).lower(),
                      "tag_audio_events": str(audio_events).lower(), "language_code": "en",
                      "timestamps_granularity": "word", **extra},
            )).content

        raw = json.loads(self.cache.get_or_call(self.name, "stt", params, audio, call, "json"))
        words = [Word(w["text"], w.get("start") or 0.0, w.get("end") or 0.0, w.get("speaker_id"),
                      "audio_event" if w.get("type") == "audio_event" else "word")
                 for w in raw.get("words", []) if w.get("type") != "spacing"]
        return Transcript(self.name, params["model_id"], raw.get("text", ""), words, raw)
