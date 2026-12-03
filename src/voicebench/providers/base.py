"""Shared pieces for the provider clients.

Every client goes through `DiskCache`, so a repeated request is served from disk. The
model names and settings sent to each provider live in configs/providers.yaml and are
part of the cache key, so changing a setting triggers a fresh call.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import httpx
import yaml
from dotenv import load_dotenv

from .. import ROOT
from ..cache import DiskCache

load_dotenv(ROOT / ".env")
TIMEOUT = httpx.Timeout(300.0, connect=30.0)


class MissingKey(RuntimeError):
    pass


def api_key(env_var: str) -> str:
    key = os.environ.get(env_var, "").strip()
    if not key:
        raise MissingKey(f"{env_var} is not set. Add it to {ROOT / '.env'}.")
    return key


@lru_cache(maxsize=1)
def settings() -> dict:
    return yaml.safe_load((ROOT / "configs" / "providers.yaml").read_text())


def check(resp: httpx.Response) -> httpx.Response:
    if resp.status_code >= 400:
        raise RuntimeError(f"{resp.request.method} {resp.request.url} -> {resp.status_code}: {resp.text[:500]}")
    return resp


@dataclass
class Word:
    text: str
    start: float           # seconds
    end: float             # seconds
    speaker: str | None = None
    kind: str = "word"     # "word" or "audio_event"


@dataclass
class Transcript:
    provider: str
    model: str
    text: str
    words: list[Word] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def speakers(self) -> list[str]:
        return sorted({w.speaker for w in self.words if w.speaker is not None})


class Client:
    name: str = ""
    key_env: str = ""

    def __init__(self, cache: DiskCache | None = None):
        self.cache = cache or DiskCache()
        self.cfg = settings()[self.name]

    @property
    def key(self) -> str:
        return api_key(self.key_env)
