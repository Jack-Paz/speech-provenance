"""Content-addressed disk cache for paid API calls.

A call is keyed by provider, operation, the request parameters and the SHA-256 of any
input bytes. A hit never touches the network, so nothing is paid for twice and results
can be reproduced from the cache directory alone. With VOICEBENCH_OFFLINE set, a miss
raises, so an analysis that should only read the cache cannot spend money.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

from . import CACHE


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_key(provider: str, op: str, params: dict, payload: bytes | None = None) -> str:
    blob = json.dumps(
        {"provider": provider, "op": op, "params": params,
         "payload": sha256(payload) if payload is not None else None},
        sort_keys=True, default=str,
    ).encode()
    return sha256(blob)[:24]


class DiskCache:
    def __init__(self, root: Path = CACHE):
        self.root = Path(root)

    def _dir(self, provider: str, op: str, key: str) -> Path:
        return self.root / provider / op / key

    def get_or_call(
        self,
        provider: str,
        op: str,
        params: dict,
        payload: bytes | None,
        call: Callable[[], bytes],
        ext: str,
    ) -> bytes:
        """Return the cached response body, calling `call` only on a miss.

        `ext` is the file extension of the response body ("json", "wav", "mp3", ...).
        The request parameters and a timestamp are stored next to it in meta.json.
        """
        key = make_key(provider, op, params, payload)
        d = self._dir(provider, op, key)
        body = d / f"response.{ext}"
        if body.exists():
            return body.read_bytes()
        if os.environ.get("VOICEBENCH_OFFLINE"):
            raise RuntimeError(f"cache miss for {provider}/{op} with VOICEBENCH_OFFLINE set")
        data = call()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"response.{ext}.tmp"
        tmp.write_bytes(data)
        tmp.rename(body)
        (d / "meta.json").write_text(json.dumps({
            "provider": provider, "op": op, "params": params,
            "payload_sha256": sha256(payload) if payload is not None else None,
            "payload_bytes": len(payload) if payload is not None else 0,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2, default=str))
        return data
