"""The only place in the product that calls a model: Param 2 Embedding.

Every request goes to the Param 2 Embedding API, or, with PARAM_BACKEND=local, to the same
open Param 2 weights run on this machine (local_param2.py). Each text is embedded at most once:
vectors are cached on disk under a hash of (kind, text). With OFFLINE=1 the cache is
the only source, so the app keeps working after the event API closes.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

MODEL = "param2-embedding"
QUERY_INSTRUCTION = "Retrieve text based on user query."
# The launch blog: "A query's task instruction is attended to but not pooled". Sending it in
# the API's `instruction` field lets the server do that; pasting it into the text would make
# the instruction words part of the averaged vector. "field" is the default; "prefix" is the
# older way, kept so earlier cached vectors stay comparable.
QUERY_MODE = os.environ.get("PARAM_QUERY_MODE", "field")
# 1,024 of the 2,048 dimensions: the model card reports under one point lost on MTEB Indic,
# and the shared event API answers about twice as fast at this size (measured).
DIM = int(os.environ.get("PARAM_DIM", "1024"))
Kind = Literal["query", "document"]

_CACHE_PATH = Path(os.environ.get("SMRITI_CACHE", os.environ.get("KHOJ_CACHE", "data/cache/vectors.sqlite")))
# Read-only cache shipped in the repo: vectors for the example and evaluation questions,
# so the demo and the evaluation run after the event API has closed.
_SHIPPED = Path("data/index/queries.sqlite")
_lock = threading.Lock()
calls_made = 0  # model calls made by this process, shown in the UI


class OfflineMiss(RuntimeError):
    """Raised in offline mode when a text has no cached vector."""


def offline() -> bool:
    return os.environ.get("OFFLINE", "0") == "1"


def _key(text: str, kind: Kind) -> str:
    tag = kind if kind == "document" or QUERY_MODE == "prefix" else f"{kind}-field"
    return hashlib.sha256(f"{MODEL}|{DIM}|{tag}|{text}".encode("utf-8")).hexdigest()


def _db() -> sqlite3.Connection:
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(_CACHE_PATH, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, vec BLOB)")
    return con


def _model_input(text: str, kind: Kind) -> str:
    # Model card: queries carry a task instruction, documents carry none.
    if kind == "query" and QUERY_MODE == "prefix":
        return f"{QUERY_INSTRUCTION.rstrip('.')}: {text}"
    return text


BACKEND = os.environ.get("PARAM_BACKEND", "api")


def _request(inputs: list[str], kind: Kind = "document") -> np.ndarray:
    global calls_made
    if BACKEND == "local":
        from kisan_smriti import local_param2

        instr = QUERY_INSTRUCTION if kind == "query" and QUERY_MODE == "field" else None
        vecs = local_param2.encode(inputs, instr, DIM)
        with _lock:
            calls_made += 1
        return vecs
    base = os.environ.get("PARAM_API_BASE", "").rstrip("/")
    key = os.environ.get("PARAM_API_KEY", "")
    if not base or not key:
        raise RuntimeError("Set PARAM_API_BASE and PARAM_API_KEY in .env")
    body = {"model": MODEL, "input": inputs, "dimensions": DIM}
    if kind == "query" and QUERY_MODE == "field":
        body["instruction"] = QUERY_INSTRUCTION
    delay = 2.0
    # Index builds wait out an overloaded shared API (40 tries); the app sets PARAM_RETRIES
    # and PARAM_TIMEOUT low so an advisor gets a clear error in seconds, not minutes.
    retries = int(os.environ.get("PARAM_RETRIES", "40"))
    timeout = float(os.environ.get("PARAM_TIMEOUT", "180"))
    # One overall deadline: each attempt and each back-off is clamped to the time left.
    deadline = time.monotonic() + float(os.environ.get("PARAM_DEADLINE", "1e9"))

    def left() -> float:
        return deadline - time.monotonic()

    for attempt in range(retries):
        if left() <= 0.5:
            break
        try:
            r = httpx.post(
                f"{base}/embeddings",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=min(timeout, left()),
            )
        except httpx.TransportError:
            time.sleep(max(0.0, min(delay, left())))
            delay = min(delay * 2, 120 if retries > 5 else 4)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(max(0.0, min(delay, left())))
            delay = min(delay * 2, 120 if retries > 5 else 4)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Param 2 API error {r.status_code}: {r.text[:300]}")
        with _lock:
            calls_made += 1
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return np.asarray([d["embedding"] for d in data], dtype=np.float32)
    raise RuntimeError("Param 2 API did not answer in time (429/5xx or timeout)")


def _normalise(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def embed_texts(texts: list[str], kind: Kind, batch_size: int = 32, progress: bool = False) -> np.ndarray:
    """Return L2-normalised Param 2 vectors, one row per text, using the cache first."""
    keys = [_key(t, kind) for t in texts]
    out: dict[str, np.ndarray] = {}
    con = _db()
    for i in range(0, len(keys), 500):
        chunk = keys[i : i + 500]
        q = f"SELECT k, vec FROM v WHERE k IN ({','.join('?' * len(chunk))})"
        for k, blob in con.execute(q, chunk):
            out[k] = np.frombuffer(blob, dtype=np.float32)
        if _SHIPPED.exists():
            shipped = sqlite3.connect(_SHIPPED)
            for k, blob in shipped.execute(q, chunk):
                out.setdefault(k, np.frombuffer(blob, dtype=np.float32))
            shipped.close()
    missing = [(k, t) for k, t in zip(keys, texts) if k not in out]
    missing = list(dict(missing).items())
    if missing and offline():
        con.close()
        raise OfflineMiss(f"{len(missing)} text(s) not cached and OFFLINE=1")
    for i in range(0, len(missing), batch_size):
        part = missing[i : i + batch_size]
        vecs = _request([_model_input(t, kind) for _, t in part], kind)
        with con:
            con.executemany(
                "INSERT OR REPLACE INTO v VALUES (?, ?)",
                [(k, v.astype(np.float32).tobytes()) for (k, _), v in zip(part, vecs)],
            )
        for (k, _), v in zip(part, vecs):
            out[k] = v
        if progress:
            print(f"embedded {min(i + batch_size, len(missing))}/{len(missing)} {kind}s", flush=True)
    con.close()
    return _normalise(np.stack([out[k] for k in keys]))
