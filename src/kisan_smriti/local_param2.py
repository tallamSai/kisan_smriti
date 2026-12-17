"""Param 2 Embedding run on this machine (CPU or GPU), for use after the event API closes.

The same open weights BharatGen publishes (bharatgenai/Param2-Embedding-1.4B), loaded with the
model card's own `encode` method. Used only when PARAM_BACKEND=local. This file and embed.py
are the only product files allowed to touch a model; tests/test_no_other_models.py checks that
this file loads no other model id.
"""

from __future__ import annotations

import os
import threading

import numpy as np

MODEL_ID = "bharatgenai/Param2-Embedding-1.4B"
REVISION = "87559b19396cd2de69b45854e4b148fb06fa047c"  # the exact weights and code we verified
_lock = threading.Lock()
_model = None
_tok = None


def _load():
    global _model, _tok
    with _lock:
        if _model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(max(1, (os.cpu_count() or 2)))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            _tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
            _model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True, dtype=dtype).to(device).eval()
    return _model, _tok


def encode(texts: list[str], instruction: str | None, dimensions: int) -> np.ndarray:
    import torch

    model, tok = _load()
    kwargs = {"dimensions": dimensions, "max_length": 2048}
    if instruction:
        kwargs["instruction"] = instruction
    with torch.no_grad():
        out = model.encode(texts, tok, **kwargs)
    if hasattr(out, "detach"):
        out = out.detach().float().cpu().numpy()
    return np.asarray(out, dtype=np.float32)
