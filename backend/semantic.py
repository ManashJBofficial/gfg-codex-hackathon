"""Offline semantic embeddings for timestamped observation records."""
from functools import lru_cache
from threading import Lock
import os
from pathlib import Path

from .config import SEMANTIC_MODEL


_MODEL_LOCK = Lock()


def encoder():
    with _MODEL_LOCK:
        return _load_encoder()


@lru_cache(maxsize=1)
def _load_encoder():
    from src.retrieval import Encoder

    path = Path(os.getenv("VIDEO_SEMANTIC_MODEL", str(SEMANTIC_MODEL)))
    if (path / "model.onnx").is_file() and (path / "tokenizer.json").is_file():
        return Encoder(path)
    return None


def observation_text(body):
    return " ".join((body["environment"], *body["visible_entities"], *body["activities"],
                     *body["state_changes"], *body.get("events", []), body["progression"],
                     *body.get("perception", {}).get("terms", [])))
