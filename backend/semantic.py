"""Offline semantic embeddings for timestamped observation records."""
from functools import lru_cache
from threading import Lock

from .required_models import file_signature, semantic_snapshot


_MODEL_LOCK = Lock()


def encoder():
    with _MODEL_LOCK:
        path = semantic_snapshot()
        if path is None:
            _load_encoder.cache_clear()
            return None
        try:
            signature = tuple(file_signature(path / name) for name in ("model.onnx", "tokenizer.json"))
        except OSError:
            _load_encoder.cache_clear()
            return None
        return _load_encoder(path, signature)


@lru_cache(maxsize=1)
def _load_encoder(path, signature):
    from src.retrieval import Encoder

    return Encoder(path)


def observation_text(body):
    return " ".join((body["environment"], *body["visible_entities"], *body["activities"],
                     *body["state_changes"], *body.get("events", []), body["progression"],
                     *body.get("perception", {}).get("terms", [])))
