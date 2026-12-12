"""Optional offline Mirage perception for a cited observation frame."""
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

from .config import ConfigurationError

_LOCK = Lock()


@lru_cache(maxsize=1)
def adapter():
    if os.getenv("VIDEO_MIRAGE") != "1":
        return None
    for name in ("CACTUS_LIB_PATH", "CACTUS_MIRAGE_WEIGHTS"):
        if not Path(os.getenv(name, "")).is_file():
            raise ConfigurationError(f"Set {name} to an installed local Mirage resource.")
    if os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("CACTUS_TELEMETRY") != "0":
        raise ConfigurationError("Set HF_HUB_OFFLINE=1 and CACTUS_TELEMETRY=0 for local Mirage inference.")
    from cactus import Mirage
    return Mirage()


def words(data):
    if isinstance(data, str):
        yield data[:160]
    elif isinstance(data, list):
        for item in data[:10]:
            yield from words(item)
    elif isinstance(data, dict):
        for name in ("description", "name", "label", "text", "attributes", "relation",
                     "predicate", "subject", "object"):
            if name in data:
                yield from words(data[name])


def perceive(frame):
    with _LOCK:
        model = adapter()
        if model is None:
            return None
        result = model.describe(frame.jpeg, sections=["scene", "objects", "text", "relations"],
                                max_objects=6, max_text_lines=6, max_tokens=180)
    terms = []
    for section in ("scene", "objects", "text", "relations"):
        terms.extend(words(result.get(section)))
    return dict(provider="cactus-mirage", frame=frame.reference(), terms=list(dict.fromkeys(terms))[:32])
