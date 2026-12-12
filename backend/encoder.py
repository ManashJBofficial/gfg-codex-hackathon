from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np


class VisualEncoder(Protocol):
    @property
    def identity(self) -> str: ...

    def images(self, jpegs: list[bytes]) -> np.ndarray: ...

    def text(self, phrases: list[str]) -> np.ndarray: ...


def normalize(vectors):
    values = np.asarray(list(vectors), dtype="<f4")
    if values.ndim != 2 or not np.isfinite(values).all():
        raise RuntimeError("The visual encoder returned invalid vectors.")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths <= 0):
        raise RuntimeError("The visual encoder returned an empty vector.")
    return values / lengths


class ClipEncoder:
    VISION = "Qdrant/clip-ViT-B-32-vision"
    TEXT = "Qdrant/clip-ViT-B-32-text"

    def __init__(self, cache: Path, batch_size=8, device="cpu"):
        self.cache = cache
        self.batch_size = batch_size
        self.device = device
        self.providers = {}
        self._lock = Lock()
        self._vision = None
        self._text = None

    def snapshot(self, name):
        repository = self.cache / ("models--" + name.replace("/", "--"))
        ref = repository / "refs/main"
        if ref.is_file():
            snapshot = repository / "snapshots" / ref.read_text(encoding="utf-8").strip()
            if (snapshot / "model.onnx").is_file():
                return snapshot
        snapshots = sorted(path.parent for path in (repository / "snapshots").glob("*/model.onnx"))
        if len(snapshots) == 1:
            return snapshots[0]
        raise RuntimeError(f"Could not resolve the offline {name} snapshot. Check VIDEO_CLIP_CACHE.")

    @property
    def identity(self):
        from importlib.metadata import version

        versions = (self.snapshot(self.VISION).name, self.snapshot(self.TEXT).name)
        return f"clip-vit-b-32/{versions[0]}/{versions[1]}/fastembed-{version('fastembed')}"

    def _load(self, name, adapter, *, cpu_only=False):
        from onnxruntime import get_available_providers

        options = dict(model_name=name, cache_dir=str(self.cache), threads=2,
                       local_files_only=True, specific_model_path=str(self.snapshot(name)))
        if not cpu_only and self.device == "auto" and "CUDAExecutionProvider" in get_available_providers():
            try:
                model = adapter(providers=["CUDAExecutionProvider", "CPUExecutionProvider"], **options)
                session = model.model.model
                self.providers[name] = session.get_providers()[0]
                return model
            except (AttributeError, RuntimeError, OSError, ValueError):
                pass
        self.providers[name] = "CPUExecutionProvider"
        return adapter(providers=["CPUExecutionProvider"], **options)

    def images(self, jpegs):
        from PIL import Image

        return self.images_rgb([Image.open(BytesIO(jpeg)).convert("RGB") for jpeg in jpegs])

    def images_rgb(self, rgb):
        from fastembed import ImageEmbedding

        with self._lock:
            if self._vision is None:
                self._vision = self._load(self.VISION, ImageEmbedding)
            try:
                return normalize(self._vision.embed(rgb, batch_size=self.batch_size))
            except (RuntimeError, OSError):
                provider = self.providers.get(self.VISION)
                if provider != "CUDAExecutionProvider":
                    raise
                self._vision = None
            self._vision = self._load(self.VISION, ImageEmbedding, cpu_only=True)
            return normalize(self._vision.embed(rgb, batch_size=min(4, self.batch_size)))

    def text(self, phrases):
        from fastembed import TextEmbedding

        with self._lock:
            if self._text is None:
                self._text = self._load(self.TEXT, TextEmbedding)
            return normalize(self._text.embed(phrases, batch_size=self.batch_size))
