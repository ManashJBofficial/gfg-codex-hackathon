"""Byte-level progress reporting for Hugging Face snapshot downloads."""


def progress_tqdm(callback):
    """Return a tqdm class that reports snapshot reconstruction bytes to callback."""
    from huggingface_hub.utils.tqdm import tqdm as BaseTqdm

    class ProgressTqdm(BaseTqdm):
        def __init__(self, *args, **kwargs):
            self._track = kwargs.get("name") == "huggingface_hub.snapshot_download"
            self._bytes = int(kwargs.get("initial") or 0)
            self._total = int(kwargs.get("total") or 0)
            self._ready = False
            super().__init__(*args, **kwargs)
            self._ready = True
            self._report()

        def _report(self):
            if not self._ready or not self._track:
                return
            total = int(getattr(self, "total", 0) or self._total or 0)
            if total > 0:
                callback(max(0, min(self._bytes, total)), total)

        def update(self, n=1):
            if self._track and self._ready:
                self._bytes += int(n or 0)
                self._report()
            return super().update(n)

        def refresh(self, *args, **kwargs):
            result = super().refresh(*args, **kwargs)
            self._report()
            return result

        def close(self):
            self._report()
            return super().close()

    return ProgressTqdm
