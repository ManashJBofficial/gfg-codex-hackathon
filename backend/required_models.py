import os
import shutil
from pathlib import Path
from threading import Lock, Thread

from .paths import ROOT

REQUIRED = (
    "clip-vision",
    "clip-text",
    "minilm",
)
SNAPSHOTS = {
    "clip-vision": dict(
        label="CLIP ViT-B/32 vision",
        repo="Qdrant/clip-ViT-B-32-vision",
        revision="e0c24ed0fa57fa3e4f97f30de74c51d944036ace",
        files=("config.json", "model.onnx", "preprocessor_config.json"),
        size_bytes=351_686_194,
    ),
    "clip-text": dict(
        label="CLIP ViT-B/32 text",
        repo="Qdrant/clip-ViT-B-32-text",
        revision="48ca1db27cb4063eb311ec2aa7f087a808112876",
        files=("config.json", "model.onnx", "special_tokens_map.json", "tokenizer_config.json",
               "tokenizer.json"),
        size_bytes=254_102_519,
    ),
    "minilm": dict(
        label="MiniLM text embeddings",
        repo="Qdrant/all-MiniLM-L6-v2-onnx",
        revision="d13954661f83248295ba75c1ed411eef3b7b936e",
        files=("config.json", "model.onnx", "special_tokens_map.json", "tokenizer_config.json",
               "tokenizer.json"),
        size_bytes=90_387_630,
    ),
}
TOTAL_SIZE = sum(spec["size_bytes"] for spec in SNAPSHOTS.values())


def complete(path, files):
    return bool(path) and all((Path(path) / name).is_file() for name in files)


def repo_dir(settings, spec):
    return Path(settings.clip_cache) / ("models--" + spec["repo"].replace("/", "--"))


def target_dir(settings, spec):
    return repo_dir(settings, spec) / "snapshots" / spec["revision"]


def candidates(settings, name):
    spec = SNAPSHOTS[name]
    repo = repo_dir(settings, spec)
    result = [target_dir(settings, spec)]
    ref = repo / "refs" / "main"
    try:
        result.append(repo / "snapshots" / ref.read_text(encoding="utf-8").strip())
    except OSError:
        pass
    snapshots = repo / "snapshots"
    if snapshots.is_dir():
        result.extend(sorted(item for item in snapshots.iterdir() if item.is_dir()))
    if name == "minilm":
        configured = os.getenv("VIDEO_SEMANTIC_MODEL")
        if configured:
            path = Path(configured).expanduser()
            if not path.is_absolute():
                path = ROOT / path
            result.append(path.resolve())
    return result


def locate(name, settings):
    spec = SNAPSHOTS[name]
    return next((path for path in candidates(settings, name) if complete(path, spec["files"])), None)


def installed(settings):
    return all(locate(name, settings) is not None for name in REQUIRED)


class Downloads:
    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def start(self, settings):
        with self.lock:
            job = self.jobs.get("required")
            if job and job["status"] == "downloading":
                return
            if installed(settings):
                self.jobs["required"] = dict(status="ready", error=None)
                return
            self.jobs["required"] = dict(status="downloading", error=None)
        Thread(target=self.run, args=(settings,), name="required-models-download", daemon=True).start()

    def run(self, settings):
        cache = Path(settings.clip_cache)
        staged, placed = [], []
        try:
            cache.mkdir(parents=True, exist_ok=True)
            missing = [name for name in REQUIRED if locate(name, settings) is None]
            for name in missing:
                spec = SNAPSHOTS[name]
                target = target_dir(settings, spec)
                if target.exists():
                    raise ValueError("A different folder already exists at " + str(target) + ".")
                staging = cache / ("." + name + ".partial")
                staged.append((name, staging, target))
                from huggingface_hub import snapshot_download

                snapshot_download(repo_id=spec["repo"], revision=spec["revision"],
                                  local_dir=str(staging), allow_patterns=list(spec["files"]))
                if not complete(staging, spec["files"]):
                    raise ValueError("The download finished without all required model files.")
            for name, staging, target in staged:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError("A different folder already exists at " + str(target) + ".")
                repo = target.parents[1]
                ref = repo / "refs" / "main"
                previous = ref.read_bytes() if ref.is_file() else None
                staging.replace(target)
                ref.parent.mkdir(parents=True, exist_ok=True)
                temporary = ref.with_name("main.tmp")
                temporary.write_text(SNAPSHOTS[name]["revision"], encoding="utf-8")
                temporary.replace(ref)
                placed.append((target, ref, previous))
            if not installed(settings):
                raise ValueError("The downloaded models are incomplete.")
            with self.lock:
                self.jobs["required"] = dict(status="ready", error=None)
        except Exception as error:
            for target, ref, previous in reversed(placed):
                shutil.rmtree(target, ignore_errors=True)
                if previous is None:
                    ref.unlink(missing_ok=True)
                else:
                    ref.write_bytes(previous)
            for _, staging, _ in staged:
                shutil.rmtree(staging, ignore_errors=True)
            message = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
            with self.lock:
                self.jobs["required"] = dict(status="failed", error="Download failed: " + message)
        finally:
            for _, staging, _ in staged:
                shutil.rmtree(staging, ignore_errors=True)

    def status(self, name="required"):
        with self.lock:
            return dict(self.jobs.get(name) or {})


DOWNLOADS = Downloads()


def overview(settings, downloads=DOWNLOADS):
    models = []
    for name in REQUIRED:
        spec = SNAPSHOTS[name]
        path = locate(name, settings)
        models.append(dict(name=name, label=spec["label"], repository=spec["repo"],
                           revision=spec["revision"], size_bytes=spec["size_bytes"],
                           installed=path is not None, location=str(path) if path else None))
    job = downloads.status("required")
    return dict(installed=all(model["installed"] for model in models), size_bytes=TOTAL_SIZE,
                models=models, download=dict(status=job.get("status", "idle"), error=job.get("error")))
