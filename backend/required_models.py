from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest
import json
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock, Thread

from .paths import clip_cache, semantic_model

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
        sha256="c68d3d9a200ddd2a8c8a5510b576d4c94d1ae383bf8b36dd8c084f94e1fb4d63",
    ),
    "clip-text": dict(
        label="CLIP ViT-B/32 text",
        repo="Qdrant/clip-ViT-B-32-text",
        revision="48ca1db27cb4063eb311ec2aa7f087a808112876",
        files=("config.json", "model.onnx", "special_tokens_map.json", "tokenizer_config.json",
               "tokenizer.json"),
        size_bytes=254_102_519,
        sha256="4dbe762b11e36488304471e439cde89da053ad7acaddbf9e096745d142ec8d8b",
    ),
    "minilm": dict(
        label="MiniLM text embeddings",
        repo="Qdrant/all-MiniLM-L6-v2-onnx",
        revision="d13954661f83248295ba75c1ed411eef3b7b936e",
        files=("config.json", "model.onnx", "special_tokens_map.json", "tokenizer_config.json",
               "tokenizer.json"),
        size_bytes=90_387_630,
        sha256="bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5",
    ),
}
TOTAL_SIZE = sum(spec["size_bytes"] for spec in SNAPSHOTS.values())


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=64)
def _valid_file(path, signature, expected_hash):
    # Reuse validation while the file is unchanged, including during setup polling.
    if expected_hash:
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest() == expected_hash
    if path.suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
    return True


def complete(path, files, expected_hash=None, weight_name="model.onnx"):
    if not path:
        return False
    try:
        for name in files:
            file = Path(path) / name
            if not file.is_file():
                return False
            signature = file_signature(file)
            if not signature[0] or not _valid_file(file, signature, expected_hash if name == weight_name else None):
                return False
    except (OSError, ValueError):
        return False
    return True


def repo_dir(settings, spec):
    return Path(settings.clip_cache) / ("models--" + spec["repo"].replace("/", "--"))


def target_dir(settings, spec):
    return repo_dir(settings, spec) / "snapshots" / spec["revision"]


def _comparable(path):
    value = str(Path(path).resolve())
    if value.startswith("\\\\?\\"):
        value = value[4:]
    return os.path.normcase(value)


def clip_snapshot(cache, repository):
    """Select the same usable CLIP snapshot for diagnostics and the encoder."""
    spec = next(spec for spec in SNAPSHOTS.values() if spec["repo"] == repository)
    repo = Path(cache) / ("models--" + repository.replace("/", "--"))
    snapshots = repo / "snapshots"
    pinned = snapshots / spec["revision"]

    def usable(path):
        return complete(path, spec["files"], spec["sha256"] if path == pinned else None)

    try:
        revision = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
        if revision and Path(revision).name == revision and revision not in (".", ".."):
            selected = snapshots / revision
            if usable(selected):
                return selected
    except (OSError, ValueError):
        pass
    if usable(pinned):
        return pinned
    candidates = [path for path in snapshots.glob("*") if path != pinned and usable(path)]
    return candidates[0] if len(candidates) == 1 else None


def semantic_snapshot(cache=None):
    cache = clip_cache() if cache is None else Path(cache)
    path = semantic_model(cache)
    spec = SNAPSHOTS["minilm"]
    pinned = (cache / ("models--" + spec["repo"].replace("/", "--")) /
              "snapshots" / spec["revision"]).resolve()
    # An explicit runtime override only needs the two files used by Encoder.
    if path == pinned:
        return path if complete(path, spec["files"], spec["sha256"]) else None
    return path if complete(path, ("model.onnx", "tokenizer.json")) else None


def locate(name, settings):
    if name == "minilm":
        return semantic_snapshot(settings.clip_cache)
    return clip_snapshot(settings.clip_cache, SNAPSHOTS[name]["repo"])


def installed(settings):
    return all(locate(name, settings) is not None for name in REQUIRED)


def offline_snapshot(root, spec, *, extra=(), weight_name="model.onnx"):
    """Find the pinned, validated snapshot in a model directory or HF hub cache."""
    root = Path(root)
    repository = "models--" + spec["repo"].replace("/", "--")
    candidates = [root, *extra]
    for cache in (root, root / "clip", root / "models" / "clip", root / "hub"):
        candidates.append(cache / repository / "snapshots" / spec["revision"])
    for path in candidates:
        if complete(path, spec["files"], spec["sha256"], weight_name):
            return path
    raise ValueError("The selected folder does not contain the verified " + spec["label"] + " snapshot.")


class Downloads:
    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def start(self, settings, source=None):
        with self.lock:
            job = self.jobs.get("required")
            if job and job["status"] == "downloading":
                return
            if installed(settings):
                self.jobs["required"] = dict(status="ready", error=None)
                return
            self.jobs["required"] = dict(status="downloading", error=None)
        Thread(target=self.run, args=(settings, source), name="required-models-download", daemon=True).start()

    def run(self, settings, source=None):
        cache = Path(settings.clip_cache).resolve()
        try:
            from filelock import FileLock

            cache.mkdir(parents=True, exist_ok=True)
            with FileLock(str(cache / ".required-models.lock")):
                self.install(settings, cache, source)
            with self.lock:
                self.jobs["required"] = dict(status="ready", error=None)
        except Exception as error:
            message = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
            with self.lock:
                self.jobs["required"] = dict(status="failed", error="Download failed: " + message)

    def install(self, settings, cache, source=None):
        from huggingface_hub import snapshot_download

        missing = [name for name in REQUIRED if locate(name, settings) is None]
        if not missing:
            return
        if "minilm" in missing and _comparable(semantic_model(cache)) != _comparable(
                target_dir(settings, SNAPSHOTS["minilm"])):
            raise ValueError("VIDEO_SEMANTIC_MODEL points to an incomplete custom model. Correct or unset it before downloading.")

        transaction = Path(mkdtemp(prefix=".required-models-", dir=cache))
        downloads = transaction / "downloads"
        previous = transaction / "previous"
        total_bytes = sum(int(SNAPSHOTS[name]["size_bytes"]) for name in missing)
        completed_bytes = 0
        try:
            for index, name in enumerate(missing):
                spec = SNAPSHOTS[name]
                spec_bytes = int(spec["size_bytes"])
                staging = downloads / name

                def report_bytes(done, total, base=completed_bytes, expected=spec_bytes):
                    with self.lock:
                        job = self.jobs.get("required")
                        progress = job.get("progress") if job and job.get("status") == "downloading" else None
                        if progress and total_bytes > 0:
                            progress["bytes_completed"] = min(total_bytes, base + int(done))
                            progress["bytes_total"] = total_bytes

                with self.lock:
                    self.jobs["required"]["progress"] = dict(
                        completed=index, total=len(missing), current=spec["label"],
                        operation="copy" if source else "download",
                        bytes_completed=completed_bytes, bytes_total=total_bytes)
                if source is None:
                    from .model_download import progress_tqdm

                    snapshot_download(repo_id=spec["repo"], revision=spec["revision"],
                                      local_dir=str(staging), allow_patterns=list(spec["files"]),
                                      tqdm_class=progress_tqdm(report_bytes))
                else:
                    existing = offline_snapshot(source, spec)
                    staging.mkdir(parents=True, exist_ok=True)
                    copied = 0
                    for file in spec["files"]:
                        with (existing / file).open("rb") as reader, (staging / file).open("wb") as writer:
                            while chunk := reader.read(1024 * 1024):
                                writer.write(chunk)
                                copied += len(chunk)
                                report_bytes(copied, spec_bytes)
                        shutil.copystat(existing / file, staging / file)
                if not complete(staging, spec["files"], spec["sha256"]):
                    raise ValueError("The download finished without all required model files or failed integrity validation.")
                completed_bytes += spec_bytes
                with self.lock:
                    self.jobs["required"]["progress"].update(completed=index + 1, bytes_completed=completed_bytes)

            with self.lock:
                self.jobs["required"]["progress"].update(completed=len(missing), current="Installing verified snapshots",
                                                         bytes_completed=total_bytes, bytes_total=total_bytes)
            with ExitStack() as rollback:
                for name in missing:
                    # Another installation may have completed while downloading.
                    if locate(name, settings) is not None:
                        continue
                    spec = SNAPSHOTS[name]
                    target = target_dir(settings, spec)
                    ref = target.parents[1] / "refs" / "main"
                    for path in (target.parent, ref.parent):
                        if not path.resolve().is_relative_to(cache):
                            raise ValueError("Model cache path is outside the configured cache: " + str(path))
                        path.mkdir(parents=True, exist_ok=True)
                    if target.is_symlink() or target.is_junction() or (target.exists() and not target.is_dir()):
                        raise ValueError("Cannot safely repair the model path: " + str(target))
                    if ref.is_symlink() or (ref.exists() and not ref.is_file()):
                        raise ValueError("Cannot safely update the model reference: " + str(ref))

                    if target.exists():
                        if complete(target, spec["files"], spec["sha256"]):
                            continue
                        # Preserve user files and the pre-repair state, even on successful repair.
                        previous.mkdir(exist_ok=True)
                        backup = previous / name
                        target.rename(backup)
                        rollback.callback(backup.rename, target)
                    staging = downloads / name
                    staging.rename(target)
                    rollback.callback(target.rename, staging)

                    previous_ref = ref.read_bytes() if ref.is_file() else None
                    if previous_ref is not None:
                        previous.mkdir(exist_ok=True)
                        restore = previous / (name + ".ref")
                        restore.write_bytes(previous_ref)
                    temporary = transaction / (name + ".ref")
                    temporary.write_text(spec["revision"], encoding="utf-8")
                    temporary.replace(ref)
                    if previous_ref is None:
                        rollback.callback(ref.unlink, missing_ok=True)
                    else:
                        rollback.callback(restore.replace, ref)
                if not installed(settings):
                    raise ValueError("The downloaded models are incomplete.")
                rollback.pop_all()
        finally:
            # Only delete disposable files created by this installation. Existing
            # incomplete snapshots remain in the recovery directory after repair.
            shutil.rmtree(downloads, ignore_errors=True)
            for path in transaction.glob("*.ref*"):
                path.unlink(missing_ok=True)
            if previous.is_dir() and not any(previous.iterdir()):
                previous.rmdir()
            if not any(transaction.iterdir()):
                transaction.rmdir()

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
    download = dict(status=job.get("status", "idle"), error=job.get("error"))
    if job.get("progress"):
        download["progress"] = job["progress"]
    return dict(installed=all(model["installed"] for model in models), size_bytes=TOTAL_SIZE,
                models=models, download=download)
