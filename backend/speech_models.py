import json
import os
from pathlib import Path
import shutil
from threading import Lock, Thread
from uuid import uuid4

from . import required_models
from .paths import model_root

REQUIRED = ("config.json", "model.bin", "tokenizer.json")
RECOMMENDED = "large-v3-turbo"
VULKAN_MODEL = "ggml-large-v3-turbo-q5_0"
CATALOG = {
    "large-v3-turbo": dict(
        label="Faster Whisper Large-v3-Turbo", short="Large-v3-Turbo",
        repo="mobiuslabsgmbh/faster-whisper-large-v3-turbo", revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        files=("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"),
        size=1_621_665_983,
        sha256="e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
        summary="More accurate names, specialist terms and language detection. "
                "Uses about 1.3 GB of GPU memory and runs slower on CPU-only machines."),
    "small": dict(
        label="Faster Whisper Small", short="Small",
        repo="Systran/faster-whisper-small", revision="536b0662742c02347bc0e980a01041f333bce120",
        files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
        size=486_212_372,
        sha256="3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
        summary="Smaller download and faster on CPU-only machines, with lower accuracy."),
    VULKAN_MODEL: dict(
        label="Whisper.cpp Large-v3-Turbo Q5 (Vulkan)", short="Turbo Q5",
        repo="ggerganov/whisper.cpp", revision="98aa99a0a9db05ae2342309f5096248665f7cba3",
        files=("ggml-large-v3-turbo-q5_0.bin",), weight_name="ggml-large-v3-turbo-q5_0.bin",
        size=574_041_195,
        sha256="394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        summary="Quantized Whisper model for Vulkan GPUs. Runs on CPU if GPU initialization fails."),
}


def prefers_cpp(settings):
    return settings.speech_backend == "whisper_cpp" or settings.audio_device == "vulkan"


def recommended(settings):
    return VULKAN_MODEL if prefers_cpp(settings) else RECOMMENDED


def verified(path, spec):
    weight = spec.get("weight_name", "model.bin")
    if weight != "model.bin":
        try:
            if (Path(path) / weight).stat().st_size != spec["size"]:
                return False
        except OSError:
            return False
    return required_models.complete(path, spec["files"], spec["sha256"], weight)


def complete(path, files=REQUIRED):
    return bool(path) and all((Path(path) / name).is_file() for name in files)


def hub_cache():
    configured = os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
    if configured:
        return Path(configured).expanduser()
    home = os.getenv("HF_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".cache" / "huggingface") / "hub"


def download_dir(name):
    return model_root() / "whisper" / name


def identify(path):
    if path is None:
        return None
    text = str(path).replace("\\", "/").lower()
    for name, spec in CATALOG.items():
        if spec["repo"].split("/")[1].lower() in text:
            return name
    resolved = Path(path).resolve()
    for name in CATALOG:
        if resolved == download_dir(name).resolve():
            return name
    if resolved == (model_root() / "whisper").resolve():
        return "small"
    return "custom"


def candidates(name, settings):
    spec = CATALOG[name]
    paths = [download_dir(name)]
    if name == "small":
        paths.append(model_root() / "whisper")
    if settings.whisper is not None and identify(settings.whisper) == name:
        paths.append(settings.whisper)
    snapshots = hub_cache() / ("models--" + spec["repo"].replace("/", "--")) / "snapshots"
    paths.append(snapshots / spec["revision"])
    if snapshots.is_dir():
        paths.extend(sorted(item for item in snapshots.iterdir() if item.name != spec["revision"]))
    return paths


def locate(name, settings):
    spec = CATALOG[name]
    for path in candidates(name, settings):
        if name == VULKAN_MODEL or path == download_dir(name) or path.name == spec["revision"]:
            valid = verified(path, spec)
        else:
            # Existing launcher-configured/legacy models retain their supported layout.
            valid = complete(path, spec["files"])
        if valid:
            return path
    return None


def read_preference(settings, *, cpu=False):
    path = settings.speech_preferences
    if path is None:
        return None
    try:
        key = "vulkan_model" if prefers_cpp(settings) and not cpu else "model"
        value = json.loads(Path(path).read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in CATALOG and (value != VULKAN_MODEL or prefers_cpp(settings) and not cpu) else None


def write_preference(settings, name):
    if name not in CATALOG or name == VULKAN_MODEL and not prefers_cpp(settings):
        raise ValueError("Choose a supported transcription model.")
    if settings.speech_preferences is None:
        raise ValueError("Transcription preferences are unavailable for this workspace.")
    path = Path(settings.speech_preferences)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        try:
            preferences = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(preferences, dict):
                preferences = {}
        except (OSError, ValueError):
            preferences = {}
        preferences["vulkan_model" if prefers_cpp(settings) else "model"] = name
        staged.write_text(json.dumps(preferences), encoding="utf-8")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def faster_whisper_active(settings, selected=None):
    selected = selected or read_preference(settings, cpu=True)
    if selected:
        path = locate(selected, settings)
        return dict(name=selected, label=CATALOG[selected]["label"], path=path, source="selected",
                    installed=path is not None)
    name = identify(settings.whisper)
    label = CATALOG[name]["label"] if name in CATALOG else "Launcher-configured Faster Whisper model" if name else None
    return dict(name=name, label=label, path=settings.whisper, source="launcher" if settings.whisper else "none",
                installed=complete(settings.whisper))


def cpu_fallback(settings):
    model = faster_whisper_active(settings)
    if model["installed"]:
        return model
    for name in (RECOMMENDED, "small"):
        if (path := locate(name, settings)) is not None:
            return dict(name=name, label=CATALOG[name]["label"], path=path, source="fallback", installed=True)
    return None


def active(settings):
    if not prefers_cpp(settings):
        return faster_whisper_active(settings)
    selected = read_preference(settings)
    if selected and selected != VULKAN_MODEL:
        return faster_whisper_active(settings, selected)
    path = locate(VULKAN_MODEL, settings)
    if path is not None:
        return dict(name=VULKAN_MODEL, label=CATALOG[VULKAN_MODEL]["label"],
                    path=path / CATALOG[VULKAN_MODEL]["weight_name"], source="selected" if selected else "launcher",
                    installed=True, fallback_model=cpu_fallback(settings))
    fallback = cpu_fallback(settings)
    if fallback:
        return fallback | {"fallback_reason": "Vulkan GGML model is missing; using Faster Whisper CPU"}
    if selected:
        return dict(name=selected, label=CATALOG[selected]["label"], path=None, source="selected", installed=False)
    return faster_whisper_active(settings)


def configured(settings):
    return bool(settings.whisper is not None or read_preference(settings) or
                prefers_cpp(settings) and (active(settings)["installed"] or read_preference(settings, cpu=True)))


def recommended_activation(settings):
    return not read_preference(settings) if prefers_cpp(settings) else not configured(settings)


def transcriber(settings):
    model = active(settings)
    if model["source"] == "selected" and not model["installed"]:
        raise ValueError(model["label"] + " is selected for transcription but is not installed. "
                         "Download it in Settings or choose another transcription model.")
    if not model["installed"]:
        if prefers_cpp(settings):
            raise ValueError("Download the GGML Vulkan model or an offline Faster Whisper model in Settings.")
        raise ValueError("Set VIDEO_WHISPER_DIR to the existing offline Faster Whisper Small snapshot.")
    return model


class Downloads:
    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def start(self, settings, name, activate=False, source=None):
        if name not in CATALOG or name == VULKAN_MODEL and not prefers_cpp(settings):
            raise ValueError("Choose a supported transcription model.")
        with self.lock:
            job = self.jobs.get(name)
            if job and job["status"] == "downloading":
                job["activate"] = job["activate"] or activate
                return
            if locate(name, settings) is not None:
                if activate:
                    write_preference(settings, name)
                return
            self.jobs[name] = dict(status="downloading", error=None, activate=activate)
        Thread(target=self.run, args=(settings, name, source), name="speech-model-download", daemon=True).start()

    def run(self, settings, name, source=None):
        spec = CATALOG[name]
        target = download_dir(name)
        staging = target.with_name(".import-" + name + "-" + uuid4().hex if source else "." + name + ".partial")
        total_bytes = max(1, int(spec["size"]))

        def report_bytes(done, total):
            with self.lock:
                job = self.jobs.get(name)
                if job and job.get("status") == "downloading":
                    limit = max(1, int(total or total_bytes))
                    job["bytes_total"] = limit
                    job["bytes_completed"] = max(0, min(int(done), limit))
        try:
            from filelock import FileLock
            from huggingface_hub import snapshot_download

            target.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(target.parent / ("." + name + ".lock"))):
                if locate(name, settings) is None:
                    if staging.is_symlink() or staging.is_junction() or target.is_symlink() or target.is_junction():
                        raise ValueError("Cannot install into a linked transcription model folder.")
                    with self.lock:
                        self.jobs[name].update(staging=staging, operation="copy" if source else "download",
                                               bytes_completed=0, bytes_total=total_bytes)
                    if source is None:
                        from .model_download import progress_tqdm

                        snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=staging,
                                          allow_patterns=list(spec["files"]), tqdm_class=progress_tqdm(report_bytes))
                    else:
                        root = Path(source)
                        extra = [root / name, root / "whisper" / name, root / "models" / "whisper" / name]
                        if name == "small":
                            extra.extend((root / "whisper", root / "models" / "whisper"))
                        existing = required_models.offline_snapshot(root, spec, extra=extra,
                                                                    weight_name=spec.get("weight_name", "model.bin"))
                        staging.mkdir(parents=True, exist_ok=True)
                        copied = 0
                        for file in spec["files"]:
                            with (existing / file).open("rb") as reader, (staging / file).open("wb") as writer:
                                while chunk := reader.read(1024 * 1024):
                                    writer.write(chunk)
                                    copied += len(chunk)
                                    report_bytes(copied, total_bytes)
                            shutil.copystat(existing / file, staging / file)
                    if not verified(staging, spec):
                        # Preserve a failed transfer outside the active snapshot so a retry starts fresh.
                        if staging.is_dir():
                            staging.rename(target.with_name(".failed-" + name + "-" + uuid4().hex))
                        raise ValueError("The downloaded transcription model is incomplete or failed integrity validation.")
                    backup = None
                    if target.exists():
                        if not target.is_dir():
                            raise ValueError("Cannot safely repair the transcription model path.")
                        backup = target.with_name(".previous-" + name + "-" + uuid4().hex)
                        target.rename(backup)
                    try:
                        staging.rename(target)
                    except OSError:
                        if backup is not None:
                            backup.rename(target)
                        raise
                with self.lock:
                    if self.jobs[name]["activate"]:
                        write_preference(settings, name)
                    self.jobs[name] = dict(status="ready", error=None, activate=False)
        except Exception as error:
            message = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
            with self.lock:
                self.jobs[name] = dict(status="failed", error="Download failed: " + message, activate=False)

    def status(self, name):
        with self.lock:
            job = dict(self.jobs.get(name) or {})
        staging = job.pop("staging", None)
        if staging is not None and job.get("status") == "downloading":
            files = CATALOG[name]["files"]
            progress = dict(completed=sum((staging / file).is_file() for file in files),
                            total=len(files), operation=job.pop("operation", "download"))
            total_bytes = int(job.pop("bytes_total", 0) or 0)
            completed_bytes = int(job.pop("bytes_completed", 0) or 0)
            if total_bytes > 0:
                progress.update(bytes_completed=min(completed_bytes, total_bytes), bytes_total=total_bytes)
            job["progress"] = progress
        return job


DOWNLOADS = Downloads()


def overview(settings, downloads=DOWNLOADS):
    current = active(settings)
    models = []
    for name, spec in CATALOG.items():
        if name == VULKAN_MODEL and not prefers_cpp(settings):
            continue
        job = downloads.status(name)
        location = locate(name, settings)
        download = dict(status=job.get("status", "idle"), error=job.get("error"))
        if job.get("progress"):
            download["progress"] = job["progress"]
        models.append(dict(name=name, label=spec["label"], short_label=spec["short"], summary=spec["summary"],
                           recommended=name == recommended(settings), size_bytes=spec["size"], installed=location is not None,
                           active=current["name"] == name and current["installed"],
                           download=download))
    return dict(active=dict(name=current["name"], label=current["label"], source=current["source"],
                            installed=current["installed"], fallback_reason=current.get("fallback_reason")),
                selected=read_preference(settings), recommended=recommended(settings), device=settings.audio_device,
                preselected=recommended(settings) if recommended_activation(settings) else None, models=models)


def speech_label(windows, track, start):
    name = next((model for window_track, low, high, model in windows
                 if window_track == track and low <= start < high), None)
    return CATALOG[name]["label"] if name in CATALOG else "Faster Whisper"
