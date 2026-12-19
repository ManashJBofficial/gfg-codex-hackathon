import json
import os
from pathlib import Path
from threading import Lock, Thread

from .paths import model_root

REQUIRED = ("config.json", "model.bin", "tokenizer.json")
RECOMMENDED = "large-v3-turbo"
CATALOG = {
    "large-v3-turbo": dict(
        label="Faster Whisper Large-v3-Turbo", short="Large-v3-Turbo",
        repo="mobiuslabsgmbh/faster-whisper-large-v3-turbo", revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        files=("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"),
        size=1_621_665_983,
        summary="More accurate names, specialist terms and language detection. "
                "Uses about 1.3 GB of GPU memory and runs slower on CPU-only machines."),
    "small": dict(
        label="Faster Whisper Small", short="Small",
        repo="Systran/faster-whisper-small", revision="536b0662742c02347bc0e980a01041f333bce120",
        files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
        size=486_212_372,
        summary="Smaller download and faster on CPU-only machines, with lower accuracy."),
}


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
    files = CATALOG[name]["files"]
    return next((path for path in candidates(name, settings) if complete(path, files)), None)


def read_preference(settings):
    path = settings.speech_preferences
    if path is None:
        return None
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8")).get("model")
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in CATALOG else None


def write_preference(settings, name):
    if name not in CATALOG:
        raise ValueError("Choose a supported transcription model.")
    if settings.speech_preferences is None:
        raise ValueError("Transcription preferences are unavailable for this workspace.")
    path = Path(settings.speech_preferences)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps({"model": name}), encoding="utf-8")
    staged.replace(path)


def active(settings):
    selected = read_preference(settings)
    if selected:
        path = locate(selected, settings)
        return dict(name=selected, label=CATALOG[selected]["label"], path=path, source="selected",
                    installed=path is not None)
    name = identify(settings.whisper)
    label = CATALOG[name]["label"] if name in CATALOG else "Launcher-configured Faster Whisper model" if name else None
    return dict(name=name, label=label, path=settings.whisper, source="launcher" if settings.whisper else "none",
                installed=complete(settings.whisper))


def configured(settings):
    return bool(settings.whisper is not None or read_preference(settings))


def recommended_activation(settings):
    return not configured(settings)


def transcriber(settings):
    model = active(settings)
    if model["source"] == "selected" and not model["installed"]:
        raise ValueError(model["label"] + " is selected for transcription but is not installed. "
                         "Download it in Settings or choose another transcription model.")
    if not model["installed"]:
        raise ValueError("Set VIDEO_WHISPER_DIR to the existing offline Faster Whisper Small snapshot.")
    return model


class Downloads:
    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def start(self, settings, name, activate=False):
        if name not in CATALOG:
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
        Thread(target=self.run, args=(settings, name), name="speech-model-download", daemon=True).start()

    def run(self, settings, name):
        spec = CATALOG[name]
        target = download_dir(name)
        staging = target.with_name("." + name + ".partial")
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=staging,
                              allow_patterns=list(spec["files"]))
            if not complete(staging, spec["files"]):
                raise ValueError("The download finished without all required model files.")
            if target.exists():
                raise ValueError("A different folder already exists at " + str(target) + ".")
            staging.replace(target)
            with self.lock:
                activate = self.jobs[name]["activate"]
                self.jobs[name] = dict(status="ready", error=None, activate=False)
            if activate:
                write_preference(settings, name)
        except Exception as error:
            message = str(error).splitlines()[0][:300] if str(error) else type(error).__name__
            with self.lock:
                self.jobs[name] = dict(status="failed", error="Download failed: " + message, activate=False)

    def status(self, name):
        with self.lock:
            job = dict(self.jobs.get(name) or {})
        return job


DOWNLOADS = Downloads()


def overview(settings, downloads=DOWNLOADS):
    current = active(settings)
    models = []
    for name, spec in CATALOG.items():
        job = downloads.status(name)
        location = locate(name, settings)
        models.append(dict(name=name, label=spec["label"], short_label=spec["short"], summary=spec["summary"],
                           recommended=name == RECOMMENDED, size_bytes=spec["size"], installed=location is not None,
                           active=current["name"] == name and current["installed"],
                           download=dict(status=job.get("status", "idle"), error=job.get("error"))))
    return dict(active=dict(name=current["name"], label=current["label"], source=current["source"],
                            installed=current["installed"]),
                selected=read_preference(settings), recommended=RECOMMENDED, device=settings.audio_device,
                preselected=RECOMMENDED if recommended_activation(settings) else None, models=models)


def speech_label(windows, track, start):
    name = next((model for window_track, low, high, model in windows
                 if window_track == track and low <= start < high), None)
    return CATALOG[name]["label"] if name in CATALOG else "Faster Whisper"
