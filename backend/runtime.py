"""Safe workspace startup and diagnostics without loading models or calling providers."""
from contextlib import contextmanager
from dataclasses import asdict
from importlib.util import find_spec
from os import access, name, W_OK
from shutil import disk_usage, which

from . import paths
from .config import ConfigurationError
from .required_models import installed as required_models_installed
from .speech_models import CATALOG, VULKAN_MODEL, active, locate, prefers_cpp


def speech_variant():
    if paths.frozen():
        if (paths.ROOT / "resources" / "whisper-vulkan").is_dir():
            return "vulkan"
        if (paths.ROOT / "resources" / "cuda").is_dir():
            return "cuda"
    return "cpu"


@contextmanager
def workspace_owner(database):
    """Keep one API process responsible for a workspace, independent of port."""
    database = database.resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    with database.with_name(database.name + ".runtime.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            import msvcrt
        except ImportError:
            import fcntl
            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            acquire()
        except OSError:
            raise ConfigurationError("This workspace is already served by another backend. Use its port or choose another database.") from None
        yield


def capabilities(engine):
    settings = engine.settings
    speech = active(settings)
    whisper = speech["installed"]
    whisper_files = any(locate(name, settings) is not None for name in CATALOG
                        if name != VULKAN_MODEL or prefers_cpp(settings))
    grant = engine.reasoner.workspace_modalities() if settings.cloud else set()
    deps = {name: find_spec(name) is not None for name in ("av", "fastembed", "faster_whisper", "onnxruntime")}
    issues = []
    if not whisper and speech["source"] == "selected":
        issues.append(speech["label"] + " is selected for transcription but is not installed. Download it in Settings.")
    elif not whisper and whisper_files:
        issues.append("No transcription model is selected. Choose an installed model in Settings to enable automatic transcription.")
    elif not whisper:
        issues.append("Download or import the GGML Vulkan model or a Faster Whisper model in Settings."
                      if prefers_cpp(settings) else
                      "Set VIDEO_WHISPER_DIR to an installed Faster Whisper snapshot to enable automatic transcription.")
    if settings.cloud_enabled and not grant:
        issues.append("Cloud is enabled but the current provider has no matching workspace authorization.")
    if not all(deps.values()):
        issues.append("Install the missing local runtime dependencies listed in requirements.txt.")
    return {
        "mode": "cloud" if settings.cloud_enabled else "local",
        "provider": settings.provider, "model": settings.reasoner_model,
        "reasoning_modes": ["local", "cloud"] if settings.cloud else ["local"],
        "cloud_enabled": settings.cloud_enabled, "workspace_authorized": bool(grant),
        "native_recording_picker": name == "nt" and bool(which("powershell.exe")),
        "authorized_modalities": sorted(grant or ()), "credentials_configured": bool(settings.api_key),
        "dependencies": deps, "models": {"whisper_snapshot": whisper, "whisper_files_installed": whisper_files,
                                          "clip_cache_directory": settings.clip_cache.is_dir(),
                                          "required_models_installed": required_models_installed(settings)},
        "speech_variant": speech_variant(),
        "gpu_probe_tool": bool(which("nvidia-smi")), "admission": asdict(engine.ingestion.resources),
        "storage": {"writable": access(settings.database.parent, W_OK), "free_bytes": disk_usage(settings.database.parent).free},
        "issues": issues,
    }
