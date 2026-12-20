"""Central path resolution for the AskYourFootage repository.

Every default is derived from the installed repository root, never from the
caller's current working directory. Runtime state, model caches and the
generated frontend build are relocatable through the existing ``VIDEO_*``
environment names; the defaults keep all mutable state inside this checkout.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])).resolve()
US = 1_000_000


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def install_root() -> Path:
    return Path(sys.executable).resolve().parent if frozen() else ROOT


def _resolve(name: str, default: Path) -> Path:
    value = os.getenv(name)
    path = Path(value).expanduser() if value else default
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def research_root() -> Path:
    if frozen():
        return ROOT
    return _resolve("VIDEO_RESEARCH_DIR", ROOT / "backend" / "primitives")


def model_root() -> Path:
    if frozen() or os.getenv("ASKYOURFOOTAGE_DATA_DIR"):
        return data_root() / "models"
    return _resolve("VIDEO_MODEL_DIR", ROOT / "models")


def data_root() -> Path:
    override = os.getenv("ASKYOURFOOTAGE_DATA_DIR")
    if frozen():
        local = os.getenv("LOCALAPPDATA")
        if not override and not local:
            raise RuntimeError("LOCALAPPDATA is unavailable. Set ASKYOURFOOTAGE_DATA_DIR to a writable folder.")
        path = Path(override).expanduser() if override else Path(local) / "AskYourFootage"
        protected = [install_root()]
        protected.extend(Path(value).resolve() for name in ("ProgramFiles", "ProgramFiles(x86)")
                         if (value := os.getenv(name)))
        if not path.is_absolute() or any(path.resolve().is_relative_to(folder) for folder in protected):
            raise RuntimeError("Choose an absolute AskYourFootage data folder outside the installation.")
        return path.resolve()
    if override:
        return _resolve("ASKYOURFOOTAGE_DATA_DIR", ROOT / "runtime")
    return _resolve("VIDEO_DATA_DIR", ROOT / "runtime")


def dist_root() -> Path:
    if frozen():
        return ROOT / "frontend" / "dist"
    return _resolve("VIDEO_DIST_DIR", ROOT / "frontend" / "dist")


def media_root() -> Path:
    if frozen() or os.getenv("ASKYOURFOOTAGE_DATA_DIR"):
        return data_root() / "media"
    return _resolve("VIDEO_MEDIA_DIR", ROOT / "media")


def clip_cache() -> Path:
    if frozen():
        return model_root() / "clip"
    return _resolve("VIDEO_CLIP_CACHE", model_root() / "clip")


def semantic_model(cache: Path | None = None) -> Path:
    return _resolve(
        "VIDEO_SEMANTIC_MODEL",
        (clip_cache() if cache is None else cache) / "models--Qdrant--all-MiniLM-L6-v2-onnx"
        / "snapshots" / "d13954661f83248295ba75c1ed411eef3b7b936e",
    )


def whisper_dir() -> Path | None:
    value = os.getenv("VIDEO_WHISPER_DIR")
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def speech_settings() -> Path:
    if frozen():
        return data_root() / "settings" / "transcription.json"
    return _resolve("VIDEO_SPEECH_SETTINGS", data_root() / "settings" / "transcription.json")


def database_path() -> Path:
    if frozen():
        return data_root() / "workspaces" / "library.sqlite3"
    return _resolve("VIDEO_DB", data_root() / "workspaces" / "library.sqlite3")


def research_dir() -> Path:
    """Research package root, honoring the one-release legacy alias."""
    if frozen():
        return research_root()
    configured = os.getenv("VIDEO_RESEARCH_DIR")
    if configured:
        path = Path(configured).expanduser()
        return (path if path.is_absolute() else ROOT / path).resolve()
    legacy = os.getenv("VIDEO_TEST2_DIR")
    if legacy:
        path = Path(legacy).expanduser()
        return (path if path.is_absolute() else ROOT / path).resolve()
    return (ROOT / "backend" / "primitives").resolve()


def runtime_dirs() -> dict[str, Path]:
    data = data_root()
    return {
        "workspaces": data / "workspaces",
        "grants": data / "grants",
        "cache": data / "cache",
        "logs": data / "logs",
        "relocation": data / "relocation",
        "acceptance": data / "acceptance",
        "temp": data / "temp",
    }


def ensure_runtime_dirs() -> dict[str, Path]:
    paths = runtime_dirs()
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


# Compatibility constants for existing backend modules and scripts. They are
# evaluated at import; all application entry points set their environment
# before importing backend modules.
RESEARCH_ROOT = research_root()
MODEL_ROOT = model_root()
DATA_ROOT = data_root()
DIST_ROOT = dist_root()
MEDIA_ROOT = media_root()
CLIP_CACHE = clip_cache()
SEMANTIC_MODEL = semantic_model()
WHISPER_DIR = whisper_dir()
DATABASE = database_path()
