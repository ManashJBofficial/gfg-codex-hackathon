"""Desktop-only environment, loopback service lifetime and offline smoke checks."""
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from . import paths

_loopback = build_opener(ProxyHandler({}))


def resolve_ffmpeg(bundle=None, override=None):
    """Resolve a complete pair. An explicit directory takes precedence."""
    bundle = paths.ROOT if bundle is None else Path(bundle)
    override = override if override is not None else os.getenv("ASKYOURFOOTAGE_FFMPEG_DIR")
    for directory in ([Path(override).expanduser()] if override else [bundle / "resources" / "ffmpeg"]):
        pair = tuple(directory / name for name in ("ffmpeg.exe", "ffprobe.exe"))
        if all(path.is_file() for path in pair):
            return tuple(path.resolve() for path in pair)
        if override:
            raise RuntimeError("ASKYOURFOOTAGE_FFMPEG_DIR must contain ffmpeg.exe and ffprobe.exe.")
    pair = tuple(shutil.which(name) for name in ("ffmpeg", "ffprobe"))
    if all(pair):
        return tuple(Path(path).resolve() for path in pair)
    raise RuntimeError("FFmpeg and FFprobe are missing. Reinstall the complete AskYourFootage Windows release or set ASKYOURFOOTAGE_FFMPEG_DIR.")


def prepare_environment(*, check_ffmpeg=True):
    """Configure only this process, before importing FastAPI or model libraries."""
    data = paths.data_root()
    speech_device_override = os.getenv("VIDEO_AUDIO_DEVICE")
    speech_backend_override = os.getenv("VIDEO_SPEECH_BACKEND")
    # Check junctions and symlinks as well as lexical paths before any writes.
    directories = [data / name for name in (
        "workspaces", "models", "models/clip", "models/whisper", "media", "settings",
        "logs", "credentials", "grants", "cache", "cache/huggingface", "cache/webview", "temp",
    )]
    for directory in directories:
        if not directory.resolve().is_relative_to(data) or (paths.frozen() and directory.resolve().is_relative_to(paths.install_root())):
            raise RuntimeError(f"The data directory contains a folder outside it: {directory}")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    cache = data / "cache"
    os.environ.update({
        "VIDEO_DATA_DIR": str(data), "VIDEO_MODEL_DIR": str(data / "models"),
        "VIDEO_CLIP_CACHE": str(data / "models" / "clip"),
        "VIDEO_MEDIA_DIR": str(data / "media"), "VIDEO_DB": str(data / "workspaces" / "library.sqlite3"),
        "VIDEO_SPEECH_SETTINGS": str(data / "settings" / "transcription.json"),
        "VIDEO_PRIMITIVES_TEMP": str(cache / "primitives"),
        "VIDEO_DIST_DIR": str(paths.dist_root()), "VIDEO_SERVE_FRONTEND": "1",
        "VIDEO_RESEARCH_DIR": str(paths.research_root()),
        "HF_HOME": str(cache / "huggingface"), "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "HF_XET_CACHE": str(cache / "huggingface" / "xet"), "HF_ASSETS_CACHE": str(cache / "huggingface" / "assets"),
        "XDG_CACHE_HOME": str(cache), "TEMP": str(data / "temp"), "TMP": str(data / "temp"),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "VIDEO_CLIP_DEVICE": "cpu", "VIDEO_AUDIO_DEVICE": "cpu", "VIDEO_DECODE_BACKEND": "cpu",
        "VIDEO_SPEECH_BACKEND": "auto",
    })
    # Model imports are explicit and go through the managed cache. Ignore stale
    # launcher paths from a development shell when starting an installed app.
    for name in ("VIDEO_SEMANTIC_MODEL", "VIDEO_WHISPER_DIR", "VIDEO_TEST2_DIR", "HUGGINGFACE_HUB_CACHE"):
        os.environ.pop(name, None)
    if paths.frozen() and (paths.ROOT / "resources" / "cuda").is_dir():
        from .config import load_research

        load_research()
        from src.cuda_runtime import configure_cuda_libraries

        # Register the bundled libraries before FastAPI, VAD or Whisper imports.
        if configure_cuda_libraries():
            os.environ["VIDEO_AUDIO_DEVICE"] = "auto"
    if paths.frozen() and (paths.ROOT / "resources" / "whisper-vulkan").is_dir():
        os.environ["VIDEO_SPEECH_BACKEND"] = speech_backend_override or "whisper_cpp"
        os.environ["VIDEO_AUDIO_DEVICE"] = speech_device_override or (
            "cpu" if speech_backend_override == "faster_whisper" else "vulkan")
    if check_ffmpeg:
        configure_media_tools()
    return data


def configure_media_tools():
    ffmpeg, ffprobe = resolve_ffmpeg()
    parents = list(dict.fromkeys([str(ffmpeg.parent), str(ffprobe.parent)]))
    os.environ["PATH"] = os.pathsep.join(parents + [os.environ.get("PATH", "")])
    os.environ["ASKYOURFOOTAGE_FFMPEG_EXE"] = str(ffmpeg)
    os.environ["ASKYOURFOOTAGE_FFPROBE_EXE"] = str(ffprobe)
    if not (paths.dist_root() / "index.html").is_file():
        raise RuntimeError("The built frontend is missing. Reinstall AskYourFootage or build the frontend first.")


@contextmanager
def local_backend(app, timeout=90):
    """Reserve a loopback socket before Uvicorn starts, avoiding port races."""
    import uvicorn

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None,
                               access_log=False, loop="asyncio", http="h11", ws="none",
                               timeout_graceful_shutdown=15)
        server = uvicorn.Server(config)
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, name="desktop-api", daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + timeout
            while worker.is_alive() and time.monotonic() < deadline:
                if server.started:
                    try:
                        with _loopback.open(url + "/api/system/capabilities", timeout=3) as response:
                            if response.status == 200:
                                break
                    except (OSError, URLError):
                        pass
                time.sleep(.15)
            else:
                raise RuntimeError("The local backend did not become ready. Review the desktop log.")
            yield url
        finally:
            server.should_exit = True
            worker.join(timeout=120)
            if worker.is_alive():
                logging.error("Backend shutdown is still waiting for local work to finish.")
                worker.join()


def smoke_checks(url, data):
    """Exercise the actual frozen HTTP service without inference or model downloads."""
    import importlib
    import re

    checks = {}
    routes = ["/", "/projects", "/projects/library/library", "/docs", "/openapi.json",
              "/api/system/capabilities", "/api/system/setup", "/api/system/setup/recommended-models"]
    if paths.frozen():
        routes.extend(("/redoc", "/docs-assets/swagger-ui-bundle.js", "/docs-assets/swagger-ui.css",
                       "/docs-assets/redoc.standalone.js"))
    for route in routes:
        with _loopback.open(url + route, timeout=15) as response:
            checks[route] = response.status
            if route == "/":
                html = response.read().decode("utf-8")
                asset = re.search(r'src="(/assets/[^"\s]+\.js)"', html)
                if asset is None:
                    raise RuntimeError("The packaged index is missing its production JavaScript entry.")
                with _loopback.open(url + asset[1], timeout=10) as script:
                    checks[asset[1]] = script.status
    for route, headers, expected in (("/api/no-such-route", {}, 404),
                                      ("/api/system/capabilities", {"Origin": "https://example.invalid"}, 403)):
        try:
            with _loopback.open(Request(url + route, headers=headers), timeout=5):
                raise RuntimeError(f"Unexpected success for {route}")
        except HTTPError as error:
            if error.code != expected:
                raise
            checks[f"{expected} {route}"] = error.code
    for module in ("av", "onnxruntime", "fastembed", "faster_whisper", "ctranslate2", "tokenizers", "huggingface_hub", "webview"):
        importlib.import_module(module)
        checks[module] = "imported"
    for binary in resolve_ffmpeg():
        result = subprocess.run([str(binary), "-version"], check=True, capture_output=True,
                                text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        checks[binary.name] = {"path": str(binary), "version": result.stdout.splitlines()[0]}
    import av
    from backend.media import register_metadata
    from faster_whisper.utils import get_assets_path
    from onnxruntime import InferenceSession

    # Decode a disposable synthetic recording and initialize the library's VAD
    # asset on CPU. Neither operation requires downloading an application model.
    fixture = data / "temp" / "desktop-smoke.mp4"
    subprocess.run([str(resolve_ffmpeg()[0]), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=red:s=64x64:r=10:d=0.5", "-c:v", "libx264", str(fixture)],
                   check=True, capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    asset, stream, _ = register_metadata(fixture)
    with av.open(str(fixture)) as video:
        if next(video.decode(video=0), None) is None or asset.duration <= 0:
            raise RuntimeError("Bundled FFmpeg/PyAV could not decode the synthetic recording")
    fixture.unlink()
    checks["media_probe_and_decode"] = "passed"
    vad = Path(get_assets_path()) / "silero_vad_v6.onnx"
    session = InferenceSession(str(vad), providers=["CPUExecutionProvider"])
    checks["onnx_cpu_vad"] = session.get_providers()
    from .credential_vault import protect
    marker = b"AskYourFootage synthetic smoke check"
    if protect(protect(marker), decrypt=True) != marker:
        raise RuntimeError("Windows DPAPI round-trip failed.")
    checks["DPAPI"] = "round-trip passed"
    receipt = {"data_dir": str(data), "frozen": paths.frozen(), "checks": checks}
    (data / "logs" / "headless-smoke.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    logging.info("Desktop smoke checks passed.")
    return receipt


def loaded_cuda_libraries():
    """Inspect actual mapped NVIDIA DLLs, including any outside the bundle."""
    import psutil

    result = {}
    for mapping in psutil.Process().memory_maps(grouped=True):
        name = Path(mapping.path).name
        normalized = name.casefold()
        if normalized.endswith(".dll") and normalized.startswith(("cublas", "cudnn", "cudart", "nvrtc", "nvblas", "nvcuda")):
            if name in result and result[name] != mapping.path:
                raise RuntimeError(f"Multiple mapped copies of CUDA library {name}")
            result[name] = mapping.path
    return result


def cuda_smoke_checks(url, data, model_path=None, audio_path=None):
    """Run a local synthetic transcription through the production speech processor."""
    import ctranslate2
    from faster_whisper import decode_audio

    with _loopback.open(url + "/api/system/capabilities", timeout=15) as response:
        admission = json.load(response)["admission"]
    try:
        count = ctranslate2.get_cuda_device_count()
        cuda_error = None
    except (RuntimeError, OSError) as error:
        count, cuda_error = 0, str(error)
    receipt = {"frozen": paths.frozen(), "data_dir": str(data), "admission": admission,
               "ctranslate2_version": ctranslate2.__version__, "cuda_device_count": count,
               "cuda_probe_error": cuda_error, "transcription": None}
    if model_path is not None:
        import numpy as np
        from .audio_processing import SpeechProcessor, activity, RATE
        from .config import US
        from src.media import Asset

        signal = decode_audio(str(audio_path), sampling_rate=RATE)
        spans = activity(signal, np.ones(len(signal), dtype=bool))
        if not spans:
            raise RuntimeError("The smoke audio contains no detected speech")
        duration = round(len(signal) / RATE * US)
        asset = Asset("cuda-smoke", "synthetic", str(audio_path), 0, duration, [])
        processor = SpeechProcessor(model_path, device=admission["audio_device"])
        rows, metrics = processor.recognize(asset, 1, signal, spans, 0, duration)
        recognizer = processor.recognizer
        receipt["transcription"] = {"model": model_path.name, "audio_seconds": len(signal) / RATE,
                                    "metrics": metrics, "attempts": recognizer.attempts,
                                    "ctranslate2_device": recognizer.model.model.device,
                                    "ctranslate2_compute_type": recognizer.model.model.compute_type,
                                    "text": " ".join(row[7] for row in rows),
                                    "evidence_devices": sorted({json.loads(row[8])["device"] for row in rows})}
        if not rows:
            raise RuntimeError("The smoke transcription returned no speech evidence")
    receipt["loaded_libraries"] = loaded_cuda_libraries()
    (data / "logs" / "cuda-smoke.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def vulkan_smoke_checks(url, data, model_path=None, audio_path=None, fallback_model=None):
    """Exercise the production recognizer with a disposable local spoken fixture."""
    import numpy as np
    from faster_whisper import decode_audio
    from .audio_processing import SpeechProcessor, activity, RATE
    from .config import Settings, US
    from .speech_models import CATALOG, VULKAN_MODEL, transcriber, verified
    from .vulkan_speech import probe_vulkan, server_path
    from src.media import Asset

    with _loopback.open(url + "/api/system/capabilities", timeout=15) as response:
        admission = json.load(response)["admission"]
    receipt = {"frozen": paths.frozen(), "data_dir": str(data), "admission": admission,
               "vulkan_probe": probe_vulkan(), "worker": str(server_path()), "transcription": None}
    if model_path is not None or fallback_model is not None:
        if model_path is not None:
            spec = CATALOG[VULKAN_MODEL]
            if model_path.name != spec["weight_name"] or not verified(model_path.parent, spec):
                raise RuntimeError("The Vulkan smoke model did not match the pinned GGML file.")
            model = dict(path=model_path, name=VULKAN_MODEL)
        else:
            model = transcriber(Settings(whisper=fallback_model, speech_backend="whisper_cpp",
                                         audio_device="vulkan"))
        signal = decode_audio(str(audio_path), sampling_rate=RATE)
        spans = activity(signal, np.ones(len(signal), dtype=bool))
        if not spans:
            raise RuntimeError("The smoke audio contains no detected speech")
        duration = round(len(signal) / RATE * US)
        asset = Asset("vulkan-smoke", "synthetic", str(audio_path), 0, duration, [])
        processor = SpeechProcessor(model["path"], device=admission["audio_device"], model_name=model["name"],
                                    fallback_reason=model.get("fallback_reason"))
        try:
            rows, metrics = processor.recognize(asset, 1, signal, spans, 0, duration)
            if not rows:
                raise RuntimeError("The smoke transcription returned no speech evidence")
            receipt["transcription"] = {"audio_seconds": len(signal) / RATE, "metrics": metrics,
                                        "text": " ".join(row[7] for row in rows),
                                        "evidence_devices": sorted({json.loads(row[8])["device"] for row in rows}),
                                        "words": sum(len(json.loads(row[8])["words"]) for row in rows)}
        finally:
            processor.close()
    (data / "logs" / "vulkan-smoke.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
