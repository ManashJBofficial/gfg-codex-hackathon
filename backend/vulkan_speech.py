"""Local whisper.cpp v1.9.5 worker and source-clock transcript normalization."""
import ctypes
from collections import deque
import http.client
import io
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import socket
import subprocess
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4
import wave

import numpy as np

from . import paths

VERSION = "v1.9.5"
RATE = 16_000


class SpeechStopped(Exception):
    """A pause or cancellation before a window was committed."""


class WorkerError(RuntimeError):
    pass


def server_path():
    override = os.getenv("VIDEO_WHISPER_CPP_SERVER")
    if override:
        return Path(override).expanduser().resolve()
    return paths.ROOT / ("resources/whisper-vulkan" if paths.frozen() else
                         "runtime/packaging/inputs/whisper-vulkan") / "whisper-server.exe"


def probe_vulkan():
    """Check the Windows driver loader and enumerate devices without allocating VRAM."""
    if not server_path().is_file():
        return "whisper_cpp_runtime_missing"
    if os.name != "nt":
        return "vulkan_windows_runtime_required"

    class InstanceInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                    ("flags", ctypes.c_uint32), ("pApplicationInfo", ctypes.c_void_p),
                    ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.c_void_p),
                    ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.c_void_p)]

    try:
        loader = ctypes.WinDLL("vulkan-1.dll", winmode=0x800)  # System32 only
        instance = ctypes.c_void_p()
        if loader.vkCreateInstance(ctypes.byref(InstanceInfo(1)), None, ctypes.byref(instance)) != 0:
            return "vulkan_instance_unavailable"
        try:
            count = ctypes.c_uint32()
            if loader.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None) != 0 or not count.value:
                return "vulkan_no_physical_devices"
        finally:
            loader.vkDestroyInstance(instance, None)
    except (OSError, AttributeError):
        return "vulkan_driver_unavailable"
    return "ok"


def gpu_initialized(lines):
    """The upstream server can silently select CPU despite use_gpu=true."""
    return (any(re.search(r"whisper_backend_init_gpu: using Vulkan\d* backend", line, re.I) for line in lines)
            and not any("failed to initialize" in line.lower() for line in lines))


def wav_bytes(signal):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()


def multipart(signal):
    boundary = uuid4().hex
    parts = []
    for key, value in {"response_format": "verbose_json", "language": "auto",
                       "token_timestamps": "true"}.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="window.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n'.encode())
    parts.extend((wav_bytes(signal), f"\r\n--{boundary}--\r\n".encode()))
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


class WhisperCppWorker:
    """One private, loopback-only server for the lifetime of an audio job."""
    def __init__(self, model, device, threads, *, beam_size=5, stopped=lambda: False,
                 startup_timeout=120, inference_timeout=300):
        self.device = device
        self.stopped = stopped
        self.inference_timeout = inference_timeout
        self.process = None
        self.lines = deque(maxlen=512)
        self.gpu_log = Event()
        self.log_thread = None
        executable = server_path()
        if not executable.is_file():
            raise WorkerError("whisper.cpp runtime missing")
        if device == "vulkan" and (reason := probe_vulkan()) != "ok":
            raise WorkerError(reason)
        # A random route prevents unrelated local web origins from invoking this worker.
        self.route = "/" + uuid4().hex
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        command = [str(executable), "--model", str(Path(model).resolve(strict=True)),
                   "--host", "127.0.0.1", "--port", str(self.port), "--request-path", self.route,
                   "--public", str(executable.parent / ("no-public-" + uuid4().hex)),
                   "--threads", str(threads), "--beam-size", str(beam_size), "--language", "auto"]
        if device == "cpu":
            command.append("--no-gpu")
        system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        environment = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE",
                                                            "LOCALAPPDATA", "APPDATA", "GGML_VK_VISIBLE_DEVICES")
                       if name in os.environ}
        environment["PATH"] = os.pathsep.join(map(str, (executable.parent, paths.ROOT, system / "System32", system)))
        try:
            self.process = subprocess.Popen(command, cwd=executable.parent, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding="utf-8", errors="replace",
                                            env=environment,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.log_thread = Thread(target=self.drain, daemon=True)
            self.log_thread.start()
            deadline = monotonic() + startup_timeout
            while monotonic() < deadline:
                self.check_running()
                try:
                    if self.request("GET", "/health", timeout=1).get("status") == "ok":
                        if device == "vulkan":
                            self.gpu_log.wait(timeout=.5)
                            if not gpu_initialized(tuple(self.lines)):
                                raise WorkerError("whisper.cpp did not initialize a Vulkan GPU")
                        return
                except (OSError, http.client.HTTPException):
                    pass
                sleep(.15)
            raise WorkerError("whisper.cpp startup timed out")
        except BaseException:
            self.close()
            raise

    def drain(self):
        # Worker output may contain speech. Retain only initialization diagnostics.
        for line in self.process.stdout:
            if "whisper_backend_init_gpu:" in line:
                self.lines.append(line.strip())
                if "using Vulkan" in line or "no GPU found" in line:
                    self.gpu_log.set()

    def check_running(self):
        if self.stopped():
            raise SpeechStopped()
        if self.process is None or self.process.poll() is not None:
            raise WorkerError("whisper.cpp worker exited")

    def request(self, method, suffix, body=None, headers=None, timeout=5):
        # http.client connects directly to the literal loopback address, never a proxy.
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, self.route + suffix, body=body, headers=headers or {})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise OSError(f"whisper.cpp HTTP {response.status}")
                return json.loads(response.read())
        finally:
            connection.close()

    def transcribe(self, signal):
        self.check_running()
        body, headers = multipart(signal)
        result = Queue(maxsize=1)

        def infer():
            try:
                result.put(self.request("POST", "/inference", body, headers, self.inference_timeout))
            except Exception as error:
                result.put(error)

        thread = Thread(target=infer, daemon=True)
        thread.start()
        deadline = monotonic() + self.inference_timeout
        while monotonic() < deadline:
            self.check_running()
            try:
                payload = result.get(timeout=.15)
            except Empty:
                continue
            if isinstance(payload, Exception):
                raise WorkerError("whisper.cpp inference request failed") from payload
            return payload
        raise WorkerError("whisper.cpp inference timed out")

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.log_thread:
            self.log_thread.join(timeout=2)
        self.process.stdout.close()
        self.process = None


def normalized_segments(payload, duration):
    """Convert seconds in the submitted PCM to bounded, monotonic token/word times."""
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise WorkerError("Invalid whisper.cpp transcription response")

    def time_value(value, low, high):
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            return None
        return min(high, max(low, float(value)))

    def probability(value):
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 else None

    cursor = 0.0
    segments = []
    for segment in payload["segments"]:
        if not isinstance(segment, dict):
            raise WorkerError("Invalid whisper.cpp segment")
        left = time_value(segment.get("start"), cursor, duration)
        right = time_value(segment.get("end"), left or cursor, duration)
        text = segment.get("text", "")
        if left is None or right is None or right <= left or not isinstance(text, str) or not text.strip():
            continue
        words = []
        word_cursor = left
        for token in segment.get("words") or []:
            if not isinstance(token, dict):
                raise WorkerError("Invalid whisper.cpp word")
            raw = token.get("word", "")
            if not isinstance(raw, str) or not raw.strip():
                continue
            a = time_value(token.get("start"), word_cursor, right)
            b = time_value(token.get("end"), a or word_cursor, right)
            if a is None or b is None or b <= a:
                continue
            p = probability(token.get("probability"))
            # Whisper.cpp's verbose words are token pieces. Join continuations
            # while keeping timing bounds and the minimum known confidence.
            if words and not raw[0].isspace():
                prior = words[-1]
                prior.word += raw
                prior.end = b
                prior.probability = min(prior.probability, p) if prior.probability is not None and p is not None else None
            else:
                words.append(SimpleNamespace(start=a, end=b, word=raw, probability=p))
            word_cursor = b
        segments.append(SimpleNamespace(start=left, end=right, text=text, words=words,
                                        no_speech_prob=probability(segment.get("no_speech_prob"))))
        cursor = right
    language = payload.get("language")
    return segments, SimpleNamespace(language=language if isinstance(language, str) else None,
                                     language_probability=probability(payload.get("language_probability")))
