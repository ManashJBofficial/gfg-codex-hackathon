from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .paths import (
    CLIP_CACHE, DATA_ROOT, DATABASE, DIST_ROOT, MEDIA_ROOT, MODEL_ROOT,
    RESEARCH_ROOT, ROOT, SEMANTIC_MODEL, US, WHISPER_DIR, clip_cache, speech_settings,
    database_path, frozen,
)

PIPELINE = "visual-pts-v2"
PROMPTS = "grounded-video-v4"
CONTEXT_PROMPTS = "observations-v2"
QWEN_VERSION = "Qwen3VL-2B-Instruct-Q4_K_M+mmproj-Q8_0+llama-b12864"
DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_VERSION = "deepseek-flash-json-object-thinking-disabled-v1"


class ConfigurationError(RuntimeError):
    pass


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def key(*parts):
    return sha256(encode(parts).encode("utf-8")).hexdigest()


def load_research():
    """Resolve explicit primitives imports without writing bytecode."""
    import importlib
    import sys

    sys.dont_write_bytecode = True
    configured = None if frozen() else os.getenv("VIDEO_RESEARCH_DIR")
    legacy = None if frozen() else os.getenv("VIDEO_TEST2_DIR")
    research = Path(configured or legacy or str(RESEARCH_ROOT)).expanduser()
    if not research.is_absolute():
        research = ROOT / research
    research = research.resolve()
    if not (research / "src" / "clock_video.py").is_file():
        raise ConfigurationError(
            "Set VIDEO_RESEARCH_DIR to the repository's backend/primitives directory."
        )
    # A user-site or virtualenv package named ``src`` must never satisfy the
    # production primitive imports. Drop any module that still points elsewhere.
    for name in [name for name in sys.modules if name == "src" or name.startswith("src.")]:
        origin = getattr(sys.modules[name], "__file__", None)
        if origin and not Path(origin).resolve().is_relative_to(research):
            del sys.modules[name]
    entry = str(research)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)
    package = importlib.import_module("src")
    origin = Path(package.__file__).resolve()
    if not origin.is_relative_to(research):
        raise ConfigurationError(
            f"The imported src package is not the repository primitive package: {origin}"
        )


@dataclass(frozen=True)
class Settings:
    database: Path = DATABASE
    observation_seconds: int = 30
    chunk_seconds: int = 30
    change_seconds: float = 0.25
    change_threshold: float = 0.16
    clip_cache: Path = CLIP_CACHE
    whisper: Path | None = None
    audio_batch: bool = False
    reasoner_url: str = "http://127.0.0.1:8081/v1"
    reasoner_model: str = "dashboard-qwen"
    reasoner_version: str = QWEN_VERSION
    provider: str = "llama.cpp"
    api_key: str = field(default="", repr=False)
    timeout: int = 180
    packet_strategy: str = "adaptive"
    packet_frames: int = 0
    image_pixels: int = 768
    image_tokens: int = 384
    initial_candidates: int = 2
    max_candidates: int = 6
    baseline_phase_labels: bool = False
    max_context_windows: int = 0
    auto_index: bool = True
    native_ocr: str = "off"
    ingest_reasoning: bool = True
    cloud_enabled: bool = False
    cloud_modalities: tuple[str, ...] = ()
    audio_device: str = "auto"
    speech_backend: str = "auto"
    speech_admission_reason: str | None = None
    decode_backend: str = "auto"
    gpu_schedule: str = "auto"
    clip_batch: int = 16
    clip_device: str = "auto"
    context_frames: int = 7
    context_workers: int = 2
    query_workers: int = 2
    query_seconds: int = 32
    conversation_context_bytes: int = 135_000
    query_thinking: bool = False
    provider_daily_requests: int = 1200
    provider_daily_tokens: int = 12_000_000
    speech_preferences: Path | None = None

    def __post_init__(self):
        if self.native_ocr not in {"off","stream","adaptive"}:
            raise ConfigurationError("Set VIDEO_NATIVE_OCR to off, stream or adaptive.")
        if self.cloud_enabled and not self.cloud:
            raise ConfigurationError("Cloud mode requires an external provider.")
        if self.cloud_modalities and (not self.cloud_enabled or "context" not in self.cloud_modalities
                                     or set(self.cloud_modalities) - {"context", "frames", "transcripts"}):
            raise ConfigurationError("Workspace consent requires cloud mode and permits only context, frames, and transcripts.")
        if not 4_096 <= self.conversation_context_bytes <= 500_000:
            raise ConfigurationError("Set VIDEO_CONVERSATION_CONTEXT_BYTES to 4096 through 500000.")
        if not 1 <= self.provider_daily_requests <= 100_000 or not 1 <= self.provider_daily_tokens <= 1_000_000_000:
            raise ConfigurationError("Configure positive daily provider request and token budgets.")
        if self.audio_device not in {"auto", "cpu", "cuda", "vulkan"}:
            raise ConfigurationError("Choose auto, cpu, cuda or vulkan for audio inference.")
        if self.speech_backend not in {"auto", "faster_whisper", "whisper_cpp"}:
            raise ConfigurationError("Choose auto, faster_whisper or whisper_cpp for VIDEO_SPEECH_BACKEND.")
        if (self.audio_device == "vulkan" and self.speech_backend == "faster_whisper" or
                self.audio_device == "cuda" and self.speech_backend == "whisper_cpp"):
            raise ConfigurationError("The speech backend and device are incompatible.")
        if self.decode_backend not in {"auto", "cpu", "nvdec"} or self.clip_device not in {"auto", "cpu"}:
            raise ConfigurationError("Choose auto, cpu or nvdec for decoding and auto or cpu for CLIP.")
        if self.gpu_schedule not in {"auto", "concurrent", "sequential"}:
            raise ConfigurationError("Choose auto, concurrent, or sequential as VIDEO_GPU_SCHEDULE.")
        if not (1 <= self.clip_batch <= 64 and 3 <= self.context_frames <= 12
                and 1 <= self.context_workers <= 4 and 1 <= self.query_workers <= 4
                and 3 <= self.query_seconds <= 60):
            raise ConfigurationError("Check CLIP batching, context packets, concurrency and query deadline.")
        if not (1 <= self.observation_seconds <= 600 and 1 <= self.chunk_seconds <= 600):
            raise ConfigurationError("Observation and chunk durations must be between 1 and 600 seconds.")
        if not (0.04 <= self.change_seconds <= 1 and 0 < self.change_threshold <= 1):
            raise ConfigurationError("Check the change detection interval and threshold.")
        if not 0 <= self.max_context_windows <= 10000:
            raise ConfigurationError("Set VIDEO_MAX_CONTEXT_WINDOWS to zero (unlimited) or a positive count.")
        if self.packet_strategy not in {"baseline", "phased", "adaptive"}:
            raise ConfigurationError("Choose baseline, phased or adaptive as VIDEO_PACKET_STRATEGY.")
        if self.packet_frames and not 5 <= self.packet_frames <= 12:
            raise ConfigurationError("Use five to twelve frames per verification packet.")
        if not (224 <= self.image_pixels <= 960 and 32 <= self.image_tokens <= 1024):
            raise ConfigurationError("Check the verification image size and token budget.")
        if not 1 <= self.initial_candidates <= self.max_candidates <= 12:
            raise ConfigurationError("Set initial/max candidate budgets between one and twelve.")
        url = urlsplit(self.reasoner_url)
        if not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ConfigurationError("Use a model base URL without embedded credentials, query or fragment.")
        if self.provider == "llama.cpp":
            if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}:
                raise ConfigurationError("Use a literal loopback HTTP address for the llama.cpp adapter.")
        elif self.provider == "deepseek":
            if (self.reasoner_url, self.reasoner_model) != (DEEPSEEK_URL, DEEPSEEK_MODEL):
                raise ConfigurationError("DeepSeek requires its official endpoint and deepseek-flash.")
            if self.cloud_enabled and not self.api_key:
                raise ConfigurationError("Set DEEPSEEK_API_KEY in the backend process environment.")
            if not 1 <= self.timeout <= 90:
                raise ConfigurationError("Set VIDEO_MODEL_TIMEOUT to 1 through 90 seconds for DeepSeek.")
        elif self.provider == "openai-compatible":
            if url.scheme != "https" or (self.cloud_enabled and not self.api_key) or self.reasoner_version == QWEN_VERSION:
                raise ConfigurationError("Cloud inference requires HTTPS, a provider API key and a model version.")
        else:
            raise ConfigurationError("Choose llama.cpp, deepseek or openai-compatible as VIDEO_MODEL_PROVIDER.")
        if not self.reasoner_model.strip() or not self.reasoner_version.strip() or self.timeout < 1:
            raise ConfigurationError("Configure the reasoner model, version and a positive timeout.")

    @property
    def cloud(self):
        return self.provider in {"openai-compatible", "deepseek"}

    @property
    def model_scope(self):
        return key(self.provider, self.reasoner_url.rstrip("/"), self.reasoner_model, self.reasoner_version)

    @property
    def verification_config(self):
        return dict(strategy=self.packet_strategy,
                    frames=self.packet_frames or (10 if self.packet_strategy == "baseline" else 7),
                    pixels=self.image_pixels, image_tokens=self.image_tokens,
                    initial_candidates=self.initial_candidates, max_candidates=self.max_candidates,
                    baseline_phase_labels=self.baseline_phase_labels,
                    provider=self.provider, model=self.reasoner_model, version=self.reasoner_version,
                    protocol="ordered-change-v2")

    @property
    def context_version(self):
        return key(CONTEXT_PROMPTS, self.model_scope, self.observation_seconds, self.context_frames, self.audio_version)

    @property
    def visual_context_version(self):
        return key(CONTEXT_PROMPTS, self.model_scope, self.observation_seconds, self.context_frames)

    @property
    def audio_version(self):
        if self.whisper is None:
            return "disabled"
        files = []
        for name in ("config.json", "model.bin", "tokenizer.json"):
            path = self.whisper / name
            stat = path.stat() if path.is_file() else None
            files.append((name, stat.st_size, stat.st_mtime_ns) if stat else (name, None, None))
        return key("whisper-test2-v1", str(self.whisper.resolve()), files)

    def visual_version(self, model):
        return key(PIPELINE, model, self.chunk_seconds, self.change_seconds, self.change_threshold)

    @classmethod
    def environment(cls):
        whisper = os.getenv("VIDEO_WHISPER_DIR")
        provider = os.getenv("VIDEO_MODEL_PROVIDER", "llama.cpp")
        deepseek = provider == "deepseek"
        cloud_enabled = os.getenv("VIDEO_CLOUD_ENABLED", "0") == "1"
        return cls(
            database=database_path() if frozen() else Path(os.getenv("VIDEO_DB", str(DATABASE))).resolve(),
            observation_seconds=int(os.getenv("VIDEO_OBSERVATION_SECONDS", "30")),
            chunk_seconds=int(os.getenv("VIDEO_CHUNK_SECONDS", "30")),
            change_seconds=float(os.getenv("VIDEO_CHANGE_SECONDS", "0.25")),
            change_threshold=float(os.getenv("VIDEO_CHANGE_THRESHOLD", "0.16")),
            clip_cache=clip_cache(),
            whisper=Path(whisper).resolve() if whisper else None,
            audio_batch=os.getenv("VIDEO_AUDIO_BATCH", "0") == "1",
            reasoner_url=DEEPSEEK_URL if deepseek else os.getenv("VIDEO_MODEL_URL", "http://127.0.0.1:8081/v1"),
            reasoner_model=DEEPSEEK_MODEL if deepseek else os.getenv("VIDEO_MODEL_NAME", "dashboard-qwen"),
            reasoner_version=os.getenv("VIDEO_MODEL_VERSION", DEEPSEEK_VERSION if deepseek else QWEN_VERSION),
            provider=provider,
            api_key=os.getenv("DEEPSEEK_API_KEY" if deepseek else "VIDEO_MODEL_API_KEY", "").strip(),
            timeout=int(os.getenv("VIDEO_MODEL_TIMEOUT", "60" if deepseek else "180")),
            native_ocr=os.getenv("VIDEO_NATIVE_OCR","off"),
            packet_strategy=os.getenv("VIDEO_PACKET_STRATEGY", "adaptive"),
            packet_frames=int(os.getenv("VIDEO_PACKET_FRAMES", "0")),
            image_pixels=int(os.getenv("VIDEO_IMAGE_PIXELS", "768")),
            image_tokens=int(os.getenv("VIDEO_IMAGE_TOKENS", "384")),
            initial_candidates=int(os.getenv("VIDEO_INITIAL_CANDIDATES", "2")),
            max_candidates=int(os.getenv("VIDEO_MAX_CANDIDATES", "6")),
            baseline_phase_labels=os.getenv("VIDEO_BASELINE_PHASE_LABELS", "0") == "1",
            max_context_windows=int(os.getenv("VIDEO_MAX_CONTEXT_WINDOWS", "0")),
            auto_index=os.getenv("VIDEO_AUTO_INDEX", "1") == "1",
            ingest_reasoning=os.getenv("VIDEO_INGEST_REASONING", "1" if cloud_enabled else "0") == "1",
            cloud_enabled=cloud_enabled,
            cloud_modalities=tuple(filter(None, (name.strip() for name in
                                   os.getenv("VIDEO_CLOUD_MODALITIES", "").split(",")))) if cloud_enabled else (),
            audio_device=os.getenv("VIDEO_AUDIO_DEVICE", "auto"),
            speech_backend=os.getenv("VIDEO_SPEECH_BACKEND", "auto"),
            decode_backend=os.getenv("VIDEO_DECODE_BACKEND", "auto"),
            gpu_schedule=os.getenv("VIDEO_GPU_SCHEDULE", "auto"),
            clip_batch=int(os.getenv("VIDEO_CLIP_BATCH", "16")),
            clip_device=os.getenv("VIDEO_CLIP_DEVICE", "auto"),
            context_frames=int(os.getenv("VIDEO_CONTEXT_FRAMES", "7")),
            context_workers=int(os.getenv("VIDEO_CONTEXT_WORKERS", "2")),
            query_workers=int(os.getenv("VIDEO_QUERY_WORKERS", "2")),
            query_seconds=int(os.getenv("VIDEO_QUERY_SECONDS", "32")),
            conversation_context_bytes=int(os.getenv("VIDEO_CONVERSATION_CONTEXT_BYTES", "135000")),
            query_thinking=os.getenv("VIDEO_QUERY_THINKING", "0") == "1",
            provider_daily_requests=int(os.getenv("VIDEO_PROVIDER_DAILY_REQUESTS", "1200")),
            provider_daily_tokens=int(os.getenv("VIDEO_PROVIDER_DAILY_TOKENS", "12000000")),
            speech_preferences=speech_settings(),
        )
