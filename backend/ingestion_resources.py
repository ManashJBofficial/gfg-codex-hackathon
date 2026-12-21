"""Conservative host policy for concurrent ingestion stages."""
import os
import subprocess
from dataclasses import dataclass, field
from time import perf_counter

from .vulkan_speech import probe_vulkan


NVDEC_MIN_FREE_MIB = 768
WHISPER_MIN_FREE_MIB = 2304
SHARED_MIN_FREE_MIB = 4096
# The first nvidia-smi invocation after idle/driver wake-up can take ~2 seconds.
# One second caused a false nvidia_smi_timeout and permanent CPU fallback.
NVIDIA_SMI_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class GPUProbe:
    device: str
    free_mib: int | None
    total_mib: int | None
    status: str
    elapsed_ms: int
    name: str | None = None


def probe_gpu():
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    device = visible.split(",")[0].strip() if visible else "0"
    started = perf_counter()
    if visible is not None and visible.strip() in ("", "-1"):
        return GPUProbe(device, None, None, "cuda_disabled", 0)
    free = total = name = None
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--id=" + device, "--query-gpu=name,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        values = [value.strip() for value in probe.stdout.strip().split(",")]
        if len(values) == 2:
            free, total = (int(value) for value in values)
        elif len(values) == 3:
            name = values[0] or None
            free, total = (int(value) for value in values[1:])
        else:
            raise ValueError("Unexpected nvidia-smi output")
        status = "ok"
    except FileNotFoundError:
        status = "nvidia_smi_not_found"
    except subprocess.TimeoutExpired:
        status = "nvidia_smi_timeout"
    except subprocess.CalledProcessError:
        status = "nvidia_smi_failed"
    except ValueError:
        status = "nvidia_smi_invalid_output"
    except OSError:
        status = "nvidia_smi_unavailable"
    return GPUProbe(device, free, total, status, round((perf_counter() - started) * 1000), name)


def gpu_memory():
    """Return free and total MiB for callers that only need a memory sample."""
    probe = probe_gpu()
    return probe.free_mib or 0, probe.total_mib or 0


@dataclass(frozen=True)
class IngestionResources:
    local_workers: int
    cloud_workers: int
    clip_device: str
    clip_batch: int
    audio_device: str
    decode_backend: str
    gpu_schedule: str = "concurrent"
    gpu_probe: GPUProbe | None = None
    admission: dict = field(default_factory=dict)

    @classmethod
    def choose(cls, settings, memory=None):
        probe = probe_gpu() if memory is None else GPUProbe("fixture", *memory, "ok", 0)
        free, total = probe.free_mib or 0, probe.total_mib or 0
        local_model = settings.ingest_reasoning and not settings.cloud
        vulkan_requested = (settings.audio_device == "vulkan" or
                            settings.audio_device == "auto" and settings.speech_backend == "whisper_cpp")
        clip_gpu = (settings.clip_device == "auto" and not local_model and not vulkan_requested
                    and total > 4096 and free >= 4096)
        audio_gpu = (not vulkan_requested and settings.audio_device in {"auto", "cuda"}
                     and not local_model and not clip_gpu and free >= WHISPER_MIN_FREE_MIB)
        vulkan_status = probe_vulkan() if vulkan_requested and not local_model else None
        audio_selected = ("vulkan" if vulkan_status == "ok" else
                          settings.audio_device if audio_gpu else "cpu")
        # Memory limits here are admission estimates. Codec compatibility and
        # FFmpeg/NVIDIA runtime errors are handled by the auto decoder's CPU fallback.
        requested_decoder = settings.decode_backend
        # A forced hardware attempt still falls back inside durable ingestion.
        decoder = "auto" if requested_decoder == "nvdec" else requested_decoder
        if requested_decoder == "auto" and (free < NVDEC_MIN_FREE_MIB or local_model):
            decoder = "cpu"
        if requested_decoder == "cpu":
            decode_reason = "explicit_cpu"
        elif requested_decoder == "nvdec":
            decode_reason = "explicit_nvdec_attempt_with_fallback"
        elif local_model:
            decode_reason = "gpu_reserved_for_local_reasoner"
        elif probe.status != "ok":
            decode_reason = probe.status
        elif decoder == "cpu":
            decode_reason = "insufficient_free_vram"
        else:
            decode_reason = "nvdec_attempt_admitted"
        if settings.audio_device == "cpu":
            audio_reason = "explicit_cpu"
        elif local_model:
            audio_reason = "gpu_reserved_for_local_reasoner"
        elif vulkan_requested:
            audio_reason = "vulkan_attempt_admitted" if vulkan_status == "ok" else vulkan_status
        elif clip_gpu:
            audio_reason = "gpu_reserved_for_clip"
        elif probe.status != "ok":
            audio_reason = probe.status
        elif not audio_gpu:
            audio_reason = "insufficient_free_vram"
        else:
            audio_reason = "cuda_attempt_admitted"
        schedule = settings.gpu_schedule
        if schedule == "auto":
            shared = decoder != "cpu" and (audio_gpu or audio_selected == "vulkan")
            schedule = "sequential" if shared and (vulkan_requested or total <= 4096 or free < SHARED_MIN_FREE_MIB) else "concurrent"
        admission = {
            "decode": dict(requested=requested_decoder, selected=decoder, reason=decode_reason,
                           minimum_free_mib=NVDEC_MIN_FREE_MIB),
            "speech": dict(requested=settings.audio_device, selected=audio_selected, reason=audio_reason,
                           **({"vulkan_probe": vulkan_status} if vulkan_requested else
                              {"minimum_free_mib": WHISPER_MIN_FREE_MIB})),
            "clip": dict(requested=settings.clip_device, selected="auto" if clip_gpu else "cpu"),
            "schedule": dict(requested=settings.gpu_schedule, selected=schedule),
        }
        return cls(2 if (os.cpu_count() or 2) >= 4 else 1, min(2, settings.context_workers),
                   "auto" if clip_gpu else "cpu",
                   min(settings.clip_batch, 8 if clip_gpu else 4),
                   audio_selected, decoder, schedule, probe, admission)
