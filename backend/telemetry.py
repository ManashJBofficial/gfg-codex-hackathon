"""Per-request timings and opt-in, local-only diagnostic packet capture."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO
import json
import os
from time import perf_counter

from PIL import Image

from .config import DATA_ROOT, DEEPSEEK_MODEL


def answer_execution(settings, cloud_requested, mode, calls, failures, *, store=None):
    """Describe the executed answer path using provider-reported usage only."""
    hybrid = settings.cloud and mode == settings.provider
    reported_models = sorted({call["reported_model"] for call in calls if isinstance(call.get("reported_model"), str)})
    details = {
        "mode": "hybrid" if hybrid else "local",
        "requested_mode": "hybrid" if cloud_requested else "local",
        "provider": settings.provider if hybrid or cloud_requested else None,
        "requested_model": settings.reasoner_model if hybrid or cloud_requested else None,
        "reported_models": reported_models,
        "fallback": ([failure["reason"] for failure in failures] or ["no_supported_cloud_answer"])
        if cloud_requested and not hybrid else [],
    }
    measured = []
    for call in calls:
        usage = call.get("usage")
        if not isinstance(usage, dict):
            continue
        counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if all(type(value) is int and value >= 0 for value in counts):
            cache = usage.get("prompt_tokens_details")
            cached = usage.get("prompt_cache_hit_tokens", cache.get("cached_tokens") if isinstance(cache, dict) else 0)
            measured.append((*counts, max(0, cached) if type(cached) is int else 0))
    if measured:
        totals = dict(zip(("reported_input_tokens", "reported_output_tokens", "reported_cached_input_tokens"),
                          map(sum, zip(*measured))))
        details["usage"] = totals | {"measured_calls": len(measured)}
        if len(measured) == len(calls) and not failures:
            if settings.provider == "deepseek" and settings.reasoner_model == DEEPSEEK_MODEL:
                from .provider_usage import flash_cost

                details["estimated_usd"] = flash_cost(totals)["reported_usage_estimate_usd"]
            elif settings.provider == "openai-compatible" and store is not None:
                from .provider_usage import priced_cost
                from .setup_profile import profile_for_store, profile_prices

                profile = profile_for_store(store, settings)
                estimate = priced_cost(totals, profile_prices(profile),
                                       model=settings.reasoner_model, provider=settings.provider)
                if estimate:
                    details["estimated_usd"] = estimate["reported_usage_estimate_usd"]
    return details

_ACTIVE = ContextVar("video_profile", default=None)
_PROGRESS = ContextVar("chat_progress", default=None)


@contextmanager
def observe_progress(callback):
    token = _PROGRESS.set(callback)
    try:
        yield
    finally:
        _PROGRESS.reset(token)


def progress(phase):
    callback = _PROGRESS.get()
    if callback:
        callback(phase)


class Profile:
    def __init__(self, directory=None):
        if directory is not None:
            directory = directory.resolve()
            if not directory.is_relative_to(DATA_ROOT):
                raise ValueError("Private diagnostics must be saved under runtime/.")
            directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.stages = defaultdict(float)
        self.calls = []
        self.original_frames = defaultdict(int)
        self.original_frame_decoder = {}

    @contextmanager
    def use(self):
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def metrics(self):
        return {
            "stages_ms": {name: round(ms, 3) for name, ms in self.stages.items()},
            "model_calls": self.calls,
            **({"original_frames": dict(self.original_frames)} if self.original_frames else {}),
            **({"original_frame_decoder": {
                name: {"count": row["count"], "milliseconds": round(row["seconds"]*1000, 3)}
                for name, row in self.original_frame_decoder.items()
            }} if self.original_frame_decoder else {}),
        }

    def record(self, request, packet, response, elapsed, kind, *, provider=None, endpoint=None):
        timings = response.get("timings") or {}
        for field, stage in (("prompt_ms", "model_prefill"), ("predicted_ms", "model_generation")):
            if field in timings:
                self.stages[stage] += timings[field]
        choice = (response.get("choices") or [{}])[0]
        self.calls.append({
            "kind": kind, "frames": len(packet), "wall_ms": round(elapsed, 3),
            "usage": response.get("usage"), "timings": timings, "finish": choice.get("finish_reason"),
            "provider": provider, "endpoint": endpoint, "requested_model": request.get("model"),
            "reported_model": response.get("model"),
            "reported_system_fingerprint": response.get("system_fingerprint"),
            "thinking": request.get("thinking", {}).get("type"),
        })
        if packet and os.getenv("VIDEO_ACCEPTANCE_EVIDENCE_IDS") == "1":
            self.calls[-1]["frame_references"] = [
                {"alias": alias, "id": frame.id, "time": frame.at,
                 "pts": frame.pts, "time_base": frame.time_base}
                for alias, frame, _ in packet
            ]
        if self.directory is None:
            return
        target = self.directory / f"call-{len(self.calls):02d}"
        target.mkdir()
        images = []
        for alias, frame, jpeg in packet:
            filename = f"{alias}.jpg"
            (target / filename).write_bytes(jpeg)
            with Image.open(BytesIO(jpeg)) as image:
                dimensions = image.size
            images.append(dict(alias=alias, file=filename, dimensions=dimensions, pts=frame.pts,
                               time_base=frame.time_base, source_us=frame.at, frame_id=frame.id,
                               jpeg_sha256=sha256(jpeg).hexdigest()))
        messages = [
            dict(role=message["role"], content=[
                part if part["type"] != "image_url" else {"type": "image_ref", "file": images[image_index]["file"]}
                for image_index, part in indexed_parts(message["content"])
            ] if isinstance(message["content"], list) else message["content"])
            for message in request["messages"]
        ]
        payload = dict(request=request | {"messages": messages}, images=images, result=response,
                       wall_ms=round(elapsed, 3), kind=kind)
        (target / "packet.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def indexed_parts(parts):
    image_index = 0
    for part in parts:
        yield image_index, part
        image_index += part["type"] == "image_url"


def active():
    return _ACTIVE.get()


@contextmanager
def stage(name):
    state = active()
    start = perf_counter()
    try:
        yield
    finally:
        if state:
            state.stages[name] += (perf_counter() - start) * 1000
