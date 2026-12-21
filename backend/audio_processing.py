"""Audio-only preparation and local speech recognition on the source clock."""
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from .config import US
from .vulkan_speech import WhisperCppWorker, WorkerError, normalized_segments, VERSION as CPP_VERSION

RATE = 16_000


def cpu_threads():
    logical = (getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 1)
    default = max(1, min(8, logical // 2))
    try:
        threads = int(os.getenv("VIDEO_SPEECH_CPU_THREADS", str(default)))
    except ValueError:
        raise ValueError("VIDEO_SPEECH_CPU_THREADS must be a positive integer.") from None
    if not 1 <= threads <= logical:
        raise ValueError(f"VIDEO_SPEECH_CPU_THREADS must be between 1 and {logical}.")
    return threads


def cpu_beam_size():
    try:
        beam = int(os.getenv("VIDEO_SPEECH_CPU_BEAM_SIZE", "5"))
    except ValueError:
        raise ValueError("VIDEO_SPEECH_CPU_BEAM_SIZE must be an integer from 1 through 5.") from None
    if not 1 <= beam <= 5:
        raise ValueError("VIDEO_SPEECH_CPU_BEAM_SIZE must be an integer from 1 through 5.")
    return beam


def window_signals(signals, offset, duration):
    first = round(offset * RATE / US)
    last = first + round(duration * RATE / US)
    return {track: (pcm[first:last], mask[first:last]) for track, (pcm, mask) in signals.items()}


def activity(signal, mask):
    """Analyze every window, including quiet tracks, using local packaged Silero."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if not mask.any() or not signal.any():
        return []
    return get_speech_timestamps(signal, VadOptions(
        threshold=0.38, min_speech_duration_ms=0,
        min_silence_duration_ms=650, speech_pad_ms=400,
    ))


def track_candidates(signals, order, *, deduplicate):
    """Only skip exact aligned PCM. Correlation is advisory and cannot drop speech."""
    hashes = {}
    previous = {}
    for track in order:
        signal, mask = signals[track]
        started = perf_counter()
        digest = sha256(signal.tobytes())
        digest.update(mask.tobytes())
        cached = hashes.get(digest.digest())
        spans = activity(signal, mask) if cached is None else cached[1]
        hashes.setdefault(digest.digest(), (track, spans))
        duplicate = cached[0] if deduplicate and cached and spans else None
        overlaps = []
        if spans and cached is None:
            for other, (prior_signal, prior_spans) in previous.items():
                if likely_overlap(signal, spans, prior_signal, prior_spans):
                    overlaps.append(other)
        if spans and cached is None:
            previous[track] = (signal, spans)
        yield track, spans, duplicate, overlaps, perf_counter() - started


def likely_overlap(left, left_spans, right, right_spans):
    for a in left_spans:
        for b in right_spans:
            start, end = max(a["start"], b["start"]), min(a["end"], b["end"])
            if end - start < RATE // 2:
                continue
            x, y = left[start:end:8], right[start:end:8]
            x, y = x - x.mean(), y - y.mean()
            norm = float(np.linalg.norm(x) * np.linalg.norm(y))
            if norm and float(np.dot(x, y)) >= .9 * norm:
                return True
    return False


def batch_capacity(device):
    if device != "cuda":
        return 2
    # Recognizer uses CUDA device 0. With remapped devices use the conservative cap.
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    device_id = visible.split(",")[0].strip() if visible else "0"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=" + device_id, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        free_mib = int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 2
    return 8 if free_mib >= 8192 else 4 if free_mib >= 4096 else 2 if free_mib >= 2048 else 1


def source_rows(asset, track, start, end, segments, info, device):
    from src.store import record

    for segment in segments:
        text = segment.text.strip()
        left = max(start, start + round(segment.start * US))
        right = min(end, start + round(segment.end * US))
        if not text or left >= right:
            continue
        words = []
        for word in segment.words or ():
            a = max(left, start + round(word.start * US))
            b = min(right, start + round(word.end * US))
            if a < b:
                words.append(dict(start=a, end=b, text=word.word, probability=word.probability))
        yield record(asset, "speech", track, left, right, text, dict(
            words=words, language=info.language, language_probability=info.language_probability,
            no_speech_probability=segment.no_speech_prob, source="automatic_transcript", device=device,
        ))


class SpeechProcessor:
    def __init__(self, model_path, *, batch=False, device="auto", model_name=None,
                 fallback_model=None, fallback_reason=None, stopped=lambda: False):
        self.model_path = model_path
        self.batch = batch
        self.preferred_device = device
        self.active_model = model_name
        self.fallback_model = fallback_model
        self.initialization_fallback = fallback_reason
        self.stopped = stopped
        self.backend = "whisper_cpp" if Path(model_path).suffix == ".bin" else "faster_whisper"
        self.faster_whisper_version = version("faster-whisper")
        self.threads = cpu_threads()
        self.cpu_beam = cpu_beam_size()
        self.recognizer = None
        self.capacity = 1

    def load(self, device):
        from src.speech import Recognizer

        started = perf_counter()
        if self.backend == "whisper_cpp":
            selected = "cpu" if device == "cpu" else "vulkan"
            try:
                self.recognizer = WhisperCppWorker(self.model_path, selected, self.threads,
                                                   beam_size=self.cpu_beam if selected == "cpu" else 5,
                                                   stopped=self.stopped)
            except (WorkerError, OSError, ValueError) as error:
                self.initialization_fallback = str(error)
                if selected == "vulkan":
                    self.load("cpu")
                elif self.fallback_model:
                    self.use_faster_whisper_fallback()
                    self.load("cpu")
                else:
                    raise
            return perf_counter() - started
        if device == "vulkan":
            device = "cpu"
            self.initialization_fallback = self.initialization_fallback or "Faster Whisper model selected; using CPU"
        self.recognizer = Recognizer(self.model_path, device, 2, cpu_threads=self.threads)
        self.capacity = batch_capacity(self.recognizer.device) if self.batch else 1
        return perf_counter() - started

    def use_faster_whisper_fallback(self):
        self.backend = "faster_whisper"
        self.model_path = self.fallback_model["path"]
        self.active_model = self.fallback_model["name"]

    def close(self):
        if self.backend == "whisper_cpp" and self.recognizer is not None:
            self.recognizer.close()
        self.recognizer = None

    def recognize(self, asset, track, signal, spans, start, end):
        model_time = 0
        initialization_fallback = None
        if self.recognizer is None:
            model_time = self.load(self.preferred_device)
            if self.preferred_device in {"auto", "cuda"} and self.recognizer.device == "cpu":
                initialization_fallback = next(
                    (attempt.get("error") for attempt in getattr(self.recognizer, "attempts", [])
                     if attempt["device"] == "cuda" and not attempt["ok"]), None)
        started = perf_counter()
        fallback_load = 0
        submitted = sum(clip["end"] - clip["start"] for clip in spans)
        try:
            rows, mode = self.infer(asset, track, signal, spans, start, end)
            fallback = None
        except (ImportError, TypeError, ValueError, RuntimeError, OSError) as error:
            if self.backend == "whisper_cpp":
                fallback = str(error) if isinstance(error, WorkerError) else type(error).__name__
                previous = self.recognizer.device
                self.close()
                if previous == "cpu":
                    if not self.fallback_model:
                        raise
                    self.use_faster_whisper_fallback()
                self.initialization_fallback = fallback
                fallback_load = self.load("cpu")
                submitted += sum(clip["end"] - clip["start"] for clip in spans)
                rows, mode = self.infer(asset, track, signal, spans, start, end)
            else:
                # Retry the established path once. CUDA execution/OOM errors release
                # the GPU model before trying the same bounded window on CPU.
                fallback = type(error).__name__
                if self.recognizer.device == "cuda" and isinstance(error, (RuntimeError, OSError)):
                    self.recognizer = None
                mode = "legacy_fallback"
        if mode == "legacy_fallback":
            if self.recognizer is None:
                fallback_load = self.load("cpu")
            submitted += sum(clip["end"] - clip["start"] for clip in spans)
            rows = []
            for clip in spans:
                left = start + round(clip["start"] * US / RATE)
                right = min(end, start + round(clip["end"] * US / RATE))
                rows.extend(self.recognizer.rows(asset, track, signal[clip["start"]:clip["end"]], left, right,
                                                None, vad_filter=False,
                                                beam_size=self.cpu_beam if self.recognizer.device == "cpu" else 5))
        return rows, dict(device=self.recognizer.device, mode=mode, batch_size=self.capacity if mode == "batch" else 1,
                          submitted_seconds=submitted / RATE, fallback=fallback,
                          cuda_initialization_fallback=initialization_fallback,
                          speech_initialization_fallback=self.initialization_fallback,
                          speech_backend=self.backend, speech_model=self.active_model,
                          speech_engine_version=CPP_VERSION if self.backend == "whisper_cpp" else self.faster_whisper_version,
                          cpu_threads=self.threads if self.recognizer.device == "cpu" else None,
                          beam_size=self.cpu_beam if self.recognizer.device == "cpu" else 5,
                          model_seconds=model_time + fallback_load,
                          inference_seconds=perf_counter() - started - fallback_load)

    def infer(self, asset, track, signal, spans, start, end):
        device = self.recognizer.device
        if self.backend == "whisper_cpp":
            from faster_whisper.transcribe import restore_speech_timestamps

            speech = np.concatenate([signal[span["start"]:span["end"]] for span in spans])
            segments, info = normalized_segments(self.recognizer.transcribe(speech), len(speech) / RATE)
            restored = restore_speech_timestamps(segments, spans, RATE)
            return list(source_rows(asset, track, start, end, restored, info, device)), "whisper_cpp"
        model = self.recognizer.model
        options = dict(language=None, task="transcribe", beam_size=5, word_timestamps=True,
                       condition_on_previous_text=False, vad_filter=False)
        if device == "cpu":
            options["beam_size"] = self.cpu_beam
        if self.capacity > 1 and len(spans) > 1:
            from faster_whisper import BatchedInferencePipeline

            # The installed batch API takes seconds and applies clip offsets
            # to segments AND words. Use the next representable float so its
            # conversion with int(seconds * RATE) recovers the original sample.
            clips = [{key: float(np.nextafter(sample / RATE, np.inf))
                      for key, sample in span.items()} for span in spans]
            segments, info = BatchedInferencePipeline(model).transcribe(
                signal, clip_timestamps=clips, batch_size=min(len(clips), self.capacity),
                without_timestamps=False, **options,
            )
            # Match the legacy no-speech rule for batched output.
            segments = (s for s in segments if not (s.no_speech_prob > .6 and s.avg_logprob < -1))
            return list(source_rows(asset, track, start, end, segments, info, device)), "batch"
        from faster_whisper.transcribe import restore_speech_timestamps

        speech = np.concatenate([signal[span["start"]:span["end"]] for span in spans])
        segments, info = model.transcribe(speech, **options)
        restored = restore_speech_timestamps(segments, spans, RATE)
        return list(source_rows(asset, track, start, end, restored, info, device)), "compact"
