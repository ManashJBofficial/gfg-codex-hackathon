"""Offline Faster Whisper model loading and per-track speech evidence."""
from pathlib import Path

import numpy as np

from .media import RATE, file_hash, micros
from .store import record
from .cuda_runtime import configure_cuda_libraries

def model_revision(path):
    return {name: file_hash(Path(path) / name)
            for name in ("config.json", "model.bin", "tokenizer.json")}

class Recognizer:
    def __init__(self, model_path, preferred, threads, *, cpu_threads=None):
        if preferred in ("auto", "cuda"):
            configure_cuda_libraries()
        from faster_whisper import WhisperModel

        self.attempts = []
        for device in ("cuda", "cpu") if preferred in ("auto", "cuda") else ("cpu",):
            try:
                model = WhisperModel(str(Path(model_path).resolve(strict=True)), device=device,
                                     compute_type="int8_float16" if device == "cuda" else "int8",
                                     cpu_threads=(cpu_threads or threads) if device == "cpu" else threads,
                                     local_files_only=True)
                # No VAD here: silence must reach actual inference to test runtime libraries.
                segments, _ = model.transcribe(np.zeros(RATE, dtype=np.float32),
                                               language="en", beam_size=1)
                list(segments)
                self.model = model
                self.device = device
                self.attempts.append({"device": device, "ok": True})
                break
            except (OSError, RuntimeError, ValueError) as exc:
                self.attempts.append({"device": device, "ok": False, "error": str(exc)})
                if device == "cpu":
                    raise
                # Release a partially initialized CUDA model before allocating CPU storage.
                model = None

    def rows(self, asset, track, signal, start, end, language, *, vad_filter=True, beam_size=5):
        if not np.any(signal):
            return
        segments, info = self.model.transcribe(
            signal, language=language, beam_size=beam_size, vad_filter=vad_filter, word_timestamps=True,
            condition_on_previous_text=False
        )
        for segment in segments:
            text = segment.text.strip()
            a = max(start, start + micros(segment.start))
            b = min(end, start + micros(segment.end))
            if not text or a >= b:
                continue
            words = []
            for word in segment.words or []:
                left = max(a, start + micros(word.start))
                right = min(b, start + micros(word.end))
                if right > left:
                    words.append({"start": left, "end": right, "text": word.word,
                                  "probability": word.probability})
            yield record(asset, "speech", track, a, b, text, {
                "words": words, "language": info.language,
                "language_probability": info.language_probability,
                "no_speech_probability": segment.no_speech_prob,
                "source": "automatic_transcript", "device": self.device
            })
