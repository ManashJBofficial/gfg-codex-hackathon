"""Bounded offline indexing and transactional resume."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np

from .clock_audio import audio_windows
from .clock_video import video_windows
from .hardware_video import video_windows as hardware_windows
from .media import RATE, US, audio_window, file_hash, probe, video_samples
from .speech import Recognizer, model_revision
from .store import commit_chunk, connect, job_for, record


def stage_revision():
    directory = Path(__file__).parent
    return {name: file_hash(directory / name) for name in
            ("media.py", "clock_audio.py", "clock_video.py", "pipeline.py", "speech.py", "store.py")}


def acquire(asset, windows, video, tracks, step, backend, decoder_threads):
    stream = None
    if video is not None:
        if backend == "nvdec":
            stream = hardware_windows(asset, windows, video, step)
        elif backend == "clock":
            stream = video_windows(asset, windows, video, step, decoder_threads)
    try:
        for a, b in windows:
            t0 = time.perf_counter()
            if stream is not None:
                _, _, visual = next(stream)
            else:
                visual = list(video_samples(asset, a, b, video, step)) if video is not None else []
            video_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            audio = (audio_windows(asset, a, b, tracks) if backend in ("clock", "nvdec") else
                     {i: audio_window(asset, a, b, i) for i in tracks})
            yield a, b, visual, audio, video_seconds, time.perf_counter() - t0
    finally:
        if stream is not None:
            stream.close()


def prefetched(iterator):
    """Keep at most one extra media window decoded while inference runs."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, iterator, None)
        while (result := pending.result()) is not None:
            pending = worker.submit(next, iterator, None)
            yield result


def index(database, source, *, start=0, end=None, window=30 * US, step=US,
          whisper=None, device="cpu", tracks=None, language=None,
          asset_key=None, cancel=None, threads=2, visual=True, speech_tracks=None,
          backend="reference", decoder_threads=4, prefetch=False):
    begun = time.perf_counter()
    asset = probe(source, asset_key)
    probe_seconds = time.perf_counter() - begun
    source_stat = Path(asset.path).stat()
    audio = [item["index"] for item in asset.streams if item["codec_type"] == "audio"]
    video = next((item["index"] for item in asset.streams if item["codec_type"] == "video"), None)
    video = video if visual else None
    tracks = audio if tracks is None else list(dict.fromkeys(tracks))
    if any(track not in audio for track in tracks):
        raise ValueError(f"Audio stream indices must be drawn from {audio}")
    speech_tracks = tracks if speech_tracks is None else list(dict.fromkeys(speech_tracks))
    if not set(speech_tracks).issubset(tracks):
        raise ValueError("Speech streams must also be selected audio streams")
    end = asset.duration if end is None else min(end, asset.duration)
    if not 0 <= start < end or not 0 < step or not 0 < window <= 120 * US:
        raise ValueError("Invalid interval or sampling configuration")
    if backend not in ("reference", "clock", "nvdec") or not 1 <= decoder_threads <= 8:
        raise ValueError("Choose reference, clock, or nvdec media and 1 to 8 decoder threads")
    begin_model = time.perf_counter()
    model = Recognizer(whisper, device, threads) if whisper else None
    load_seconds = time.perf_counter() - begin_model
    configuration = dict(window=window, step=step, video=video, tracks=tracks,
                         language=language, start=start, end=end, threads=threads,
                         decoder_threads=decoder_threads if backend in ("clock", "nvdec") else 2,
                         backend=backend, speech_tracks=speech_tracks if whisper else [],
                         code=stage_revision(),
                         runtime={name: version(name) for name in ("av", "numpy")},
                         whisper=None if not model else {
                             "revision": model_revision(whisper), "device": model.device,
                             "runtime": {name: version(name) for name in
                                         ("faster-whisper", "ctranslate2")}})
    if backend == "nvdec":
        configuration["code"]["hardware_video.py"] = file_hash(Path(__file__).with_name("hardware_video.py"))
    metrics = dict(probe_seconds=probe_seconds, model_init_seconds=load_seconds,
                   chunks=0, reused=0, rows=0, video_seconds=0, audio_seconds=0,
                   speech_seconds=0, database_seconds=0, feature_seconds=0, cancelled=False,
                   prefetch=prefetch, backend=backend, runtime_attempts=model.attempts if model else [])
    marker = Path(cancel) if cancel else None
    with connect(database) as con:
        job = job_for(con, asset, configuration)
        con.commit()
        completed = {r[0] for r in con.execute("SELECT start FROM chunks WHERE job=?", (job,))}
        pending = [(a, min(end, a + window)) for a in range(start, end, window) if a not in completed]
        metrics["reused"] = len(completed)
        source = acquire(asset, pending, video, tracks, step, backend, decoder_threads)
        with closing(source):
            reader = prefetched(source) if prefetch else source
            with closing(reader):
                for _ in pending:
                    if marker and marker.exists():
                        metrics["cancelled"] = True
                        break
                    a, b, images, tracks_pcm, video_seconds, audio_seconds = next(reader)
                    if marker and marker.exists():
                        metrics["cancelled"] = True
                        break
                    metrics["video_seconds"] += video_seconds
                    metrics["audio_seconds"] += audio_seconds
                    timer = time.perf_counter()
                    rows = [record(asset, "visual", video, at, min(b, at + 1), details=details)
                            for at, details in images]
                    for track, (signal, valid) in tracks_pcm.items():
                        for offset in range(0, len(signal), RATE):
                            block = signal[offset:offset + RATE]
                            coverage = valid[offset:offset + RATE]
                            at = a + offset * US // RATE
                            rows.append(record(asset, "audio", track, at, min(b, at + US), details={
                                "rms": float(np.sqrt(np.mean(block * block))),
                                "peak": float(np.max(np.abs(block))),
                                "coverage": float(np.mean(coverage))
                            }))
                    metrics["feature_seconds"] += time.perf_counter() - timer
                    if model:
                        timer = time.perf_counter()
                        for track in speech_tracks:
                            rows.extend(model.rows(asset, track, tracks_pcm[track][0], a, b, language))
                        metrics["speech_seconds"] += time.perf_counter() - timer
                    current = Path(asset.path).stat()
                    if (current.st_size, current.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                        raise ValueError("Source changed while indexing")
                    timer = time.perf_counter()
                    commit_chunk(con, job, a, b, rows)
                    metrics["database_seconds"] += time.perf_counter() - timer
                    metrics["chunks"] += 1
                    metrics["rows"] += len(rows)
    return dict(job=job, asset=asset.id, revision=asset.revision, duration=asset.duration,
                total_seconds=time.perf_counter() - begun, **metrics)
