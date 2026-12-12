"""Run one local GPU scheduling case on a 60–120 second isolated excerpt."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import ctypes
from dataclasses import asdict
from hashlib import sha256
import json
import logging
from pathlib import Path
from tempfile import mkdtemp
from threading import Event, Thread
from time import perf_counter, process_time, time

from backend.config import DATA_ROOT, ROOT, Settings, load_research
from backend.ingestion_resources import gpu_memory


CASES = {
    "A": ("cpu", "auto", "concurrent"),
    "B": ("auto", "cpu", "concurrent"),
    "C": ("auto", "auto", "concurrent"),
    "D": ("auto", "auto", "sequential"),
}


def cpu_ticks():
    if not hasattr(ctypes, "windll"):
        return None
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(tick) for tick in (idle, kernel, user))):
        return None
    return idle.value, kernel.value + user.value


def run(option, excerpt, whisper, decode_asr_only):
    load_research()
    from src.media import probe
    from backend.engine import Engine
    from backend.config import US
    from backend.media import ACCELERATED, ANCHOR, sample_chunks
    from backend.store import db_asset

    asset = probe(excerpt)
    if not 60 <= asset.duration / 1_000_000 <= 120:
        raise ValueError("Use an isolated 60–120 second excerpt.")
    directory = Path(mkdtemp(prefix=f"{option}-", dir=excerpt.parent))
    decoder, speech, schedule = CASES[option]
    engine = Engine(Settings(database=directory / "index.sqlite3", auto_index=False, ingest_reasoning=False,
                             whisper=whisper, audio_batch=False, clip_device="cpu", clip_batch=4,
                             decode_backend=decoder, audio_device=speech, gpu_schedule=schedule))
    stopped = Event()
    baseline = gpu_memory()
    samples = []
    spans = {}
    sampled = []

    def decode_without_clip(source, *, stopped, decode_backend, decoder_report=None):
        # Exercise the production sampler, native clock, and JPEG preparation.
        # CLIP and frame SQLite writes are excluded from this scheduling-only run.
        cfg = engine.settings
        for _, _, frames in sample_chunks(db_asset(source), source["video_stream"], 0, cfg.chunk_seconds * US,
                                          round(cfg.change_seconds * US), cfg.change_threshold, decode_backend):
            if stopped():
                return
            sampled.extend((frame.flags, frame.at, frame.pts, frame.time_base, frame.id) for frame in frames)
        if not sampled:
            raise RuntimeError("No sampled video frames.")
        engine.store.update(source["id"], status="complete", visual_error=None)

    if decode_asr_only:
        engine._visual = decode_without_clip

    def monitor():
        while not stopped.is_set():
            at = perf_counter()
            free, total = gpu_memory()
            if total:
                samples.append((at, total-free))
            stopped.wait(.4)

    def timed(name, action):
        def stage(source):
            start = perf_counter()
            try:
                return action(source)
            finally:
                spans[name] = (start, perf_counter())
                logging.getLogger(__name__).info("%s stage completed in %.3f s", name, spans[name][1] - start)
        return stage

    sampler = Thread(target=monitor, daemon=True)
    try:
        source = engine.register(excerpt, start_ingestion=False)
        sid = source["id"]
        # The test calls the real run method directly, with no background dispatcher.
        with engine.store.connect() as db:
            db.execute("INSERT INTO ingestion_job(source,state,updated,reasoning) VALUES (?,'running',?,0)",
                       (sid, time()))
        engine.ingestion.visual = timed("visual", engine.ingestion.visual)
        engine.ingestion.audio = timed("audio", engine.ingestion.audio)
        cpu_start = cpu_ticks()
        process_start = process_time()
        started = perf_counter()
        sampler.start()
        try:
            result = engine.ingestion.run(sid)
        finally:
            finished = perf_counter()
            process_elapsed = process_time() - process_start
            cpu_end = cpu_ticks()
            stopped.set()
            sampler.join(timeout=2)
        with engine.store.connect() as db:
            counts = db.execute("SELECT COUNT(*),COALESCE(SUM((flags & ?) != 0),0) FROM frame WHERE source=?",
                                (ACCELERATED, sid)).fetchone()
            checkpoints = [json.loads(row["details"]) for row in db.execute(
                "SELECT details FROM speech_checkpoint WHERE source=? ORDER BY start,track", (sid,))]
        anchors = [list(row[1:]) for row in sampled if row[0] & ANCHOR]
        if decode_asr_only:
            counts = (len(sampled), sum(bool(row[0] & ACCELERATED) for row in sampled))
        final = engine.store.source(sid)
        host_cpu = None
        if cpu_start and cpu_end and cpu_end[1] > cpu_start[1]:
            host_cpu = 100 * (1 - (cpu_end[0] - cpu_start[0]) / (cpu_end[1] - cpu_start[1]))
        durations = {name: round(end-start, 3) for name, (start, end) in spans.items()}
        stage_peaks = {name: max((used for at, used in samples if start <= at <= end), default=None)
                       for name, (start, end) in spans.items()}
        output = dict(case=option, scope="decode_sampling_and_full_audio" if decode_asr_only else "full_local_index",
                      source_seconds=asset.duration / 1_000_000, result=result,
                      wall_seconds=round(finished-started, 3), stage_seconds=durations,
                      gpu_total_mib=baseline[1], gpu_baseline_used_mib=baseline[1]-baseline[0],
                      gpu_peak_used_mib=max((used for _, used in samples), default=None),
                      gpu_stage_peaks_mib=stage_peaks, gpu_samples=len(samples),
                      host_cpu_percent=round(host_cpu, 1) if host_cpu is not None else None,
                      python_cpu_seconds=round(process_elapsed, 3),
                      resources=asdict(engine.ingestion.resources),
                      frames=counts[0], nvdec_frames=counts[1],
                      anchor_count=len(anchors) if decode_asr_only else None,
                      anchor_clock_and_id_sha256=sha256(json.dumps(anchors).encode()).hexdigest()
                      if decode_asr_only else None,
                      whisper_devices=sorted({row["device"] for row in checkpoints if row.get("device")}),
                      audio_local_seconds={key: round(sum(row.get(key, 0) for row in checkpoints), 3)
                                           for key in ("decode_seconds", "vad_seconds", "model_seconds",
                                                       "inference_seconds", "embedding_seconds")},
                      audio_fallbacks=[row["fallback"] for row in checkpoints if row.get("fallback")],
                      cuda_initialization_fallbacks=[row["cuda_initialization_fallback"] for row in checkpoints
                                                     if row.get("cuda_initialization_fallback")],
                      segments=sum(row["segments"] for row in checkpoints), visual_status=final["status"],
                      audio_status=final["audio_status"], errors=[final["visual_error"], final["audio_error"]])
        (directory / "result.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("excerpt", type=Path)
    parser.add_argument("whisper", type=Path)
    parser.add_argument("--decode-asr-only", action="store_true",
                        help="Measure the production sampler and audio stage without CLIP and frame writes.")
    args = parser.parse_args()
    excerpt = args.excerpt.resolve(strict=True)
    if not excerpt.is_relative_to(DATA_ROOT):
        parser.error("Use a separate local excerpt under runtime/.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.case, excerpt, args.whisper.resolve(strict=True), args.decode_asr_only)
