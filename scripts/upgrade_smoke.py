"""One bounded end-to-end smoke using public synthetic pixels and a disposable SQLite index."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from dataclasses import replace

from backend.config import DATA_ROOT, ROOT, Settings
from backend.engine import Engine
from backend.media import ACCELERATED, original_evidence
from backend.semantic import encoder as semantic_encoder


def main():
    with TemporaryDirectory(prefix="upgrade-smoke-", dir=DATA_ROOT) as temporary:
        base = Path(temporary)
        source = base / "synthetic-red-blue.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=red:s=640x360:r=30:d=4",
            "-f", "lavfi", "-i", "color=c=blue:s=640x360:r=30:d=4",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
        ], check=True, timeout=15)
        settings = replace(Settings.environment(), database=base / "smoke.sqlite3", auto_index=False,
                           observation_seconds=4, chunk_seconds=4, max_context_windows=2,
                           whisper=None, change_seconds=0.5, timeout=12)
        if settings.provider != "deepseek":
            raise SystemExit("Select DeepSeek for the synthetic-only smoke.")
        engine = Engine(settings)
        try:
            started = perf_counter()
            registered = engine.register(str(source))
            source_id = registered["id"]
            with engine.guard:
                job = engine.jobs.get(source_id)
            if job:
                job.result(timeout=35)
            visual_elapsed = perf_counter() - started
            indexed = engine.view(source_id)
            assert indexed["status"] == "complete", indexed["visual_error"]
            with engine.store.connect() as db:
                frames = db.execute("SELECT * FROM frame WHERE source=? ORDER BY time", (source_id,)).fetchall()
                vectors = db.execute("SELECT COUNT(*) FROM embedding").fetchone()[0]
            exact_jpeg = original_evidence(engine.store.source(source_id), dict(frames[0]))
            print(json.dumps(dict(visual_s=round(visual_elapsed, 3), indexed_s=indexed["coverage"]["indexed_us"] / 1e6,
                                  nvdec_frames=sum(bool(frame["flags"] & ACCELERATED) for frame in frames),
                                  frames=len(frames), image_vectors=vectors, exact_jpeg_bytes=len(exact_jpeg),
                                  clip_execution=engine.encoder.providers)), flush=True)
            engine.consent(source_id, {"context", "frames"}, settings.reasoner_url,
                           settings.reasoner_model, settings.reasoner_version)
            started = perf_counter()
            engine._index(source_id, Event())
            context_elapsed = perf_counter() - started
            indexed = engine.view(source_id)
            assert indexed["context_status"] == "complete", indexed["context_error"]
            with engine.store.connect() as db:
                semantic_vectors = db.execute("SELECT COUNT(*) FROM observation_embedding").fetchone()[0]
            result = engine.ask(source_id, "Describe what you can see near 00:05", persist=False, transcripts=False)
            print(json.dumps(dict(context_s=round(context_elapsed, 3),
                                  observations=indexed["coverage"]["observation_count"],
                                  semantic_vectors=semantic_vectors,
                                  semantic_execution="CPUExecutionProvider" if semantic_encoder() else "unavailable",
                                  answer=result["answer"], verdict=result["verdict"],
                                  query_s=round(result["elapsed_seconds"], 4),
                                  query_path=result["cache_mode"])), flush=True)
        finally:
            engine.close()


def semantic_only():
    """Exercise durable semantic ranking using existing observations and zero media decoding."""
    import sqlite3
    import sys

    from backend.retrieval import Timeline, semantic_ranks
    from backend.semantic import observation_text
    from backend.store import Store

    original = DATA_ROOT / "phase3/original.sqlite3"
    started = perf_counter()
    with TemporaryDirectory(prefix="semantic-smoke-", dir=DATA_ROOT) as temporary:
        copy = Path(temporary) / "observation-smoke.sqlite3"
        with sqlite3.connect(original.as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(copy) as dst:
            src.backup(dst)
        src.close()
        dst.close()
        store = Store(copy)
        source = store.sources()[0]
        observations = store.observations(source["id"])
        dense = semantic_encoder()
        if not dense or not observations:
            print("Offline MiniLM or indexed observations are missing.", file=sys.stderr)
            return 1
        vectors = dense.encode([observation_text(row["body"]) for row in observations])
        with store.connect() as db:
            db.executemany("INSERT OR REPLACE INTO observation_embedding VALUES (?,?,?)",
                           [(row["id"], dense.id, vector.tobytes())
                            for row, vector in zip(observations, vectors, strict=True)])
        with store.connect() as db:
            ranks = semantic_ranks(db, source, ["What is visible in the wooden room?"], Timeline(source["duration"]), False)
            persisted = db.execute("SELECT COUNT(*) FROM observation_embedding").fetchone()[0]
        assert persisted == len(observations) and ranks
        print(json.dumps(dict(observation_vectors=persisted, ranked_intervals=len(ranks),
                              execution="CPUExecutionProvider", seconds=round(perf_counter() - started, 3))))
        return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(semantic_only() if sys.argv[1:] == ["--semantic-only"] else main())
