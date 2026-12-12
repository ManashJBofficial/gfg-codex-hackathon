"""One paired, preparation-only measurement of the next Day 7 window."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from backend.config import DATA_ROOT, ROOT
from backend.media import render_for_model
from backend.semantic import encoder, observation_text
from backend.store import Store, cache_semantic_evidence, save_frames
from backend.telemetry import Profile, stage
from backend.temporal_sampling import observation_frames


def main():
    data = DATA_ROOT / "phase3"
    asset_id = json.loads((data / "pilot-source.json").read_text())["source_id"]
    with TemporaryDirectory(prefix="semantic-preparation-", dir=DATA_ROOT) as work:
        copy = Path(work) / "index.sqlite3"
        original = sqlite3.connect((data / "original.sqlite3").as_uri() + "?mode=ro", uri=True)
        replica = sqlite3.connect(copy)
        try:
            original.backup(replica)
        finally:
            replica.close()
            original.close()
        store = Store(copy)
        source = store.source(asset_id)
        with store.connect() as db:
            provenance = [dict(row) for row in db.execute(
                """SELECT model,context_key,COUNT(*) AS windows,SUM(end-start)/1000000.0 AS seconds
                   FROM observation WHERE source=? GROUP BY model,context_key""", (asset_id,))]
        print(json.dumps(dict(provenance=provenance, active_context=source["context_version"])), flush=True)
        known = store.observations(asset_id)
        previous = next(row["body"] for row in reversed(known) if row["body"].get("reasoning_provider") == "deepseek")
        start = max(row["end"] for row in known)
        end = start + 30_000_000
        load_start = perf_counter()
        model = encoder()
        acquire_seconds = perf_counter() - load_start
        if model is None:
            raise RuntimeError("MiniLM is unavailable.")
        text = observation_text(previous)
        report = {}
        for mode in ("baseline", "optimized"):
            profile = Profile()
            counters = {}
            begin = perf_counter()
            with profile.use():
                selected = observation_frames(store, source, start, end, 7,
                                              baseline=mode == "baseline", decoder_profile=counters)
                with stage("model_jpeg_preparation"):
                    jpeg_sizes = [len(render_for_model(frame.jpeg, 448)) for frame in selected]
                with stage("minilm_inference"):
                    model.encode([text])
                with stage("sqlite_transaction"), store.connect() as db:
                    save_frames(db, source, selected)
                    if mode == "optimized":
                        cache_semantic_evidence(db, selected)
            report[mode] = dict(seconds=round(perf_counter() - begin, 3), frames=len(selected),
                                times=[frame.at for frame in selected], jpeg_bytes=jpeg_sizes,
                                decoder=counters, **profile.metrics())
            print(json.dumps({mode: report[mode]}), flush=True)
        print(json.dumps(dict(interval_s=[start / 1e6, end / 1e6],
                              cold_minilm_seconds=round(acquire_seconds, 3),
                              same_timestamps=report["baseline"]["times"] == report["optimized"]["times"],
                              deepseek_requests=0, summaries_generated=0)), flush=True)


if __name__ == "__main__":
    main()
