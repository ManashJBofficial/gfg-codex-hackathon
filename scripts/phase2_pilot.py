"""Measure the real five-minute integrated pipeline through the local API."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil

from backend.config import DATA_ROOT, ROOT
from scripts.evaluate import http
from scripts.phase2_diagnostics import gpu_samples
from scripts.phase2_eval import DATA, use_assets


def run(args):
    path = DATA / "pilot-her-5m.mp4"
    database = Path(args.database).resolve()
    model = psutil.Process(args.model_pid)
    backend = psutil.Process(args.api_pid)
    sizes = [[], []]
    stopped = Event()

    def sample():
        while not stopped.is_set():
            for history, process in zip(sizes, (backend, model), strict=True):
                try:
                    history.append(process.memory_info().rss)
                except psutil.Error:
                    pass
            stopped.wait(.25)

    worker = Thread(target=sample, daemon=True)

    def disk_size():
        return sum(file.stat().st_size for file in [database, database.with_name(database.name + "-wal")]
                   if file.exists())

    worker.start()
    began = perf_counter()
    before = disk_size()
    try:
        with gpu_samples() as gpu:
            state = use_assets([path])[path.name]
            sid = state["source"]["id"]
            case = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/phase2_pilot.json").read_text(encoding="utf-8"))[0]
            query = http(f"/sources/{sid}/query", {"query": case["query"]})
            context = http(f"/sources/{sid}/context")
            result = dict(state=state, query=query, context=context, peak_gpu_mib=max(gpu, default=None),
                          peak_api_rss_mib=max(sizes[0], default=0) / 2**20,
                          peak_model_rss_mib=max(sizes[1], default=0) / 2**20,
                          elapsed=perf_counter() - began, input_bytes=path.stat().st_size,
                          database_before_bytes=before, database_after_bytes=disk_size())
            (DATA / "pilot-results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
            print(json.dumps(dict(query=query["verdict"], latency=query["elapsed_seconds"],
                                  model_calls=len(query["profile"]["model_calls"]), gpu=result["peak_gpu_mib"],
                                  ram=[result["peak_api_rss_mib"], result["peak_model_rss_mib"]],
                                  storage_added=result["database_after_bytes"] - before)), flush=True)
    finally:
        stopped.set()
        worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-pid", type=int, required=True)
    parser.add_argument("--model-pid", type=int, required=True)
    parser.add_argument("--database", required=True)
    run(parser.parse_args())
