"""Measure the unchanged long source through the production API."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep

import httpx
import psutil

from backend.config import DATA_ROOT, ROOT
from scripts.phase2_diagnostics import gpu_samples


DATA = DATA_ROOT / "phase3"


def run(args):
    source_path = Path(args.source).resolve(strict=True)
    db_path = Path(args.database).resolve()
    api_process = psutil.Process(args.backend_pid)
    model_process = psutil.Process(args.model_pid)
    stopped = Event()
    stats = {"api_rss_mib": [], "api_cpu_percent": [], "model_rss_mib": [],
             "model_cpu_percent": [], "db_bytes": [], "wal_bytes": []}

    def size(path):
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    def sample():
        for process in (api_process, model_process):
            process.cpu_percent()
        while not stopped.wait(.5):
            for name, proc in (("api", api_process), ("model", model_process)):
                try:
                    stats[f"{name}_rss_mib"].append(proc.memory_info().rss / 2**20)
                    stats[f"{name}_cpu_percent"].append(proc.cpu_percent())
                except psutil.Error:
                    break
            stats["db_bytes"].append(size(db_path))
            stats["wal_bytes"].append(size(db_path.with_name(db_path.name + "-wal")))

    DATA.mkdir(exist_ok=True)
    worker = Thread(target=sample, daemon=True)
    worker.start()
    started = perf_counter()
    milestones = {}
    counters = None
    try:
        with gpu_samples() as gpu, httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}/api", timeout=240,
            trust_env=False, follow_redirects=False
        ) as client:
            registration = client.post("/sources", json={"path": str(source_path)})
            registration.raise_for_status()
            source = registration.json()
            milestones["registration_s"] = perf_counter() - started
            milestones["fingerprint_probe_s"] = source.get("registration_probe_s")
            sid = source["id"]
            (DATA / "pilot-source.json").write_text(json.dumps({
                "source_id": sid, "milestones": milestones, "size": source["size"], "duration": source["duration"],
                "database": str(db_path), "port": args.port,
            }, indent=2), encoding="utf-8")
            print(json.dumps({"registration": milestones, "source": source["filename"], "duration": source["duration"]}), flush=True)
            last_step = -1
            while True:
                elapsed = perf_counter() - started
                response = client.get(f"/sources/{sid}")
                response.raise_for_status()
                source = response.json()
                coverage = source["coverage"]
                if source["search_ready"]:
                    milestones.setdefault("first_searchable_s", elapsed)
                if source["status"] == "complete":
                    if "visual_complete_s" not in milestones:
                        counters = {"api_user_s": api_process.cpu_times().user,
                                    "api_system_s": api_process.cpu_times().system}
                    milestones.setdefault("visual_complete_s", elapsed)
                step = coverage["indexed_us"] // 300_000_000
                if step != last_step or source["status"] == "error":
                    print(json.dumps({"seconds": round(elapsed, 1), "visual": source["status"],
                                      "context": source["context_status"], "coverage": coverage,
                                      "visual_error": source["visual_error"]}), flush=True)
                    last_step = step
                if source["status"] == "error":
                    break
                if source["status"] == "complete" and source["context_status"] in {"complete", "partial", "error"}:
                    milestones["context_terminal_s"] = elapsed
                    break
                sleep(1)
            report = dict(source=source, milestones=milestones, visual_process_cpu=counters,
                          peak_gpu_mib=max(gpu, default=None),
                          resource_peak={name: max(values, default=0) for name, values in stats.items()},
                          cpu_mean_percent={name: sum(values) / max(1, len(values)) for name, values in stats.items()
                                            if name.endswith("cpu_percent")})
            (DATA / "pilot-results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({name: value for name, value in report.items() if name != "source"}), flush=True)
    finally:
        stopped.set()
        worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--backend-pid", type=int, required=True)
    parser.add_argument("--model-pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=8003)
    run(parser.parse_args())
