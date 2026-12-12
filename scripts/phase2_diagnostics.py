"""Reproduce Phase 1's action packets with real model replies and local evidence."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import subprocess
from threading import Thread

from backend.config import DATA_ROOT, ROOT, Settings, US
from backend.engine import Engine
from backend.query import inspect_candidate
from backend.telemetry import Profile


@contextmanager
def gpu_samples():
    values = []
    try:
        proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=200"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        yield values
        return

    def read():
        for line in proc.stdout:
            if line.strip().isdigit():
                values.append(int(line.strip()))

    worker = Thread(target=read, daemon=True)
    worker.start()
    try:
        yield values
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        worker.join(timeout=2)
        proc.stdout.close()


def clone_index(origin, target):
    if not target.exists():
        with sqlite3.connect(f"{origin.resolve().as_uri()}?mode=ro", uri=True) as read:
            with sqlite3.connect(target) as write:
                read.backup(write)


def main(args):
    root = (DATA_ROOT / "phase2").resolve()
    output = (root / args.run).resolve()
    if not output.is_relative_to(root):
        raise ValueError("Use a run name inside runtime/phase2.")
    output.mkdir(parents=True, exist_ok=False)
    database = root / "comparison.sqlite3"
    clone_index(DATA_ROOT / "phase1.sqlite3", database)
    settings = replace(Settings.environment(), database=database)
    engine = Engine(settings)
    phases = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/evaluation_cases.json").read_text(encoding="utf-8"))
    source = next(source for source in engine.store.sources() if Path(source["path"]).name == "eval-silent.mp4")
    records = []
    try:
        for number in args.cases:
            case = phases[number]
            start, end = [round(t * US) for t in case["control_seconds"]]
            cap = Profile(output / f"case-{number:02d}")
            with gpu_samples() as gpu, cap.use():
                result = inspect_candidate(engine.store, engine.reasoner, settings, source, case["query"],
                                           {"start": start, "end": end, "ranks": {}})
            details = dict(case=case, result=result, metrics=cap.metrics(), gpu_peak_mib=max(gpu, default=None),
                           configuration=settings.verification_config)
            records.append(details)
            print(json.dumps(dict(case=number, verdict=result["verdict"], basis=result.get("basis"),
                                  peak=details["gpu_peak_mib"], metrics=cap.metrics())), flush=True)
    finally:
        engine.close()
    (output / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--cases", type=int, nargs="+", default=[1, 2])
    main(parser.parse_args())
