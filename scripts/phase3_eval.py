"""Exercise the full indexed original through the live Phase 3 API."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import httpx

from backend.config import DATA_ROOT, ROOT, Settings, US
from backend.engine import Engine
from backend.telemetry import Profile
from scripts.phase2_diagnostics import clone_index

DATA = DATA_ROOT / "phase3"


def output(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def timed(client, route, payload):
    started = perf_counter()
    response = client.post(route, json=payload)
    wall = perf_counter() - started
    response.raise_for_status()
    return response.json(), wall


def markers(result, times):
    return [next((idx for idx, row in enumerate(result.get("candidates", []), 1)
                  if row["start"] <= time * US < row["end"]), None) for time in times]


def run(args):
    target = DATA / args.run
    if not target.resolve().is_relative_to(DATA):
        raise ValueError("Use a new local run name.")
    target.mkdir(exist_ok=False)
    pilot = json.loads((DATA / "pilot-source.json").read_text(encoding="utf-8"))
    sid = pilot["source_id"]
    cases = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/phase3_long_labels.json").read_text(encoding="utf-8"))
    if args.diagnostics:
        cases = [cases[i] for i in (0, 1, 3, 5, 6, 7)]
        originals = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/phase3_long_labels.json").read_text(encoding="utf-8"))
        for index, when in [(1, "55:55"), (2, "56:00"), (4, "56:00"), (5, "56:00")]:
            item = originals[index]
            cases.append(item | {"split": "clock-anchor diagnostic",
                                  "query": item["query"].rstrip("?") + f" near {when}?"})
    settings = replace(Settings.environment(), database=Path(pilot["database"]))
    engine = Engine(settings)
    route = f"/sources/{sid}/query"
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api",
                          trust_env=False, follow_redirects=False, timeout=180) as client:
            for idx, case in enumerate(cases):
                payload = {"query": case["query"]}
                result, elapsed = timed(client, route, payload)
                cached, cached_elapsed = timed(client, route, payload)
                ranks = markers(result, case["markers"])
                finding = dict(case=case, result=result, wall_s=elapsed, repeat_wall_s=cached_elapsed,
                               repeat_cache=cached["cached"], repeat_mode=cached.get("cache_mode"), marker_ranks=ranks)
                if case.get("control"):
                    profile = Profile(target / f"case-{idx:02d}-control")
                    with profile.use():
                        control = tuple(round(seconds * US) for seconds in case["control"])
                        finding["control"] = engine.ask(sid, case["query"], control=control, persist=False)
                output(target / f"case-{idx:02d}.json", finding)
                print(json.dumps(dict(case=case["category"], intent=result.get("intent"), verdict=result["verdict"],
                                      latency_s=round(result["elapsed_seconds"], 3), repeat_s=round(cached_elapsed, 3),
                                      ranks=ranks, calls=len(result["profile"]["model_calls"]),
                                      clips=[(clip["start"], clip["end"]) for clip in result["clips"]])), flush=True)
    finally:
        engine.close()
    short = target / "short-reference.sqlite3"
    clone_index(DATA_ROOT / "phase2/working.sqlite3", short)
    engine = Engine(replace(settings, database=short))
    try:
        source = next(row for row in engine.store.sources() if Path(row["path"]).name == "eval-silent.mp4")
        question = "Where is the campfire next to the wooden house?"
        result = engine.ask(source["id"], question, persist=False)
        output(target / "short-scene.json", result)
        print(json.dumps(dict(case="same Phase 2 campfire", verdict=result["verdict"],
                              time_s=result["elapsed_seconds"], calls=len(result["profile"]["model_calls"]))), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--diagnostics", action="store_true")
    run(parser.parse_args())
