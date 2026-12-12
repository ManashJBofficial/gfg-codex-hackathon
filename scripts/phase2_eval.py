"""Run Phase 2 questions through the local app, then isolate verification with known intervals."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

from backend.config import DATA_ROOT, ROOT, Settings, US
from backend.engine import Engine
from backend.telemetry import Profile
from scripts.evaluate import http
from scripts.phase2_diagnostics import gpu_samples

DATA = DATA_ROOT / "phase2"


def use_assets(paths):
    registered = {}
    for path in paths:
        started = perf_counter()
        source = http("/sources", {"path": str(path.resolve(strict=True))})
        registered[path.name] = (source["id"], started)
    states = {}
    for name, (sid, started) in registered.items():
        readiness = {}
        while perf_counter() - started < 720:
            source = http(f"/sources/{sid}")
            elapsed = perf_counter() - started
            if source["search_ready"]:
                readiness.setdefault("search_ready_seconds", elapsed)
            if source["status"] == "complete":
                readiness.setdefault("visual_complete_seconds", elapsed)
            if source["context_ready"] or source["context_status"] in {"error", "partial"}:
                readiness["context_terminal_seconds"] = elapsed
                break
            if source["status"] == "error":
                break
            sleep(.75)
        states[name] = dict(source=source, readiness=readiness)
        print(json.dumps(dict(source=name, coverage=source["coverage"], readiness=readiness,
                              context_status=source["context_status"], context_error=source["context_error"])),
              flush=True)
    return states


def markers(case):
    return case.get("markers", [case["marker_seconds"]] if "marker_seconds" in case else [])


def ranks_for(result, case):
    return [
        next((rank for rank, interval in enumerate(result["candidates"], 1)
              if interval["start"] <= mark * US < interval["end"]), None)
        for mark in markers(case)
    ]


def score_boundary(result, case):
    ranges = case.get("boundary_ranges")
    if not ranges:
        return []
    estimates = [clip["boundary"]["onset"] for clip in result["clips"]
                 if clip.get("boundary", {}).get("basis") == "sampled_transition"]
    return [
        {
            "reference_s": [left, right],
            "prediction_s": [a / US, b / US],
            "midpoint_error_s": round(abs((a + b) / (2 * US) - (left + right) / 2), 3),
            "reference_overlaps": a <= right * US and b >= left * US,
            "bracket_s": round((b - a) / US, 3),
        }
        for left, right in ranges for a, b in estimates if a <= right * US and b >= left * US
    ]


def benchmark(args):
    directory = DATA / args.run
    if not directory.resolve().is_relative_to(DATA):
        raise ValueError("Use a run name inside runtime/phase2.")
    directory.mkdir(parents=True, exist_ok=False)
    if args.suite == "regression":
        cases = [row | {"source": "eval-silent.mp4"} for row in
                 json.loads((DATA_ROOT / "acceptance/legacy-fixtures/evaluation_cases.json").read_text(encoding="utf-8"))]
    else:
        cases = json.loads((ROOT / f"tests/phase2_{args.suite}.json").read_text(encoding="utf-8"))
    if args.only is not None:
        cases = [cases[index] for index in args.only]
    known_sources = {row["filename"]: row for row in http("/sources")}
    missing = {case["source"] for case in cases} - known_sources.keys()
    if missing:
        use_assets([DATA_ROOT / name if name == "eval-silent.mp4" else DATA / name
                    for name in sorted(missing)])
        known_sources = {row["filename"]: row for row in http("/sources")}
    engine = Engine(Settings.environment()) if args.controls else None
    try:
        for index, case in enumerate(cases):
            source = known_sources[case["source"]]
            started = perf_counter()
            with gpu_samples() as gpu:
                result = http(f"/sources/{source['id']}/query", {"query": case["query"]})
            recorded = dict(case=case, result=result, wall_seconds=perf_counter() - started,
                            peak_gpu_mib=max(gpu, default=None), marker_ranks=ranks_for(result, case),
                            boundary_comparisons=score_boundary(result, case),
                            verdict_matches=result["verdict"] == case["expected"])
            if engine and case.get("control_seconds"):
                control = tuple(round(second * US) for second in case["control_seconds"])
                profile = Profile(directory / f"case-{index:02d}-control")
                with profile.use(), gpu_samples() as gpu:
                    decision = engine.ask(source["id"], case["query"], control=control)
                recorded["control"] = decision
                recorded["control_gpu_mib"] = max(gpu, default=None)
            (directory / f"case-{index:02d}.json").write_text(
                json.dumps(recorded, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(json.dumps(dict(source=source["filename"], question=case["query"],
                                  verdict=result["verdict"], marker_ranks=recorded["marker_ranks"],
                                  wall=round(recorded["wall_seconds"], 3),
                                  control=recorded.get("control", {}).get("verdict"),
                                  model_calls=len(result.get("profile", {}).get("model_calls", [])))),
                  flush=True)
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--suite", choices=["regression", "heldout", "speech", "pilot"], required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--only", nargs="+", type=int)
    benchmark(parser.parse_args())
