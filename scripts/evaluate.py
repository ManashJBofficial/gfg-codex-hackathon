"""Run labelled questions through the local HTTP API. Controls run on the supplied original interval."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

from backend.config import DATA_ROOT, ROOT, Settings, US
from backend.engine import Engine

LOCAL = build_opener(ProxyHandler({}))
API = "http://127.0.0.1:8000/api"


def http(path, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    req = Request(API + path, data=payload, headers={"Content-Type": "application/json"})
    with LOCAL.open(req, timeout=240) as response:
        return json.load(response)


def intersects(interval, marker):
    return interval["start"] <= marker * US < interval["end"]


def run(args):
    label_path = Path(args.labels)
    cases = json.loads(label_path.read_text(encoding="utf-8"))
    settings = Settings.environment()
    source = next(row for row in http("/sources") if row["filename"] == args.filename)
    engine = Engine(settings) if args.controls else None
    results = []
    try:
        for case in cases:
            route = f"/sources/{source['id']}/query"
            before = perf_counter()
            output = http(route, {"query": case["query"]})
            marker = case.get("marker_seconds")
            rank = next((rank for rank, interval in enumerate(output["candidates"], 1)
                         if marker is not None and intersects(interval, marker)), None)
            details = dict(case=case, result=output, candidate_rank=rank,
                           wall_seconds=perf_counter() - before,
                           verdict_matches=output["verdict"] == case["expected"])
            if engine and case.get("control_seconds") and (
                args.all_controls or rank is None or output["verdict"] != case["expected"]
            ):
                bounds = tuple(round(second * US) for second in case["control_seconds"])
                details["control"] = engine.ask(source["id"], case["query"], control=bounds)
            results.append(details)
            print(json.dumps(dict(query=case["query"], rank=rank, verdict=output["verdict"],
                                  seconds=round(output["elapsed_seconds"], 3),
                                  control=details.get("control", {}).get("verdict"))), flush=True)
    finally:
        if engine:
            engine.close()
    stamp = dict(source=source, results=results)
    Path(args.output).write_text(json.dumps(stamp, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=DATA_ROOT / "acceptance/legacy-fixtures/evaluation_cases.json")
    parser.add_argument("--filename", default="eval-silent.mp4")
    parser.add_argument("--output", default=DATA_ROOT / "evaluation.json")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--all-controls", action="store_true")
    run(parser.parse_args())
