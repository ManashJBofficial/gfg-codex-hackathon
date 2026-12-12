"""Run or summarize the frozen V2.7 HTTP benchmark on isolated snapshots."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import ceil
import os
from pathlib import Path
import re
import sqlite3
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "runtime"
DATA_ROOT = ROOT / "runtime"
WORK = DATA_ROOT / "video-reliability"
FROZEN = DATA_ROOT / "acceptance" / "legacy-fixtures" / "reliability_acceptance_candidates.json"
REFERENCE = DATA_ROOT / "acceptance" / "legacy-fixtures" / "evidence_v27_release_review.json"
SNAPSHOTS = {
    "roundtable": ("round", "roundtable.sqlite3"),
    "series": ("series", "series.sqlite3"),
}
GRADES = {"correct", "correct_clarification", "correct_abstention", "partial",
          "incorrect", "incorrect_abstention", "unverified", "unsupported_capability"}
PASS = {"correct", "correct_clarification", "correct_abstention"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def latency(values):
    values = sorted(values)
    return {"median": median(values), "p95": values[ceil(len(values) * .95) - 1],
            "max": values[-1]} if values else None


def grade(key, rows):
    expected = {(row[1], row[2]): row[3] for row in rows}
    if expected != key:
        raise ValueError("Review must cover each frozen turn exactly once with its original category.")
    if len(rows) != len(key) or any(row[4] not in GRADES or not row[5].strip() for row in rows):
        raise ValueError("Review requires an allowed assessment and a reason for every turn.")
    return {(row[1], row[2]): (row[4], row[5]) for row in rows}


def digest(entry):
    response = entry["response"]
    answer = response.get("assistant", response)
    evidence = response.get("contract", {}).get("evidence") or []
    findings = answer.get("findings", answer.get("citations", [])) or []
    refs = entry.get("citations", [])
    calls = answer.get("provider_usage", {}).get("model_calls", [])
    trace = answer.get("evaluation_trace") or response.get("evaluation_trace") or {}
    candidate_stages = []
    for stage in trace.get("retrieval", []):
        rows = stage.get("rows", [])
        candidate_stages.append({"stage": stage["stage"], "rows": len(rows),
                                 "sources": len({r.get("video_id") for r in rows if r.get("video_id")}),
                                 "kinds": dict(Counter(r.get("kind", "unknown") for r in rows))})
    return {
        "case": entry["case"], "turn": entry["turn"], "http": entry["status"],
        "latency_s": entry["latency_s"], "mode": answer.get("mode"),
        "outcome": response.get("contract", {}).get("outcome"),
        "provider_calls_recorded": len(calls),
        "provider_calls_with_usage": sum(isinstance(c.get("usage"), dict) and
                                         "prompt_tokens" in c["usage"] for c in calls),
        "input_tokens": sum((c.get("usage") or {}).get("prompt_tokens", 0) for c in calls),
        "output_tokens": sum((c.get("usage") or {}).get("completion_tokens", 0) for c in calls),
        "provider_frames": sum(c.get("frames", 0) for c in calls),
        "intervals": len(refs),
        "invalid_intervals": sum(not c.get("interval_valid") or c.get("range_status") != 206 for c in refs),
        "evidence_references": sum(len(c["item"]["evidence_ids"]) for c in refs),
        "unresolved_references": sum(max(0, len(c["item"]["evidence_ids"]) - len(c["resolved"])) for c in refs),
        "returned_findings": len(findings), "contract_evidence_entries": len(evidence),
        "ranking": answer.get("ranking"), "coverage": answer.get("knowledge_context"),
        "candidate_stages": candidate_stages,
        "plan": answer.get("evidence_plan"),
        "failure_codes": [
            {"phase": item.get("phase"), "reason": item.get("reason")}
            for item in answer.get("failures", [])
        ],
        "claim_rejections": dict(Counter(item.get("reason", "unknown")
                                         for item in answer.get("claim_diagnostics", []))),
    }


def report_turns(prefix, expected, assessment):
    groups = defaultdict(list)
    seen = set()
    for suffix, _ in SNAPSHOTS.values():
        path = WORK / f"{prefix}-{suffix}" / "responses.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            key = item["case"], item["turn"]
            if key in seen or key not in expected:
                raise ValueError(f"Unexpected or repeated turn {key!r} in {path.name}.")
            seen.add(key)
            row = digest(item)
            if assessment:
                row["assessment"], row["review_reason"] = assessment[key]
            groups[expected[key]].append(row)
    rows = [row for group in groups.values() for row in group]
    scored = assessment is not None and seen == expected.keys() and all(r["http"] < 300 for r in rows)
    answerable = [r for name, group in groups.items() for r in group if name != "ambiguity" and
                  r.get("assessment") not in {"correct_abstention", "unsupported_capability"}]
    score = lambda group: {"correct": sum(r["assessment"] in PASS for r in group), "total": len(group)}
    metrics = ("provider_calls_recorded", "provider_calls_with_usage", "provider_frames",
               "input_tokens", "output_tokens", "intervals", "invalid_intervals",
               "evidence_references", "unresolved_references")
    return {
        "status": "scored" if scored else "awaiting_review" if seen == expected.keys() else "incomplete",
        "turns_completed": len(rows), "turns_expected": len(expected),
        "http_failures": sum(r["http"] >= 300 for r in rows),
        "overall": score(rows) if scored else None,
        "answerable": {"correct": sum(r["assessment"] == "correct" for r in answerable),
                       "total": len(answerable)} if scored else None,
        "latency_s": latency([r["latency_s"] for r in rows]),
        "totals": {name: sum(r[name] for r in rows) for name in metrics},
        "categories": {name: {"turns": len(group), "score": score(group) if scored else None,
                              "latency_s": latency([r["latency_s"] for r in group])}
                       for name, group in groups.items()},
        "turns": rows,
    }


def run(prefix, reference):
    destinations = [WORK / f"{prefix}-{suffix}" for suffix, _ in SNAPSHOTS.values()]
    if any(path.exists() for path in destinations):
        raise ValueError("Choose a new run name. Existing run directories are preserved.")
    for suffix, filename in SNAPSHOTS.values():
        snapshot = WORK / f"v25-baseline-{suffix}" / filename
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM source LIMIT 1").fetchone() is None:
                raise ValueError(f"No registered sources in {snapshot.name}.")
    for catalog, (suffix, filename) in SNAPSHOTS.items():
        snapshot = WORK / f"v25-baseline-{suffix}" / filename
        ids = list(dict.fromkeys(row[1] for row in reference if row[0].endswith("-" + suffix)))
        print(f"[{catalog}] Running {len(ids)} cases through isolated dashboard HTTP", flush=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT)))
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "scripts" / "video_reliability_http.py"),
            catalog, f"{prefix}-{suffix}", "--snapshot", str(snapshot), "--cloud",
            "--accounting-only", "--fresh-reasoning", "--cases", str(FROZEN), "--only", *ids,
        ], cwd=ROOT, env=env, timeout=1800, check=False)
        if result.returncode:
            return result.returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Fresh short output directory prefix")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-cloud", action="store_true", help="Explicitly run paid requests on the frozen snapshots")
    mode.add_argument("--report-only", action="store_true", help="Read saved files, with no network calls")
    parser.add_argument("--review", type=Path, help="Completed review of these exact responses")
    parser.add_argument("--output", type=Path, help="Write the report to a new file")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,64}", args.name):
        parser.error("Use a simple run name.")
    if args.run_cloud and args.review:
        parser.error("Review the new responses before applying assessments with --report-only.")
    if args.output and args.output.exists():
        parser.error("--output must identify a new report file.")
    old = read_json(REFERENCE)
    expected = {(row[1], row[2]): row[3] for row in old}
    if len(old) != 57 or len(expected) != 57:
        parser.error("Expected the unchanged 57 unique V2.7 turns.")
    review = read_json(args.review) if args.review else None
    if review and any(row[0] not in {f"{args.name}-round", f"{args.name}-series"} for row in review):
        parser.error("Review names must identify the new run. Do not reuse historical grades.")
    assessment = grade(expected, review) if review is not None else None
    WORK.mkdir(exist_ok=True)
    status = 0
    if args.run_cloud:
        try:
            status = run(args.name, old)
        except (OSError, ValueError, subprocess.TimeoutExpired, sqlite3.Error) as exc:
            print(f"Baseline stopped: {exc}", file=sys.stderr)
            status = 1
    report = report_turns(args.name, expected, assessment)
    output = args.output or WORK / f"{args.name}-baseline.json"
    write_json(output, report)
    template = WORK / f"{args.name}-review-template.json"
    if not template.exists():
        write_json(template, [[f"{args.name}-{row[0].rsplit('-', 1)[-1]}",
                               *row[1:4], None, ""] for row in old])
    print(f"{report['status']}: {report['turns_completed']}/{len(expected)} turns, "
          f"{report['totals']['invalid_intervals']} invalid intervals. Report: {output}")
    return status or int(report["turns_completed"] != len(expected) or report["http_failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
