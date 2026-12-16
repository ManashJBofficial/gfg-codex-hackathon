"""Measure local conversational retrieval on independently approved development cases."""
import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path, PureWindowsPath
import platform
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTIONS = ROOT / "eval" / "dev_questions.json"
PROPOSALS = ROOT / "eval" / "proposed_questions.json"
US = 1_000_000
TOP_K = (5, 10, 20)
MOMENT_TOLERANCE = 5 * US
FRAME_TOLERANCE = 100_000
REQUIRED = {"id", "recording", "scope", "question", "type", "modality", "gold"}


@dataclass(frozen=True)
class Case:
    id: str
    recording: str
    scope: str
    question: str
    type: str
    modality: str
    gold: tuple


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def approved_cases(path=QUESTIONS, *, provisional=False):
    if not path.is_file():
        raise ValueError(f"Approved development questions are missing at {path}. Add them before running the baseline.")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("The approved dataset must be a nonempty JSON array.")
    if provisional:
        if any(not isinstance(row, dict) or row.get("status") != "unapproved" for row in raw):
            raise ValueError("Provisional evaluation requires explicitly unapproved proposals.")
        raw = [{key: row[key] for key in REQUIRED if key in row} for row in raw]
        raw += [row | {"id": f"{row['id']}-auto", "modality": "any"} for row in raw
                if row.get("type") == "moment" and row.get("modality") == "speech_only"]
    cases, ids = [], set()
    for index, row in enumerate(raw, 1):
        label = f"case {index}"
        if not isinstance(row, dict) or not REQUIRED <= row.keys() or row.keys() - REQUIRED - {"notes"}:
            raise ValueError(f"{label}: unexpected or missing fields.")
        if any(not isinstance(row[key], str) or not row[key].strip() for key in REQUIRED - {"gold"}):
            raise ValueError(f"{label}: expected nonempty text fields.")
        if "notes" in row and not isinstance(row["notes"], str):
            raise ValueError(f"{label}: notes must be text.")
        case_id = row["id"].strip()
        if case_id in ids:
            raise ValueError(f"{label}: duplicate case ID {case_id}.")
        ids.add(case_id)
        if row["scope"] == "project":
            raise ValueError(f"{label}: project cases require an approved source-aware gold schema.")
        if row["scope"] != "video" or row["type"] not in {"moment", "exact_frame", "summary", "negative"}:
            raise ValueError(f"{label}: invalid scope or type.")
        if row["modality"] not in {"any", "visual_only", "speech_only"}:
            raise ValueError(f"{label}: invalid modality.")
        filename = PureWindowsPath(row["recording"])
        if filename.name != row["recording"] or not filename.suffix:
            raise ValueError(f"{label}: recording must be an exact filename without directories.")
        if row["type"] == "exact_frame" and row["modality"] == "speech_only":
            raise ValueError(f"{label}: exact_frame requires visual evidence.")
        gold = row["gold"]
        if (not isinstance(gold, list) or (row["type"] == "negative" and gold)
                or (row["type"] in {"moment", "exact_frame"} and not gold)):
            raise ValueError(f"{label}: invalid gold list for this question type.")
        intervals = []
        for interval in gold:
            if not isinstance(interval, dict) or set(interval) != {"start_s", "end_s"}:
                raise ValueError(f"{label}: gold interval requires start_s and end_s.")
            start, end = interval["start_s"], interval["end_s"]
            if any(type(value) not in {int, float} or not 0 <= value <= 1e9 or not isfinite(value)
                   for value in (start, end)):
                raise ValueError(f"{label}: invalid gold time.")
            bounds = round(start * US), round(end * US)
            if bounds[0] > bounds[1] or (bounds[0] == bounds[1] and row["type"] != "exact_frame"):
                raise ValueError(f"{label}: invalid gold interval bounds.")
            if bounds in intervals:
                raise ValueError(f"{label}: duplicate gold interval.")
            intervals.append(bounds)
        cases.append(Case(**{key: row[key].strip() for key in REQUIRED - {"gold"}}, gold=tuple(intervals)))
    return cases, digest(raw)


def resolve_cases(db, project, cases):
    """Require exact, unique catalog filenames and explicit project membership."""
    sources = {}
    members = {row[0] for row in db.execute("SELECT source FROM project_video WHERE project=?", (project,))}
    for row in db.execute("SELECT id,path,fingerprint,duration,revision FROM source"):
        source = dict(row)
        sources.setdefault(PureWindowsPath(source["path"]).name.casefold(), []).append(source)
    resolved = []
    for case in cases:
        matches = sources.get(case.recording.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"{case.id}: recording {case.recording!r} has {len(matches)} matches in the catalog.")
        source = matches[0]
        if source["id"] not in members:
            raise ValueError(f"{case.id}: recording is not a member of project {project!r}.")
        if any(not 0 <= start < source["duration"] or end > source["duration"] for start, end in case.gold):
            raise ValueError(f"{case.id}: gold interval is outside the source timeline.")
        resolved.append(source)
    return resolved


def evidence_rows(rows, *, citations=False):
    """Capture rank and source provenance without copying raw transcript or image data."""
    result, seen = [], set()
    for row in rows:
        items = (row.get("citations") or [row]) if citations else [row]
        for item in items:
            refs = [{key: ref[key] for key in ("id", "kind", "time", "start", "end", "track", "pts", "time_base")
                     if key in ref} for ref in item.get("evidence", [])]
            item_key = (item.get("video_id"), item.get("start"), item.get("end"))
            key = (*item_key, item.get("kind"), tuple(ref.get("id") for ref in refs)) if citations else item_key
            if key in seen:
                continue
            seen.add(key)
            result.append(dict(rank=len(result) + 1, id=item.get("id"), video_id=item_key[0], start=item_key[1],
                               end=item_key[2], kind=item.get("kind"), match=item.get("match"), evidence=refs))
    return result


def modality_ok(row, modality):
    kinds = {ref.get("kind") for ref in row["evidence"]}
    return bool(kinds) and (modality == "any" or kinds <= {
        "visual_only": {"frame"}, "speech_only": {"speech", "transcript"},
    }[modality])


def moment_hit(row, gold):
    start, end = row["start"], row["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        return False
    low, high = gold
    span, gold_span = end - start, high - low
    overlap = min(end, high + MOMENT_TOLERANCE) - max(start, low - MOMENT_TOLERANCE)
    return span <= max(10 * US, 2 * gold_span) and 2 * overlap >= min(span, gold_span)


def exact_frame_matches(row, gold):
    first, last = gold
    return any(ref.get("kind") == "frame" and type(ref.get("pts")) is int and ref.get("time_base")
               and type(ref.get("time")) is int and first - FRAME_TOLERANCE <= ref["time"] <= last + FRAME_TOLERANCE
               for ref in row["evidence"])


def score(case, source, ranked, citations, result, errors, *, unsupported_operation=None):
    sid = source["id"]
    rows = ([] if ranked is None else ranked) + citations
    eligible = lambda row: row["video_id"] == sid and modality_ok(row, case.modality)
    metrics = dict(recall_at_5=None, recall_at_10=None, recall_at_20=None, citation_interval_precision=None,
                   exact_frame_hit=None, summary_thirds=None, abstained=None, answer_correct=None,
                   source_scope_compliant=all(row["video_id"] == sid for row in rows) if rows else None,
                   modality_compliant=all(modality_ok(row, case.modality) for row in rows) if rows else None)
    if case.type in {"moment", "exact_frame"}:
        match = exact_frame_matches if case.type == "exact_frame" else moment_hit
        metrics["end_to_end_retrieval_success"] = not unsupported_operation and not errors and all(
            any(eligible(row) and match(row, gold) for row in citations) for gold in case.gold)
    else:
        metrics["end_to_end_retrieval_success"] = None
    if unsupported_operation:
        return metrics
    if case.type == "negative":
        metrics["abstained"] = (not errors and bool(result.get("tools")) and result["outcome"] == "insufficient_evidence"
                                and bool(result["answer"].strip()) and not citations and not result["claims"])
    if errors:
        return metrics
    if case.type == "moment":
        if ranked is not None:
            for k in TOP_K:
                metrics[f"recall_at_{k}"] = sum(any(eligible(row) and moment_hit(row, gold)
                    for row in ranked[:k]) for gold in case.gold) / len(case.gold)
        if citations:
            metrics["citation_interval_precision"] = sum(eligible(row) and any(moment_hit(row, gold)
                for gold in case.gold) for row in citations) / len(citations)
    elif case.type == "exact_frame":
        metrics["exact_frame_hit"] = any(eligible(row) and exact_frame_matches(row, gold)
                                         for row in citations for gold in case.gold)
    elif case.type == "summary":
        metrics["summary_thirds"] = sorted({min(2, (row["start"] + row["end"]) * 3 // (2 * source["duration"]))
            for row in citations if eligible(row) and type(row["start"]) is int and type(row["end"]) is int})
    return metrics


def unsupported_local_operation(case, plan, tools):
    execution = plan.get("execution", {})
    task = execution.get("tool")
    if not task:
        tasks = plan.get("tasks") or tools
        task = tasks[0] if tasks else None
    if task == "acoustic_event":
        return "acoustic_event_verification"
    if task == "occurrences" and tuple(execution.get("required") or plan.get("modalities", ())) != ("speech",):
        return "visual_occurrence_verification"
    if case.type == "negative" and case.modality == "visual_only":
        return "visual_negative_verification"
    return None


def run_case(engine, project, case, source):
    from backend import conversational
    from backend.contracts import answer_contract

    stages, search_coverage = {}, []
    native_search = conversational.search_project

    def observe(stage, rows):
        stages.setdefault(stage, []).extend(evidence_rows(rows))

    def capture_search(*args, **kwargs):
        response = native_search(*args, **kwargs)
        search_coverage.extend({key: row.get(key) for key in ("video_id", "state", "detail")}
                               for row in response["coverage"])
        if response.get("incomplete"):
            search_coverage.append({"state": "incomplete"})
        return response

    question = case.question
    if case.modality == "visual_only":
        question += "\nUse visual evidence only."
    elif case.modality == "speech_only":
        question += "\nUse only the transcript."
    started = perf_counter()
    try:
        with patch.object(conversational, "search_project", side_effect=capture_search):
            result = conversational.converse(engine, project, [source["id"]], question,
                case.modality != "visual_only", False, Event(), persist=False, require_ready=True,
                observe_retrieval=observe)
        contract = answer_contract(result, [source], project_id=project)
    except Exception as exc:
        result = dict(answer="", claims=[], findings=[], failures=[{"reason": type(exc).__name__, "detail": str(exc)}])
        contract = None
    elapsed = perf_counter() - started
    failures = list(result.get("failures", []))
    execution_failed = (contract is None or any(row["state"] == "error" for row in search_coverage)
                        or any(failure["reason"] != "deadline" for failure in failures))
    missing_coverage = [row for row in search_coverage if row["state"] != "searched"]
    plan = result.get("evidence_plan", {})
    timed_out = (plan.get("sufficiency") == "budget_exhausted"
                 or any(failure["reason"] == "deadline" for failure in failures)
                 or any(row["state"] == "deferred" for row in missing_coverage))
    unsupported = unsupported_local_operation(case, plan, result.get("tools", [])) if contract else None
    if contract and contract.outcome == "temporarily_unavailable" and not timed_out and not unsupported:
        execution_failed = True
        failures.append({"reason": "temporarily_unavailable"})
    if execution_failed or timed_out or missing_coverage:
        unsupported = None
    incomplete = bool(missing_coverage)
    errors = failures + missing_coverage
    if timed_out and not any(error.get("reason") == "deadline" for error in errors):
        errors.append({"reason": "deadline"})
    ranked = stages.get("retrieved", stages.get("shortlist"))
    if ranked is not None:
        ranked = evidence_rows(ranked)
    citations = evidence_rows(result.get("findings", []), citations=True)
    outcome = contract.outcome if contract else "execution_failed"
    result["outcome"] = outcome
    metrics = score(case, source, ranked, citations, result, errors, unsupported_operation=unsupported)
    return dict(case_id=case.id, type=case.type, modality=case.modality, elapsed_ms=round(elapsed * 1000, 3),
                outcome=outcome, answer=result["answer"], source_id=source["id"], evidence_plan=plan,
                observed_stage_timings_ms=result.get("provider_usage", {}).get("stages_ms", {}),
                observed_evidence_kinds=sorted({ref["kind"] for row in (ranked or []) + citations
                                                for ref in row["evidence"] if ref.get("kind")}),
                retrieval_trace=stages, ranked_candidates=ranked, selected_evidence=citations,
                search_coverage=search_coverage, failures=errors, timed_out=timed_out,
                execution_failed=execution_failed, incomplete=incomplete, unsupported_operation=unsupported,
                wall_time_over_budget=elapsed >= engine.settings.query_seconds, metrics=metrics,
                review_key=digest([asdict(case), source["fingerprint"], result["answer"], citations]))


def summarize(rows):
    aggregate = {}
    operations = {}
    for row in rows:
        if reason := row.get("unsupported_operation"):
            operations[reason] = operations.get(reason, 0) + 1
    for field in ("execution_failed", "timed_out", "incomplete"):
        count = sum(bool(row.get(field)) for row in rows)
        aggregate[field] = {"count": count, "rate": count / len(rows)}
    deadline_overruns = sum(bool(row.get("wall_time_over_budget")) for row in rows)
    aggregate["wall_time_over_budget"] = {"count": deadline_overruns, "rate": deadline_overruns / len(rows)}
    aggregate["unsupported_operations"] = {"count": sum(operations.values()), "by_reason": operations}
    aggregate["completed_moment_attempts"] = sum(row["type"] == "moment" and not row["failures"]
        and not row.get("unsupported_operation") for row in rows)
    for metric in rows[0]["metrics"]:
        values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
        if metric != "summary_thirds":
            aggregate[metric] = {"mean": sum(values) / len(values) if values else None, "scored": len(values)}
    # Include unsuccessful attempt time so faster failures cannot disappear from latency reporting.
    latencies = sorted(row["elapsed_ms"] for row in rows)
    aggregate.update(p50_ms=latencies[ceil(.50 * len(latencies)) - 1],
                     p95_ms=latencies[ceil(.95 * len(latencies)) - 1],
                     executions=len(rows), failed_or_incomplete=sum(bool(row["failures"]) for row in rows))
    return aggregate


def run(args):
    if args.provisional and args.reviews:
        raise ValueError("Use the approved dataset to attach independent answer reviews.")
    cases, dataset_hash = approved_cases(PROPOSALS, provisional=True) if args.provisional else approved_cases()
    if args.recording:
        filenames = {name.casefold() for name in args.recording}
        if filenames - {case.recording.casefold() for case in cases}:
            raise ValueError("Every --recording filename must exist in the approved dataset.")
        cases = [case for case in cases if case.recording.casefold() in filenames]
    if not 0 <= args.warmup <= 3 or not 1 <= args.repeats <= 10:
        raise ValueError("Use 0–3 warmup passes and 1–10 measured passes.")
    from backend.config import DATA_ROOT, Settings
    from backend.engine import Engine
    from backend.media import assert_original
    from httpx import Client

    output = args.output.resolve()
    if not output.is_relative_to(DATA_ROOT.resolve()) or output.exists():
        raise ValueError("Choose a new output file under runtime/.")
    database = args.database.resolve(strict=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with (closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=5)) as original,
          TemporaryDirectory(dir=DATA_ROOT, prefix="retrieval-baseline-") as directory):
        original.execute("PRAGMA query_only=ON")
        snapshot = Path(directory) / "snapshot.sqlite3"
        with closing(sqlite3.connect(snapshot)) as work:
            original.backup(work)
            work.row_factory = sqlite3.Row
            sources = resolve_cases(work, args.project, cases)
        engine = Engine(Settings(database=snapshot, auto_index=False, ingest_reasoning=False, cloud_enabled=False,
                                 clip_device="cpu", decode_backend="cpu", audio_device="cpu",
                                 query_seconds=args.query_seconds))
        rows = []
        try:
            for source in sources:
                assert_original(engine.store.source(source["id"]))
            with patch.object(Client, "send", side_effect=RuntimeError("Network disabled for retrieval evaluation.")):
                for phase, passes in (("warmup", args.warmup), ("measure", args.repeats)):
                    for repeat in range(1, passes + 1):
                        for case, source in zip(cases, sources, strict=True):
                            print(f"{phase} {repeat}/{passes} {case.id}", file=sys.stderr, flush=True)
                            result = run_case(engine, args.project, case, source)
                            if phase == "measure":
                                rows.append(result | {"repeat": repeat})
        finally:
            engine.close()
    if args.reviews:
        reviews = json.loads(args.reviews.read_text(encoding="utf-8-sig"))
        if not isinstance(reviews, dict) or any(type(value) is not bool for value in reviews.values()):
            raise ValueError("Reviews must map independently reviewed execution keys to true or false.")
        keys = {row["review_key"] for row in rows}
        if reviews.keys() - keys:
            raise ValueError("A review key does not match the executed answers and citations.")
        for row in rows:
            if not row["failures"] and not row["unsupported_operation"]:
                row["metrics"]["answer_correct"] = reviews.get(row["review_key"])
    config = dict(label_status="provisional_unverified" if args.provisional else "independently_approved",
                  project=args.project, query_seconds=args.query_seconds, warmup_passes=args.warmup,
                  measured_passes=args.repeats, case_ids=[case.id for case in cases], runtime="offline_cpu", system=platform.system(),
                  processor=platform.processor(), logical_cpus=os.cpu_count(), python=platform.python_version())
    index_hash = digest([[row[k] for k in ("id", "fingerprint", "duration", "revision")] for row in sources])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, timeout=5, text=True).strip()
    backend_patch = subprocess.check_output(["git", "diff", "HEAD", "--", "backend"], cwd=ROOT, timeout=5)
    report = dict(schema_version=2, settings=config, dataset_sha256=dataset_hash, index_sha256=index_hash,
                  commit=revision, backend_worktree_modified=bool(backend_patch),
                  backend_patch_sha256=sha256(backend_patch).hexdigest(),
                  summary=summarize(rows), results=rows)
    if args.compare:
        before = json.loads(args.compare.read_text(encoding="utf-8-sig"))
        if any(before.get(key) != report[key] for key in ("schema_version", "settings", "dataset_sha256", "index_sha256")):
            raise ValueError("Baseline and current run differ in schema, settings, labels, or source index revision.")
        old, new = before["summary"]["p95_ms"], report["summary"]["p95_ms"]
        change = 100 * (new - old) / old if old > 0 else None
        report["comparison"] = dict(baseline_summary=before["summary"], p95_before_ms=old, p95_after_ms=new,
                                    p95_change_percent=change, exceeds_25_percent=change > 25 if change is not None else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps({"output": str(output), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provisional", action="store_true", help="Measure unapproved proposal intervals and paired Auto variants.")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--project", default="library")
    parser.add_argument("--recording", action="append", help="Run only approved cases for this exact filename. Repeat to select several.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-seconds", type=int, default=15, choices=range(3, 61), metavar="3–60")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--reviews", type=Path)
    try:
        run(parser.parse_args())
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, f"{error}\n")
