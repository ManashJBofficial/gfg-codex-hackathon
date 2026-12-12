"""Replay bounded conversational questions locally against disposable copies of saved indexes."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

from backend.config import DATA_ROOT, ROOT, US, Settings
from backend.conversation_knowledge import editorial_selection, recommended_clip
from backend.conversational import converse
from backend.engine import Engine


CASES = DATA_ROOT / "acceptance" / "legacy-fixtures" / "production_intelligence_cases.json"
DATABASES = {
    "roundtable": ("runtime/workspaces/roundtable.sqlite3", "Actress Roundtable"),
    "day7": ("runtime/workspaces/legacy-day7.sqlite3", None),
}


def open_snapshot(source, destination):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as original:
        original.execute("PRAGMA query_only=ON")
        with closing(sqlite3.connect(destination)) as working:
            original.backup(working)


def row_data(rows):
    return [dict(id=row["id"], video_id=row["video_id"], start=row["start"], end=row["end"],
                 kind=row["kind"], evidence_ids=[ref["id"] for ref in row["evidence"]])
            for row in rows]


def interval_recall(hits, intervals):
    if not intervals:
        return None
    return sum(any(row["start"] < end*US and row["end"] > start*US for row in hits)
               for start, end in intervals) / len(intervals)


def rate(count, total):
    return round(count / total, 4) if total else None


def score(case, result, captured, duration, review, fingerprint):
    hits = result["findings"]
    clips = [row["recommended_clip"] for row in hits if row.get("recommended_clip")]
    occupied = {min(4, row.get("episode_start", row["start"]) * 5 // max(1, duration)) for row in hits}
    usage = [c["usage"] for c in result.get("provider_usage", {}).get("model_calls", []) if c.get("usage")]
    metrics = dict(
        candidate_recall=None, evidence_relevance=None, answer_correct=None, unsupported_claim_rate=None,
        interval_usefulness=None, abstention=(not hits and not result.get("claims")
            if case.get("expected_abstention") else None),
        indexed_reference_overlap=interval_recall(captured.get("retrieved", []), case.get("index_intervals", [])),
        timeline_fifths=sorted(occupied), selected_findings=len(hits), recommended_clips=len(clips),
        supporting_intervals_per_idea=[len(row.get("segments", [])) for row in hits if row.get("editorial")],
        longest_clip_seconds=max(((c["end"]-c["start"])/US for c in clips), default=None),
        latency_seconds=result["elapsed_seconds"],
        provider_tokens=(sum(u.get("total_tokens", 0) for u in usage) if usage else
                         0 if not result.get("attempts") else None),
    )
    result_key = sha256(json.dumps([fingerprint, case["query"], result["answer"], row_data(hits), clips],
                                  sort_keys=True).encode()).hexdigest()
    provenance = (review and review.get("basis") == "independent_original_media_review"
                  and review.get("source_fingerprint") == fingerprint)
    if provenance:
        metrics["candidate_recall"] = interval_recall(captured.get("retrieved", []), review.get("intervals_seconds", []))
    if provenance and review.get("result_key") == result_key:
        metrics.update(
            evidence_relevance=rate(review.get("relevant_findings", 0), review.get("judged_findings", 0)),
            answer_correct=review.get("answer_correct"),
            unsupported_claim_rate=rate(review.get("unsupported_claims", 0), review.get("judged_claims", 0)),
            interval_usefulness=rate(review.get("useful_intervals", 0), review.get("judged_intervals", 0)),
        )
    return metrics, result_key


def evaluate(label, path, prefix, cases, reviews, saved):
    results = []
    with TemporaryDirectory(dir=DATA_ROOT, prefix="intelligence-eval-") as directory:
        snapshot = Path(directory) / "snapshot.sqlite3"
        open_snapshot(path, snapshot)
        settings = Settings(database=snapshot, auto_index=False, ingest_reasoning=False, cloud_enabled=False,
                            clip_device="cpu", decode_backend="cpu", audio_device="cpu", query_seconds=6)
        engine = Engine(settings, encoder=SimpleNamespace(identity="evaluation-no-visual-decoding"))
        try:
            members = engine.projects.members("library")
            available = [engine.store.source(row["source"]) for row in members]
            if prefix is None and label == "day7":
                recorded = DATA_ROOT / "phase3" / "pilot-source.json"
                sid = json.loads(recorded.read_text(encoding="utf-8-sig"))["source_id"]
                matching = [s for s in available if s["id"] == sid]
            else:
                matching = [s for s in available if Path(s["path"]).name.casefold().startswith(prefix.casefold())]
            if len(matching) != 1:
                raise SystemExit(f"Select a unique Library filename prefix for {label}.")
            source = matching[0]
            for case in cases:
                captured = {}

                def observe(stage, rows):
                    captured[stage] = row_data(rows)

                if saved:
                    with closing(sqlite3.connect(snapshot)) as db:
                        rows = db.execute("""SELECT body FROM conversational_cache WHERE
                            json_extract(body,'$.query')=? ORDER BY rowid DESC""", (case["query"],))
                        result = next((body for (raw,) in rows if (body := json.loads(raw)).get("mode") == "deepseek"
                                       and body.get("findings") and all(row.get("video_id") == source["id"]
                                            for row in body["findings"])), None)
                    if result is None:
                        results.append(dict(id=case["id"], status="saved_response_unavailable"))
                        continue
                    if result.get("ranking"):
                        result["findings"] = editorial_selection(result["findings"], result["ranking"]["requested"])
                else:
                    result = converse(engine, "library", [source["id"]], case["query"], True, False, Event(),
                                      persist=False, observe_retrieval=observe)
                metrics, result_key = score(case, result, captured, source["duration"], reviews.get(case["id"]),
                                            source["fingerprint"])
                item = dict(id=case["id"], source=label, fingerprint=source["fingerprint"],
                            split=case["split"], category=case["category"], query=case["query"],
                            mode="saved" if saved else "local", metrics=metrics, result_key=result_key, tools=result["tools"],
                            candidate_trace=captured, answer=result["answer"], findings=row_data(result["findings"]),
                            clips=[r["recommended_clip"] for r in result["findings"] if r.get("recommended_clip")])
                results.append(item)
        finally:
            engine.close()
    return results


def replay_editorial(folder, database, output):
    """Recompute cuts from the original accepted aliases and inspect contained speech locally."""
    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    case = next(item for item in saved if item["case"]["category"] == "editorial")
    packet_id = next(row["request"] for row in case["calls"] if row["images"] == 0)
    captured = json.loads((folder / f"call-{packet_id:02}.json").read_text(encoding="utf-8"))
    content = captured["messages"][-1]["content"][0]["text"]
    if " Navigation: " not in content:
        # A planner call, if present, comes before the synthesis packet.
        packet_id = case["calls"][1]["request"]
        captured = json.loads((folder / f"call-{packet_id:02}.json").read_text(encoding="utf-8"))
        content = captured["messages"][-1]["content"][0]["text"]
    prompt, packet_text = content.rsplit(" Evidence: ", 1)
    packet = json.loads(packet_text)
    support = json.loads(prompt.rsplit(" Navigation: ", 1)[1])["support"]
    sid = case["findings"][0]["video_id"]
    replay = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        for claim in case["model_claims"]:
            rows = []
            for alias in claim["refs"]:
                entry = packet[alias]
                if entry["v"] != 1:
                    raise ValueError("This replay requires one scoped source.")
                start, end = entry["t"]
                units = [support[name] for name in entry.get("support", [])]
                rows.append(dict(video_id=sid, start=start, end=end, answer=entry["text"], label=alias,
                                 support_units=[dict(start=unit[1], end=unit[2], text=unit[4]) for unit in units]))
            clip = recommended_clip(rows, sid, target=claim["text"],
                                    headline=claim["title"] + " " + claim.get("hook", ""))
            excerpts = [row[0] for row in db.execute("""SELECT text FROM transcript WHERE source=?
                AND start>=? AND end<=? ORDER BY start,id""",
                (sid, clip["start"], clip["end"]))] if clip else []
            item = dict(title=claim["title"], clip=clip, contained_speech=excerpts)
            replay.append(item)
            print(claim["title"], [clip["start"]/US, clip["end"]/US] if clip else "no cited cut")
    if output:
        with output.open("x", encoding="utf-8") as report:
            json.dump(replay, report, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "held-out"), default="development")
    parser.add_argument("--source", choices=(*DATABASES, "all"), default="all")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--saved", action="store_true", help="Read retained cloud answers without sending requests.")
    parser.add_argument("--replay-editorial", type=Path, help="Recompute cuts from a saved private live run.")
    parser.add_argument("--review", type=Path, help="Independent labels keyed by case ID.")
    parser.add_argument("--output", type=Path, help="Optional private detailed report under runtime/.")
    for label in DATABASES:
        parser.add_argument(f"--{label}-db", type=Path)
        parser.add_argument(f"--{label}-prefix")
    args = parser.parse_args()
    if args.output and not args.output.resolve().is_relative_to(DATA_ROOT):
        parser.error("Keep detailed outputs under runtime/.")
    if args.replay_editorial:
        replay_editorial(args.replay_editorial, args.roundtable_db or ROOT / DATABASES["roundtable"][0], args.output)
        return
    reviews = json.loads(args.review.read_text(encoding="utf-8")) if args.review else {}
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = []
    for label, (default, prefix) in DATABASES.items():
        chosen = [c for c in cases if c["split"] == args.split and c["source"] == label]
        if not chosen or args.source not in (label, "all"):
            continue
        results.extend(evaluate(label, getattr(args, label + "_db") or ROOT / default,
                                getattr(args, label + "_prefix") or prefix, chosen, reviews, args.saved))
    for row in results:
        print(json.dumps({"id": row["id"], **(row.get("metrics") or {"status": row["status"]})}))
    if args.output:
        with args.output.open("x", encoding="utf-8") as report:
            json.dump(results, report, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
