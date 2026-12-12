"""Join independent source labels to an existing frozen HTTP run without inference."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from backend.evidence import evidence_record


def contains_reference(row, source, ref):
    return row.get("video_id") == source and any(item.get("id") == ref for item in row.get("evidence", ()))


def observed_drafts(trace, source, ref):
    """Join draft citations only when the saved serialized packet matches observer order."""
    packets = [stage["rows"] for stage in trace.get("retrieval", ()) if stage["stage"] == "packet"]
    prompts = [prompt for prompt in trace.get("provider_prompts", ()) if prompt["kind"] == "conversation_answer"]
    if not packets or len(packets) != len(prompts):
        return None
    reports = []
    for observed, prompt in zip(packets, prompts):
        try:
            packet = json.loads(prompt["text"].rsplit(" Evidence: ", 1)[1])
            if list(packet) != [f"E{i}" for i in range(1, len(observed) + 1)]:
                return None
            if any((item.get("t") or [item.get("start_us"), item.get("end_us")]) !=
                   [row["start"], row["end"]] for item, row in zip(packet.values(), observed)):
                return None
        except (IndexError, KeyError, TypeError, AttributeError, ValueError):
            return None
        aliases = [alias for alias, row in zip(packet, observed) if contains_reference(row, source, ref)]
        draft = prompt.get("structured_output")
        linked = (None if not isinstance(draft, dict) else
                  [i for i, claim in enumerate(draft.get("claims", ()), 1)
                   if set(claim.get("refs", ())) & set(aliases)])
        reports.append({"packet_aliases": aliases, "draft_claim_ordinals": linked,
                        "basis": "conversation text evidence packet"})
    return reports


def first_observed_gap(stages):
    unseen = []
    ordered = list(stages.items())
    for index, (name, hit) in enumerate(ordered):
        if hit is None:
            unseen.append(name)
        elif not hit:
            return {"stage": name, "earlier_unobserved": unseen,
                    "later_observed": [key for key, value in ordered[index + 1:] if value]}
    return {"stage": None, "unobserved": unseen}


def inspect_label(db, reply, label):
    source, kind = (label[key] for key in ("source_id", "kind"))
    ref = label.get("evidence_id")
    metadata = db.execute("SELECT fingerprint,duration FROM source WHERE id=?", (source,)).fetchone()
    start, end = label["start_us"], label["end_us"]
    if (not metadata or metadata[0] != label["fingerprint"] or kind not in {"frame", "transcript"}
            or type(start) is not int or type(end) is not int or not 0 <= start <= end <= metadata[1]):
        raise ValueError("Check source fingerprint, modality and independently reviewed interval.")
    if not label.get("original_review", "").strip():
        raise ValueError("Record an independent original review for each reference.")
    primary = evidence_record(db, source, ref, kind=kind) if ref else None
    if primary and primary["kind"] != kind:
        primary = None
    if primary and not (start <= primary["time"] <= end if kind == "frame" else
                        primary["start"] <= end and primary["end"] > start):
        raise ValueError("The provided persistent reference is outside the reviewed interval.")
    response = reply["response"]
    answer = response.get("assistant", response)
    trace = answer.get("evaluation_trace") or response.get("evaluation_trace") or {}
    stages = {}
    for stage in trace.get("retrieval", ()):
        hits = stages.setdefault(stage["stage"], [])
        hits.append(next((i for i, row in enumerate(stage["rows"], 1)
                          if contains_reference(row, source, ref)), None))
    resolved = [row for row in reply.get("citations", ()) if row["item"]["source_id"] == source and
                row["interval_valid"] and any(item["id"] == ref for item in row["resolved"])]
    drafts = observed_drafts(trace, source, ref) if ref else None
    visual_calls = [call for call in (answer.get("provider_usage") or {}).get("model_calls", ()) if call.get("frames")]
    image_context = None
    if kind == "frame" and primary and visual_calls and all("frame_references" in call for call in visual_calls):
        image_context = any(item["id"] == ref and item["time"] == primary["time"]
                            for call in visual_calls for item in call["frame_references"])
    def seen(name):
        return any(rank is not None for rank in stages[name]) if ref and name in stages else None

    text_context = any(d["packet_aliases"] for d in drafts) if drafts is not None else None
    stage_state = {"index": (primary is not None if ref else
                             False if label.get("index_review") == "absent" else None),
                   "retrieved": seen("retrieved"), "shortlist": seen("shortlist"),
                   "provider_context": image_context if kind == "frame" else text_context,
                   "model_draft_reference": (any(d["draft_claim_ordinals"] for d in drafts)
                                             if drafts and all(d["draft_claim_ordinals"] is not None for d in drafts)
                                             else None),
                   "final_citation": bool(resolved) if ref else None}
    original_support = label.get("original_support")
    return {"case": label["case"], "turn": label["turn"], "source_id": source, "evidence_id": ref,
            "independent_original_review": label["original_review"], "original_interval_us": [start, end],
            "original_support": original_support, "index_reference_resolved": primary is not None if ref else None,
            "candidate_rank": stages.get("retrieved"), "shortlist_rank": stages.get("shortlist"),
            "model_packet_rank": stages.get("packet"), "all_observed_stages": stages,
            "exact_text_draft_links": drafts, "stage_state": stage_state,
            "provider_text_context": text_context, "provider_image_context": image_context,
            "first_observed_gap": first_observed_gap(stage_state) if original_support is True else None,
            "provider_calls_logged": [call["kind"] for call in trace.get("provider_prompts", ())],
            "final_citation_resolved": bool(resolved),
            "final_playback_confirmed": any(row.get("range_status") == 206 for row in resolved),
            "claim_review": answer.get("claim_diagnostics", []),
            "independent_answer_verdict": label.get("answer_review", "pending")}


def oracle_packets(catalog, labels, coverage, replies, grades):
    failed = {(case, turn): grade for _, case, turn, _, grade, _ in grades
              if grade in {"partial", "incorrect", "incorrect_abstention"}}
    groups = {}
    for label, trace in zip(labels, coverage):
        name = label.get("oracle_group")
        if not name:
            continue
        key = label["case"], label["turn"]
        if key not in failed or label.get("original_support") is not True or not trace["index_reference_resolved"]:
            raise ValueError("Oracle references must be independently confirmed, indexed, and from a graded failed turn.")
        if label["turn"] != 1:
            raise ValueError("Automatic oracle packets are limited to standalone questions or opening turns.")
        reply = replies[key]
        kind = "speech" if label["kind"] == "transcript" else "frame"
        scope = (key, label["source_id"], label["fingerprint"], kind)
        previous, packet = groups.setdefault(name, (scope, {
            "catalog": catalog, "case": key[0], "turn": key[1], "source_id": label["source_id"],
            "fingerprint": label["fingerprint"], "query": reply["request"].get("query", reply["request"].get("text")),
            "kind": kind, "evidence_ids": [], "original_review": "",
        }))
        if previous != scope:
            raise ValueError("Keep each oracle group on one turn, source and modality.")
        if label["evidence_id"] not in packet["evidence_ids"]:
            packet["evidence_ids"].append(label["evidence_id"])
            packet["original_review"] += label["original_review"].strip() + "\n"
        if len(packet["evidence_ids"]) > (1 if kind == "frame" else 12):
            raise ValueError("Use at most one frame or twelve speech references per oracle group.")
    if not 1 <= len(groups) <= 8:
        raise ValueError("Select one to eight confirmed oracle groups.")
    return [packet for _, packet in groups.values()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--http-run", required=True, type=Path)
    cli.add_argument("--labels", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--graded", type=Path, help="Completed independent frozen-turn verdicts")
    cli.add_argument("--oracle-packets", type=Path, help="Export explicitly selected, verified oracle groups")
    args = cli.parse_args()
    if bool(args.graded) != bool(args.oracle_packets):
        cli.error("--graded and --oracle-packets must be supplied together")
    runtime = json.loads((args.http_run / "runtime.json").read_bytes())
    snapshot = Path(runtime["database"]).resolve(strict=True)
    root = Path(__file__).resolve().parents[1] / "runtime" / "video-reliability"
    if not snapshot.is_relative_to(root.resolve()):
        cli.error("The HTTP run must refer to an isolated reliability snapshot.")
    rows = [json.loads(line) for line in (args.http_run / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    replies = {(row["case"], row["turn"]): row for row in rows}
    if len(replies) != len(rows):
        cli.error("Select an HTTP run with one response per case and turn.")
    labels = json.loads(args.labels.read_bytes())
    with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        coverage = [inspect_label(db, replies[(label["case"], label["turn"])], label) for label in labels]
    if args.oracle_packets:
        catalog = json.loads((args.http_run / "manifest.json").read_bytes())["catalog"]
        graded = [row for row in json.loads(args.graded.read_bytes()) if row[0] == args.http_run.name]
        packets = oracle_packets(catalog, labels, coverage, replies, graded)
        with args.oracle_packets.open("x", encoding="utf-8") as out:
            json.dump(packets, out, ensure_ascii=False, indent=2)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump({"rows": coverage, "rank_note": "null stage means unobserved; null rank within a stage means the ID was absent",
                   "review_note": "Citation survival does not establish claim correctness. A first observed gap "
                                  "with earlier unobserved stages is not a confirmed first loss."},
                  destination, indent=2, ensure_ascii=False)
    print(f"{len(coverage)} labeled evidence records traced. Report: {args.output}")


if __name__ == "__main__":
    main()
