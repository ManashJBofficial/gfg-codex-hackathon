"""Prepare a human review packet and audit an existing frozen HTTP run offline."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from scripts.phase1_baseline import FROZEN, REFERENCE, SNAPSHOTS, WORK, read_json


PRIORITY = {"f05", "p03", "p06", "g02", "g03", "g04", "g05",
            "e01", "e02", "e03", "e04", "e05", "x02", "x05", "x06"}
VERDICTS = {
    "correct": "The evidence supports the requested answer.",
    "partial": "Useful supported content remains incomplete or includes a material error.",
    "incorrect": "The answer conflicts with the evidence or returns the wrong result.",
    "incorrect_abstention": "Sufficient evidence exists, but the answer abstains.",
    "unverified": "Material correctness has not been independently established.",
    "correct_clarification": "The question needs clarification that the response requests.",
    "correct_abstention": "The response accurately states that the required evidence is insufficient.",
    "unsupported_capability": "The requested capability is unavailable and the response identifies that limitation.",
}


def frozen_rows(prefix):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", prefix):
        raise ValueError("Use a simple frozen run prefix.")
    cases = {row["id"]: row for row in read_json(FROZEN)}
    layout = {}
    for run, case, turn, category, _, _ in read_json(REFERENCE):
        layout[(case, turn)] = (run.rsplit("-", 1)[-1], category)
    found = {}
    for suffix, _ in SNAPSHOTS.values():
        path = WORK / f"{prefix}-{suffix}" / "responses.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["case"], row["turn"]
            if key in found or key not in layout or layout[key][0] != suffix or row["status"] >= 300:
                raise ValueError(f"Unexpected, repeated or failed frozen response: {key}")
            case = cases[key[0]]
            expected_query = case["turns"][key[1] - 1] if case.get("turns") else case["query"]
            if row["request"].get("text", row["request"].get("query")) != expected_query:
                raise ValueError(f"Frozen question changed: {key}")
            found[key] = row | {"criteria": case["expected"], "category": layout[key][1],
                                "question": expected_query, "run": f"{prefix}-{suffix}"}
    if len(found) != 57 or found.keys() != layout.keys():
        raise ValueError("The saved run does not contain the 57 frozen turns.")
    return [found[key] for key in layout]


def answer(row):
    response = row["response"]
    return response.get("assistant", response)


def clean(value):
    value = re.sub(r'(?i)\b(?:[a-z]:[\\/]|\\\\)[^\r\n"<>|]*?(?=\.(?:mp4|mkv|mov|avi|wav|sqlite3|jsonl?)\b)',
                   "[local path]", str(value or ""))
    value = re.sub(r'(?i)(?:file://[^\s<>"\]]+|https?://[^\s<>"\]]+|[a-z]:[\\/][^\s<>"\]]+|'
                   r'/(?:home|Users|mnt)/[^\s<>"\]]+)', "[local link or path]", value)
    return re.sub(r'(?i)\b(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{10,}|(?:api[_-]?key|access[_-]?token)\s*[:=]\s*\S+)',
                  "[redacted]", value)


def interval(item):
    return (f'{item.get("source_id", item.get("video_id", "?"))} · '
            f'{item["start"] / 1e6:.3f}–{item["end"] / 1e6:.3f} s')


def source_directory(rows):
    sources = {}
    for run in dict.fromkeys(row["run"] for row in rows):
        snapshot = Path(read_json(WORK / run / "runtime.json")["database"]).resolve(strict=True)
        if not snapshot.is_relative_to(WORK.resolve()):
            raise ValueError("The run must reference an isolated reliability snapshot.")
        with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as db:
            for sid, fingerprint, path in db.execute("SELECT id,fingerprint,path FROM source"):
                if sid in sources and sources[sid][0] != fingerprint:
                    raise ValueError("The saved runs disagree on a source fingerprint.")
                sources[sid] = fingerprint, re.split(r"[/\\]", path)[-1]
    return sources


def review_packet(rows, compact):
    lines = ["# Frozen HTTP review packet", "", f"{len(rows)} turns. Verdicts are unset.",
             "Citation resolution and playability only establish that a reference opens.",
             "Compact exports still contain generated answers and require review before sharing.", "",
             "## Verdicts", ""]
    lines.extend(f"- `{key}` · {description}" for key, description in VERDICTS.items())
    lines += ["", "## Source directory", ""]
    for sid, (fingerprint, basename) in source_directory(rows).items():
        name = "" if compact else f" · {clean(basename)}"
        lines.append(f"- `{sid}` · fingerprint `{fingerprint}`{name}")
    previous = defaultdict(list)
    for row in rows:
        result = answer(row)
        case, turn = row["case"], row["turn"]
        question, generated = clean(row["question"]), clean(result.get("answer"))
        lines += ["", f'## {case} · turn {turn}'+ (" · evidence priority" if case in PRIORITY else ""), "",
                  f"**Question** · {question}", "",
                  f'**Frozen criteria** · {clean(row["criteria"])}', ""]
        if previous[case]:
            for old_question, old_answer in previous[case]:
                lines += [f"**Earlier question** · {old_question}", "", f"**Earlier answer** · {old_answer}", ""]
        previous[case].append((question, generated))
        lines += ["**Generated answer**", "", generated, "", "**Independent verdict** · _unset_", ""]
        lines += ["Verify material details against original playback. For speech, compare ASR to the audio. "
                  "For visual claims, inspect the cited frames or interval. For suggested clips, check the full "
                  "edit for setup, payoff, continuity and the accuracy of its hook. Treat causal links and "
                  "identity claims as unresolved unless the source supports them.", ""]
        findings = result.get("findings") or result.get("citations") or []
        shown = findings[:8] if compact else findings
        for finding in shown:
            description = clean(finding.get("answer") or finding.get("text"))
            if compact:
                description = description[:240]
            lines.append(f'- Finding · {interval(finding)} · {description}')
        if len(shown) < len(findings):
            lines.append(f"- {len(findings) - len(shown)} additional finding records in the local packet.")
        for cut in row["response"].get("contract", {}).get("suggested_cuts", []):
            lines.append(f"- Suggested cut · {interval(cut)}")
        refs = {}
        for citation in row["citations"]:
            for ref in citation.get("resolved", []):
                refs[(ref["source_id"], ref["id"])] = ref
        if refs:
            lines.extend(["", "**Resolved evidence**", ""])
        for ref in list(refs.values())[:12] if compact else refs.values():
            if ref["kind"] == "frame":
                at = f'{ref["time"] / 1e6:.3f} s'
            else:
                at = f'{ref["start"] / 1e6:.3f}–{ref["end"] / 1e6:.3f} s'
            excerpt = f' · {clean(ref.get("text"))[:400]}' if not compact and ref.get("text") else ""
            lines.append(f'- {ref["kind"]} · {ref["source_id"]} · {at} · `{ref["id"]}`{excerpt}')
        if compact and len(refs) > 12:
            lines.append(f"- {len(refs) - 12} additional evidence references in the local packet.")
    return "\n".join(lines) + "\n"


def stage_shape(stage):
    rows = stage["rows"]
    identities = [(row.get("video_id"), row.get("id")) for row in rows if row.get("id")]
    refs = [(row.get("video_id"), ref["id"]) for row in rows for ref in row.get("evidence", ()) if ref.get("id")]
    source_intervals = defaultdict(set)
    for row in rows:
        if row.get("video_id") and row.get("start") is not None and row.get("end") is not None:
            source_intervals[row["video_id"]].add((row["start"], row["end"]))
    overlaps = 0
    for spans in source_intervals.values():
        prior_end = -1
        for start, end in sorted(spans):
            overlaps += int(start < prior_end)
            prior_end = max(end, prior_end)
    return {"stage": stage["stage"], "rows": len(rows), "identified_rows": len(identities),
            "unique_source_item_ids": len(set(identities)), "reference_occurrences": len(refs),
            "unique_source_evidence_ids": len(set(refs)), "unique_intervals": sum(map(len, source_intervals.values())),
            "overlapping_distinct_intervals": overlaps}


def audit(rows):
    output = []
    for row in rows:
        result = answer(row)
        trace = result.get("evaluation_trace") or row["response"].get("evaluation_trace") or {}
        usage = result.get("provider_usage") or {}
        ranking = result.get("ranking") or {}
        output.append({"case": row["case"], "turn": row["turn"], "category": row["category"],
                       "priority": row["case"] in PRIORITY,
                       "original_review": "pending independent labels", "wall_s": row["latency_s"],
                       "stage_ms": usage.get("stages_ms"), "calls": [
                           {k: call[k] for k in ("kind", "wall_ms", "frames", "finish", "timings") if k in call} |
                           {"input_tokens": (call.get("usage") or {}).get("prompt_tokens"),
                            "output_tokens": (call.get("usage") or {}).get("completion_tokens")}
                           for call in usage.get("model_calls", ())],
                       "stages": [stage_shape(stage) for stage in trace.get("retrieval", ())],
                       "prompt_trace_kinds": [prompt["kind"] for prompt in trace.get("provider_prompts", ())],
                       "ranking": {key: ranking[key] for key in ("considered", "requested", "returned") if key in ranking},
                       "packed_context": {key: result["knowledge_context"][key] for key in
                                          ("bytes", "available_rows", "included_rows", "omitted_rows")
                                          if key in (result.get("knowledge_context") or {})},
                       "resolved_public_intervals": len(row["citations"])})
    totals = Counter()
    for row in output:
        for call in row["calls"]:
            totals[f'{row["category"]}_input_tokens'] += call.get("input_tokens") or 0
    return {"turns": output, "input_tokens_by_category": dict(totals),
            "timing_note": "Missing timers were not captured. Timers and parallel call wall times can overlap.",
            "count_note": "Stage rows are observer outputs. Considered is a ranker-specific pool count. "
                          "Repeated evidence IDs and overlapping intervals do not establish semantic duplication.",
            "evidence_note": "Use independently reviewed IDs and phase2_evidence_trace.py to assign evidence survival."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    rows = frozen_rows(args.prefix)
    report = review_packet(rows, args.compact)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(report)
    if args.audit:
        with args.audit.open("x", encoding="utf-8") as out:
            json.dump(audit(rows), out, indent=2, ensure_ascii=False)
    print(f"Prepared {len(rows)} turns for independent review: {args.output}")


if __name__ == "__main__":
    main()
