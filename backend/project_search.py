"""Local query fan-out restricted to an explicit project membership snapshot."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from math import ceil
from pathlib import Path
import re
from time import perf_counter

from .conversation_relevance import question_topics
from .deadline import Budget
from .grounded_evidence import normalized_claim, observation_answer, salient_words
from .indexed_lookup import indexed_findings
from .media import assert_original
from .reasoner_errors import QueryStopped
from .retrieval import STOP_WORDS, tokens
from .screen_text import screen_matches


COLLECTION_TERMS = set(
    "across all collection compare comparing differences different each entire footage happened "
    "happens how overview project recordings recording similar similarities summarize summary "
    "them these this throughout videos video what whole".split()
)
RECORDING_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
RECORDING_REFERENCE = re.compile(r"\b(first|second|third|fourth|fifth)\s+(?:video|recording|session|clip)\b", re.I)
RECORDING_COMPARISON = re.compile(
    r"\b(?:compar\w+|contrast\w+|between\s+(?:the\s+)?(?:two|both)|"
    r"each\s+(?:recording|session|video)|both\s+(?:recordings|sessions|videos)|"
    r"(?:other|next)\s+recording|which\s+(?:recording|session|video).{1,180}\band which)\b",
    re.I,
)
KIND_WEIGHTS = {
    "verified_event": 1.0, "sampled_frame_observation": 0.85, "screen_text": 0.8,
    "transcript": 0.8, "ai_observation": 0.7, "episode_outcomes": 0.7, "episode_activity": 0.65,
    "episode_events": 0.65, "episode_discussion": 0.65, "episode_objectives": 0.6,
    "source_utterances": 0.65, "context": 0.6, "visual_suggestion": 0.2,
}


def citation_rows(db, source, citations, include_speech):
    rows = []
    for cite in citations:
        ref = cite.get("id")
        if not ref:
            continue
        observation = db.execute("""SELECT start,end,body
                                    FROM observation WHERE source=? AND id=? AND context_key=?""",
                                 (source["id"], ref, source["context_version"] or "")).fetchone()
        if observation:
            body = json.loads(observation["body"])
            if body.get("used_transcript") and not include_speech:
                continue
            evidence = [row for row in body.get("evidence", []) if include_speech or row.get("kind") != "transcript"]
            if evidence and (text := observation_answer(body)):
                rows.append(dict(id=ref, video_id=source["id"], start=observation["start"], end=observation["end"],
                                 evidence=evidence, kind="ai_observation", answer=text,
                                 uncertainty=body.get("uncertainty", "")))
        elif include_speech:
            transcript = db.execute("SELECT id,start,end,track,text FROM transcript WHERE source=? AND id=?",
                                    (source["id"], ref)).fetchone()
            if transcript:
                rows.append(dict(id=ref, video_id=source["id"], start=transcript["start"], end=transcript["end"],
                                 kind="transcript", answer=transcript["text"],
                                 evidence=[dict(transcript) | {"kind": "transcript"}]))
    return rows


def indexed_results(store, source, response, include_speech):
    results = [item for item in response.get("findings", []) if item.get("evidence")]
    if results or response.get("verdict") == "insufficient":
        return results
    citations = response.get("citations") or []
    with store.connect() as db:
        resolved = citation_rows(db, source, citations, include_speech)
    if not resolved and response.get("cache_mode") == "indexed_observation":
        # Source-clock questions can return a directly cited frame packet.
        evidence = response.get("evidence") or []
        first = next((ref for ref in evidence if "time" in ref), None)
        if not first:
            return []
        observation = next((row for row in store.observations(source["id"])
                            if row["start"] <= first["time"] < row["end"]), None)
        if observation is None:
            return []
        resolved = [dict(id=observation["id"], video_id=source["id"], start=observation["start"], end=observation["end"],
                         kind="ai_observation", answer=observation_answer(observation["body"]), evidence=evidence)]
    return [row | {"citations": [row]} for row in resolved]


def visual_suggestions(store, source, response):
    suggestions = []
    with store.connect() as db:
        for interval in response.get("candidates", [])[:2]:
            frame = db.execute("""SELECT id,time FROM frame WHERE source=? AND time>=? AND time<?
                                  ORDER BY ABS(time-?),time LIMIT 1""",
                               (source["id"], interval["start"], interval["end"],
                                (interval["start"] + interval["end"]) // 2)).fetchone()
            if frame:
                suggestions.append(dict(id=frame["id"], kind="visual_suggestion",
                                        start=interval["start"], end=interval["end"],
                                        answer="Unverified visual suggestion",
                                        evidence=[dict(id=frame["id"], kind="frame", time=frame["time"],
                                                       image_url=f"/api/evidence/{frame['id']}")]))
    return suggestions


def coverage_notice(coverage):
    unsearched = [row for row in coverage if row.get("state") != "searched"]
    if not unsearched:
        return ""
    details = []
    for row in unsearched:
        state = row.get("state", "unknown")
        reason = row.get("reason")
        details.append(f"{row.get('filename') or row.get('video_id')} ({state}{': ' + reason if reason else ''})")
    return (f"Incomplete recording coverage: {len(unsearched)} of {len(coverage)} selected recordings were not "
            "searched: " + "; ".join(details) + ".")


def record_search_coverage(aggregate, result):
    """Accumulate explicit coverage from repeated search_project calls."""
    if not isinstance(result, dict):
        return
    rows = aggregate.setdefault("coverage", [])
    positions = {row.get("video_id"): index for index, row in enumerate(rows)}
    for row in result.get("coverage", []):
        if not isinstance(row, dict) or not row.get("video_id"):
            continue
        if row["video_id"] in positions:
            if rows[positions[row["video_id"]]].get("state") == "searched":
                rows[positions[row["video_id"]]] = row
        else:
            positions[row["video_id"]] = len(rows)
            rows.append(row)
    aggregate["searched_videos"] = sum(row.get("state") == "searched" for row in rows)
    aggregate["incomplete"] = any(row.get("state") != "searched" for row in rows)
    if aggregate["incomplete"]:
        notice = coverage_notice(rows)
        for detail in dict.fromkeys(row.get("detail") for row in rows
                                    if row.get("reason") == "scope" and row.get("detail")):
            if detail not in notice:
                notice += " " + detail
        aggregate["notice"] = notice
        aggregate["outcome"] = "partial"


def requested_recording_ordinal(query):
    ordinals = {RECORDING_ORDINALS[match.casefold()] for match in RECORDING_REFERENCE.findall(query)}
    if len(ordinals) == 1 and not RECORDING_COMPARISON.search(query):
        return next(iter(ordinals))
    return None


def strip_recording_reference(query):
    return " ".join(RECORDING_REFERENCE.sub(" ", query).split()) or query


def _query_terms(query):
    terms = question_topics(query)
    return terms or salient_words(query)


def _folded_sequence(text):
    sequence = []
    for token in tokens(text):
        folded = salient_words(token)
        if folded:
            sequence.append(min(folded, key=lambda word: (len(word), word)))
    return sequence


def _evidence_ids(item):
    return {ref.get("id") for ref in item.get("evidence", [])
            if isinstance(ref, dict) and ref.get("id")}


def _answer_text(item):
    return normalized_claim(str(item.get("answer") or item.get("text") or ""))


def evidence_score(item, query, terms, rank=None):
    """Comparable evidence score shared across recordings without raw similarity/BM25 values."""
    answer = str(item.get("answer") or item.get("text") or "")
    support = str(item.get("support_text") or "")
    if item.get("support_units"):
        support += " " + " ".join(str(unit.get("text") or "") for unit in item["support_units"]
                                  if isinstance(unit, dict))
    candidate_terms = salient_words(answer + " " + support)
    coverage = len(terms & candidate_terms) / len(terms) if terms else 0.0
    query_sequence = [word for word in _folded_sequence(query) if word in terms]
    answer_sequence = [word for word in _folded_sequence(answer + " " + support) if word in terms]
    phrase = 1.0 if len(query_sequence) >= 2 and any(
        answer_sequence[index:index + len(query_sequence)] == query_sequence
        for index in range(max(0, len(answer_sequence) - len(query_sequence) + 1))) else 0.0
    match = str(item.get("match") or "").casefold()
    match_weight = {"direct": 1.0, "related": 0.15}.get(match, 0.55)
    if item.get("lexical_candidate"):
        match_weight *= 0.75
    kind_weight = KIND_WEIGHTS.get(str(item.get("kind") or ""), 0.45)
    evidence_weight = min(1.0, len(_evidence_ids(item)) / 2)
    ranks = item.get("ranks") if isinstance(item.get("ranks"), dict) else {}
    rank_values = [value for value in ranks.values() if type(value) is int and value > 0]
    if rank_values:
        rank_weight = sum(1.0 / (1.0 + value) for value in rank_values) / len(rank_values)
    elif isinstance(rank, int) and rank >= 0:
        rank_weight = 1.0 / (1.0 + rank)
    else:
        rank_weight = 0.0
    return (4.0 * coverage + 0.8 * phrase + 1.1 * match_weight + 0.5 * kind_weight
            + 0.3 * evidence_weight + 0.5 * rank_weight)


def _duplicate_finding(first, second):
    if first.get("video_id") != second.get("video_id"):
        return False
    if not (first["start"] < second["end"] and second["start"] < first["end"]):
        return False
    if _evidence_ids(first) & _evidence_ids(second):
        return True
    if (first["start"] == second["start"] and first["end"] == second["end"]
            and _answer_text(first) == _answer_text(second)):
        return True
    if (first.get("kind") == "context") != (second.get("kind") == "context"):
        overlap = min(first["end"], second["end"]) - max(first["start"], second["start"])
        shorter = min(first["end"] - first["start"], second["end"] - second["start"])
        first_text, second_text = _answer_text(first), _answer_text(second)
        if shorter > 0 and overlap * 2 >= shorter and (
                first_text == second_text or first_text in second_text or second_text in first_text
                or len(salient_words(str(first.get("answer") or "")) &
                       salient_words(str(second.get("answer") or ""))) >= 2):
            return True
    return False


def _ranking_key(entry):
    item, score = entry
    return (-round(score, 9), 0 if item.get("kind") != "context" else 1,
            str(item.get("video_id") or ""), item.get("start", 0), item.get("end", 0), str(item.get("id") or ""))


def _search_member(entry, engine, query, include_speech, allow_visual_suggestions, deadline, cancelled):
    sid = entry["sid"]
    try:
        with engine.reading(sid), Budget(deadline, cancelled).use():
            screen = screen_matches(engine.store, sid, query)
            response = engine.ask(sid, query, persist=False, transcripts=include_speech,
                                  reason_over_text=False, cancelled=cancelled,
                                  suggest_visual=allow_visual_suggestions)
            found = screen + indexed_results(engine.store, entry["source"], response, include_speech)
            if not found and response.get("cache_mode") in {"indexed_context_limit", "context_limit"}:
                with engine.store.connect() as db:
                    found = [item for item in indexed_findings(db, entry["source"], query, include_speech)
                             if item.get("evidence")]
            nearby = visual_suggestions(engine.store, entry["source"], response) if not found else []
            if cancelled is not None and cancelled.is_set():
                raise QueryStopped("Query stopped before the recording search finished.")
        return "searched", None, None, found, nearby
    except QueryStopped:
        if cancelled is not None and cancelled.is_set():
            return ("deferred", "The query was cancelled before this recording finished searching.",
                    "cancelled", [], [])
        return ("deferred", "The recording search reached its time limit before finishing.",
                "deadline", [], [])
    except (OSError, RuntimeError, ValueError) as error:
        return "error", engine._message(error), None, [], []


def search_project(engine, project, scope, selected, query, include_speech, cancelled, *,
                   focus=None, allow_visual_suggestions=True, deadline=None, ordinal_applied=False):
    started = perf_counter()
    all_members = engine.projects.members(project, selected)
    deadline = min(deadline, started + engine.settings.query_seconds) if deadline else started + engine.settings.query_seconds
    ordinal = None if ordinal_applied else requested_recording_ordinal(query)
    invalid_ordinal = False
    if ordinal is not None:
        search_query = strip_recording_reference(query)
        if 1 <= ordinal <= len(all_members):
            members = [all_members[ordinal - 1]]
        else:
            members = all_members
            invalid_ordinal = True
    elif ordinal_applied and RECORDING_REFERENCE.search(query):
        search_query = strip_recording_reference(query)
        members = all_members
    else:
        search_query = query
        members = all_members

    contextual = (engine.project_knowledge.answer(project, search_query, include_speech, focus=focus)
                  if scope == "project" and not invalid_ordinal and not cancelled.is_set() else None)
    terms = set(tokens(search_query)) - STOP_WORDS
    collection_overview = bool(terms & {"collection", "project", "recordings", "videos"}) and terms <= COLLECTION_TERMS
    video_query = "What happened throughout this recording?" if collection_overview else search_query
    scoring_terms = _query_terms(search_query)

    coverage, entries, tasks = [], {}, []
    workers = max(1, min(int(getattr(engine.settings, "query_workers", 2)), max(1, len(members))))
    for order, member in enumerate(members):
        source_id = member["source"]
        with engine.reading(source_id):
            source = engine.store.view(source_id)
            metrics = source["coverage"]
            try:
                assert_original(source)
                playable = True
            except (OSError, ValueError):
                playable = False
            summary = dict(video_id=source_id, filename=Path(source["path"]).name,
                           duration_us=source["duration"], indexed_us=metrics["indexed_us"],
                           observed_us=metrics["observed_us"], transcript_segments=metrics["transcript_segments"],
                           playback=f"/api/sources/{source_id}/media", playback_available=playable)
        row = summary | {"state": "pending"}
        coverage.append(row)
        entry = dict(order=order, sid=source_id, source=source, summary=summary, row=row)
        entries[order] = entry
        if invalid_ordinal:
            row.update(state="not_searched", reason="scope",
                       detail="The requested recording is outside the selected scope.")
        elif cancelled.is_set():
            row.update(state="deferred", reason="cancelled",
                       detail="The query was cancelled before this recording was searched.")
        elif perf_counter() >= deadline:
            row.update(state="deferred", reason="deadline",
                       detail="The query deadline was reached before this recording was searched.")
        elif not (source["search_ready"] or metrics["observation_count"] or
                  include_speech and metrics["transcript_segments"]):
            row.update(state="not_indexed")
        else:
            tasks.append(entry)

    results = {}
    if tasks:
        if len(tasks) == 1:
            entry = tasks[0]
            results[entry["order"]] = _search_member(
                entry, engine, video_query, include_speech, allow_visual_suggestions, deadline, cancelled)
        else:
            waves = max(1, ceil(len(tasks) / workers))
            remaining = max(0.0, deadline - perf_counter())
            share = remaining / waves if remaining else 0.0

            def run(entry):
                call_deadline = min(deadline, perf_counter() + share)
                return _search_member(entry, engine, video_query, include_speech,
                                      allow_visual_suggestions, call_deadline, cancelled)

            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="project-search")
            try:
                futures = {pool.submit(run, entry): entry for entry in tasks}
                pending = set(futures)
                while pending:
                    remaining = deadline - perf_counter()
                    if cancelled.is_set() or remaining <= 0:
                        break
                    done, pending = wait(pending, timeout=min(0.1, remaining), return_when=FIRST_COMPLETED)
                    for future in done:
                        entry = futures[future]
                        try:
                            results[entry["order"]] = future.result()
                        except Exception as error:  # Defensive boundary around one recording.
                            results[entry["order"]] = ("error", engine._message(error), None, [], [])
                for future in pending:
                    entry = futures[future]
                    future.cancel()
                    reason = "cancelled" if cancelled.is_set() else "deadline"
                    detail = ("The query was cancelled before this recording finished searching."
                              if reason == "cancelled" else
                              "The recording search exceeded the query deadline before finishing.")
                    entry["row"].update(state="deferred", reason=reason, detail=detail)
                    results[entry["order"]] = ("deferred", detail, reason, [], [])
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

    native_items, nearby_by_order = [], {}
    for order in sorted(results):
        state, detail, reason, found, nearby = results[order]
        entry = entries[order]
        row = entry["row"]
        row["state"] = state
        if detail:
            row["detail"] = detail
        if reason:
            row["reason"] = reason
        if state == "searched":
            sid, summary = entry["sid"], entry["summary"]
            for rank, item in enumerate(found):
                native_items.append((item | {"video_id": sid, "coverage": summary}, rank))
            nearby_by_order[order] = nearby

    # A removed member is excluded even if it was present when the search began.
    current = {member["source"] for member in engine.projects.members(project)}
    native_items = [(item, rank) for item, rank in native_items if item["video_id"] in current]
    suggestions = [item | {"video_id": entries[order]["sid"], "coverage": entries[order]["summary"]}
                   for order in sorted(nearby_by_order)
                   if entries[order]["sid"] in current
                   for item in nearby_by_order[order]]
    scoped_coverage = [row for row in coverage if row["video_id"] in current]

    contextual_wrapped = []
    if contextual:
        by_video = {row["video_id"]: row for row in scoped_coverage}
        if contextual["intent"] == "overview" and len(scoped_coverage) < len(coverage):
            contextual["answer"] = "Project membership changed during this search. The remaining citations are shown."
        contextual["records"] = [item for item in contextual["records"] if item["video_id"] in by_video]
        contextual["relationships"] = [link for link in contextual["relationships"]
                                       if link["left"]["video_id"] in by_video and link["right"]["video_id"] in by_video]
        contextual_wrapped = [item | dict(kind="context", answer=item["text"], coverage=by_video[item["video_id"]])
                              for item in contextual["records"]]

    if len(members) == 1 and not contextual_wrapped:
        findings = [item for item, _ in native_items]
    else:
        native_scored = [(item, evidence_score(item, search_query, scoring_terms, rank))
                         for item, rank in native_items]
        knowledge_scored = [(item, evidence_score(item, search_query, scoring_terms, None))
                            for item in contextual_wrapped
                            if not any(_duplicate_finding(item, native)
                                       for native, _ in native_scored)]
        scored = native_scored + knowledge_scored
        scored.sort(key=_ranking_key)
        findings = []
        for item, _ in scored:
            if any(_duplicate_finding(item, selected_item) for selected_item in findings):
                continue
            findings.append(item)

    searched = sum(row["state"] == "searched" for row in scoped_coverage)
    incomplete = any(row["state"] != "searched" for row in scoped_coverage) or bool(contextual and contextual["partial"])
    notices = []
    if contextual and contextual.get("partial"):
        notices.append("Project knowledge coverage is still partial.")
    if coverage_note := coverage_notice(scoped_coverage):
        notices.append(coverage_note)
    if invalid_ordinal:
        notices.append("The requested recording is outside the selected scope.")
    result = dict(project_id=project, query=query, scope=scope, findings=findings[:32],
                  suggestions=suggestions[:12], coverage=scoped_coverage, searched_videos=searched,
                  incomplete=incomplete, truncated=len(findings) > 32 or len(suggestions) > 12,
                  project_context=contextual,
                  elapsed_seconds=round(perf_counter() - started, 3))
    if incomplete:
        result.update(notice=" ".join(dict.fromkeys(notices)), outcome="partial")
    return result
