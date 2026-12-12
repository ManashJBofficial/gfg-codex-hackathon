"""Local query fan-out restricted to an explicit project membership snapshot."""
import json
from pathlib import Path
from time import perf_counter

from .indexed_lookup import indexed_findings
from .grounded_evidence import observation_answer
from .media import assert_original
from .retrieval import STOP_WORDS, tokens
from .screen_text import screen_matches


COLLECTION_TERMS = set(
    "across all collection compare comparing differences different each entire footage happened "
    "happens how overview project recordings recording similar similarities summarize summary "
    "them these this throughout videos video what whole".split()
)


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
                rows.append(dict(id=ref, start=observation["start"], end=observation["end"], evidence=evidence,
                                 kind="ai_observation", answer=text, uncertainty=body.get("uncertainty", "")))
        elif include_speech:
            transcript = db.execute("SELECT id,start,end,track,text FROM transcript WHERE source=? AND id=?",
                                    (source["id"], ref)).fetchone()
            if transcript:
                rows.append(dict(id=ref, start=transcript["start"], end=transcript["end"],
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
        resolved = [dict(id=observation["id"], start=observation["start"], end=observation["end"],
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


def search_project(engine, project, scope, selected, query, include_speech, cancelled, *,
                   focus=None, allow_visual_suggestions=True, deadline=None):
    started = perf_counter()
    members = engine.projects.members(project, selected)
    contextual = (engine.project_knowledge.answer(project, query, include_speech, focus=focus)
                  if scope == "project" and not cancelled.is_set() else None)
    hits, suggestions, coverage = [], [], []
    deadline = min(deadline, started + engine.settings.query_seconds) if deadline else started + engine.settings.query_seconds
    terms = set(tokens(query)) - STOP_WORDS
    collection_overview = bool(terms & {"collection", "project", "recordings", "videos"}) and terms <= COLLECTION_TERMS
    video_query = "What happened throughout this recording?" if collection_overview else query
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
            if cancelled.is_set() or perf_counter() >= deadline:
                row["state"] = "deferred"
                continue
            if not (source["search_ready"] or metrics["observation_count"] or
                    include_speech and metrics["transcript_segments"]):
                row["state"] = "not_indexed"
                continue
            try:
                screen = screen_matches(engine.store, source_id, video_query)
                response = engine.ask(source_id, video_query, persist=False, transcripts=include_speech,
                                      reason_over_text=False, cancelled=cancelled,
                                      suggest_visual=allow_visual_suggestions)
                found = screen + indexed_results(
                    engine.store, source, response, include_speech)
                if not found and response.get("cache_mode") in {"indexed_context_limit", "context_limit"}:
                    with engine.store.connect() as db:
                        found = [item for item in indexed_findings(db, source, query, include_speech)
                                 if item.get("evidence")]
                nearby = visual_suggestions(engine.store, source, response) if not found else []
            except (OSError, RuntimeError, ValueError) as error:
                row.update(state="error", detail=engine._message(error))
                continue
            row["state"] = "searched"
            for rank, result in enumerate(found):
                priority = {"direct": 0, "related": 2}.get(result.get("match"), 1)
                hits.append(((priority, rank, order), result | {"video_id": source_id, "coverage": summary}))
            suggestions.extend(result | {"video_id": source_id, "coverage": summary} for result in nearby)

    # A removed member is excluded even if it was present when the search began.
    current = {member["source"] for member in engine.projects.members(project)}
    findings = [item for _, item in sorted(hits, key=lambda entry: entry[0]) if item["video_id"] in current]
    suggestions = [item for item in suggestions if item["video_id"] in current]
    scoped_coverage = [row for row in coverage if row["video_id"] in current]
    if contextual:
        by_video = {row["video_id"]: row for row in scoped_coverage}
        if contextual["intent"] == "overview" and len(scoped_coverage) < len(coverage):
            contextual["answer"] = "Project membership changed during this search. The remaining citations are shown."
        contextual["records"] = [item for item in contextual["records"] if item["video_id"] in by_video]
        contextual["relationships"] = [link for link in contextual["relationships"]
                                       if link["left"]["video_id"] in by_video and link["right"]["video_id"] in by_video]
        supported = [item | dict(kind="context", answer=item["text"], coverage=by_video[item["video_id"]])
                     for item in contextual["records"]]
        findings = supported or findings
    searched = sum(row["state"] == "searched" for row in scoped_coverage)
    incomplete = any(row["state"] != "searched" for row in scoped_coverage)
    return dict(project_id=project, query=query, scope=scope, findings=findings[:32],
                suggestions=suggestions[:12], coverage=scoped_coverage, searched_videos=searched,
                incomplete=incomplete or bool(contextual and contextual["partial"]),
                truncated=len(findings) > 32 or len(suggestions) > 12,
                project_context=contextual,
                elapsed_seconds=round(perf_counter() - started, 3))
