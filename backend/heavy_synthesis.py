from copy import deepcopy
from pathlib import Path

from .config import encode
from .grounded_evidence import episode_rows, salient_words
from .reasoner import array_of, object_schema, short_text


EPISODE_PRIORITY = {
    "episode_activity": 0, "episode_events": 1, "episode_outcomes": 2,
    "episode_discussion": 3, "episode_objectives": 4,
}
SUB_SCHEMA = object_schema(dict(
    summary=short_text(1400),
    highlights=array_of(object_schema(dict(text=short_text(500), refs=array_of(short_text(16), 4))), 6),
    uncertainty=short_text(300),
))


def _clip(text, limit):
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    cut = value[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") or value[:limit]


def _row_identity(row):
    from .conversation_knowledge import row_identity
    return row_identity(row)


def _chapter_rows(overview, sid):
    rows = []
    for chapter in overview.get("chapters", [])[:8]:
        if not isinstance(chapter, dict):
            continue
        for ref in chapter.get("highlights", [])[:1]:
            if not isinstance(ref, dict) or not ref.get("evidence"):
                continue
            start, end = ref.get("start"), ref.get("end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            answer = _clip(" ".join(filter(None, (
                chapter.get("description") or chapter.get("title") or "",
                ref.get("description") or ""))), 600)
            if not answer:
                continue
            rows.append(dict(id=ref.get("id") or f"{sid}-chapter-{len(rows)}", video_id=sid,
                             start=start, end=end, kind="overview_chapter", answer=answer,
                             evidence=ref["evidence"]))
            break
    return rows


def _trim_content(content, max_bytes):
    while len(encode(content).encode("utf-8")) > max_bytes:
        progress = False
        episodes = content.get("episodes")
        if isinstance(episodes, list) and episodes:
            if len(episodes) > 1:
                content["episodes"] = episodes[:-1]
                progress = True
            elif episodes[0].get("items"):
                episodes[0]["items"] = episodes[0]["items"][:-1]
                progress = True
            else:
                content["episodes"] = []
                progress = True
            if progress:
                continue
        chapters = content.get("chapters")
        if isinstance(chapters, list) and chapters:
            if len(chapters) > 1:
                content["chapters"] = chapters[:-1]
            else:
                content["chapters"] = []
            continue
        activities = content.get("activities")
        if isinstance(activities, list) and activities:
            content["activities"] = activities[:-1]
            continue
        uncertainties = content.get("uncertainties")
        if isinstance(uncertainties, list) and uncertainties:
            content["uncertainties"] = uncertainties[:-1]
            continue
        overview = content.get("overview", "")
        if len(overview) > 80:
            content["overview"] = _clip(overview, max(80, len(overview) // 2))
            continue
        title = content.get("title", "")
        if len(title) > 24:
            content["title"] = _clip(title, max(24, len(title) // 2))
            continue
        break
    return content


def build_recording_digest(store, source, speech, query, max_bytes=12000):
    sid = source["id"]
    version = source.get("context_version") or ""
    visual = store.overview(sid, version) or {}
    combined = (store.multimodal(sid, version) or {}) if speech else {}
    overview = dict(visual)
    if not overview and combined.get("overview"):
        overview = {key: combined.get(key) for key in
                    ("title", "overview", "activities", "chapters", "uncertainties") if key in combined}
    elif combined.get("overview") and combined.get("complete", True):
        overview["overview"] = combined["overview"]
        if combined.get("uncertainty"):
            overview["uncertainty"] = combined["uncertainty"]
    episodes_source = combined.get("episodes", []) if speech else []
    with store.connect() as db:
        episodes = list(episode_rows(db, source, episodes_source, speech))
    terms = salient_words(query)
    ranked = sorted(episodes, key=lambda row: (
        -(len(terms & salient_words(row.get("answer", ""))) * 2
          + (6 - EPISODE_PRIORITY.get(row.get("kind"), 9))),
        row.get("start", 0), row.get("kind", ""), row.get("id", "")))
    selected_rows = []
    seen = set()
    for row in ranked:
        identity = _row_identity(row)
        if identity in seen:
            continue
        seen.add(identity)
        selected_rows.append(row)
        if len(selected_rows) >= 12:
            break
    chapter_rows = _chapter_rows(overview, sid)
    if not selected_rows:
        selected_rows.extend(chapter_rows[:8])
    for row in chapter_rows:
        if len(selected_rows) >= 14:
            break
        identity = _row_identity(row)
        if identity not in seen:
            seen.add(identity)
            selected_rows.append(row)
    content = {
        "filename": Path(source["path"]).name,
        "title": _clip(overview.get("title", ""), 120),
        "overview": _clip(overview.get("overview", ""), 1000),
        "activities": [_clip(item, 130) for item in overview.get("activities", [])[:5]],
        "chapters": [{
            "title": _clip(chapter.get("title", ""), 90),
            "start_s": round(chapter.get("start", 0) / 1_000_000, 1),
            "end_s": round(chapter.get("end", 0) / 1_000_000, 1),
            "description": _clip(chapter.get("description", ""), 240),
        } for chapter in overview.get("chapters", [])[:6] if isinstance(chapter, dict)],
        "uncertainties": [_clip(item, 160) for item in overview.get("uncertainties", [])[:3]],
        "episodes": [],
    }
    grouped = {}
    for row in selected_rows:
        if "episode_start" not in row:
            continue
        key = (row.get("episode_start"), row.get("episode_end"))
        entry = grouped.setdefault(key, {"title": _clip(row.get("episode", ""), 100),
                                         "start_s": round(row.get("episode_start", 0) / 1_000_000, 1),
                                         "end_s": round(row.get("episode_end", row.get("end", 0)) / 1_000_000, 1),
                                         "items": []})
        text = _clip(row.get("answer", ""), 260)
        if text and text not in entry["items"]:
            entry["items"].append(text)
    content["episodes"] = [dict(value, items=value["items"][:3])
                           for value in grouped.values() if value["items"]][:8]
    if not content["episodes"]:
        content["episodes"] = [{"title": _clip(row.get("answer", ""), 100),
                                "start_s": round(row.get("start", 0) / 1_000_000, 1),
                                "end_s": round(row.get("end", 0) / 1_000_000, 1),
                                "items": [_clip(row.get("answer", ""), 260)]}
                               for row in selected_rows[:5]]
    _trim_content(content, max_bytes)
    return {"source_id": sid, "filename": Path(source["path"]).name,
            "content": content, "rows": selected_rows,
            "bytes": len(encode(content).encode("utf-8"))}


def build_recording_digests(store, sources, speech, query, max_bytes_per_recording=12000):
    digests = [build_recording_digest(store, source, speech, query, max_bytes_per_recording)
               for source in sources.values()]
    combined = len(encode([digest["content"] for digest in digests]).encode("utf-8"))
    return digests, combined


def combine_digest_rows(digests):
    rows, seen = [], set()
    for digest in digests:
        for row in digest.get("rows", []):
            identity = _row_identity(row)
            if identity not in seen:
                seen.add(identity)
                rows.append(row)
    return rows


def sub_synthesis_prompt(digest, max_bytes=None):
    instruction = (
        "Summarize one recording from the supplied bounded digest and indexed evidence. "
        "Use only the supplied text as evidence and do not infer off-screen events. "
        "Return JSON with summary under 1400 characters, up to six highlights each with text under "
        "500 characters and refs chosen only from the supplied R identifiers, and uncertainty under "
        "300 characters. Recording digest: "
    )
    evidence_label = " Evidence: "
    content = deepcopy(digest.get("content", {}))
    rows = list(digest.get("rows", []))[:14]
    if max_bytes:
        overhead = len(instruction.encode("utf-8")) + len(evidence_label.encode("utf-8")) + 512
        content_budget = max(256, max_bytes - overhead - 2048)
        if len(encode(content).encode("utf-8")) > content_budget:
            _trim_content(content, content_budget)
    aliases = {}
    evidence = {}
    used = len(instruction.encode("utf-8")) + len(encode(content).encode("utf-8")) + len(evidence_label.encode("utf-8")) + 2
    for row in rows:
        alias = f"R{len(aliases) + 1}"
        record = {
            "start_s": round(row.get("start", 0) / 1_000_000, 1),
            "end_s": round(row.get("end", 0) / 1_000_000, 1),
            "kind": row.get("kind", ""),
            "text": _clip(row.get("answer", ""), 420),
        }
        entry_size = len(encode({alias: record}).encode("utf-8")) + (2 if evidence else 0)
        if max_bytes and evidence and used + entry_size > max_bytes:
            break
        aliases[alias] = row
        evidence[alias] = record
        used += entry_size
        if max_bytes and used > max_bytes:
            break
    prompt = instruction + encode(content) + evidence_label + encode(evidence)
    if max_bytes and len(prompt.encode("utf-8")) > max_bytes:
        while aliases and len(prompt.encode("utf-8")) > max_bytes:
            key = f"R{len(aliases)}"
            aliases.pop(key)
            evidence.pop(key)
            prompt = instruction + encode(content) + evidence_label + encode(evidence)
        while len(prompt.encode("utf-8")) > max_bytes and len(encode(content).encode("utf-8")) > 128:
            current_size = len(encode(content).encode("utf-8"))
            _trim_content(content, max(128, current_size - max(128, len(prompt.encode("utf-8")) - max_bytes)))
            prompt = instruction + encode(content) + evidence_label + encode(evidence)
    return prompt, aliases


def rows_from_sub_synthesis(digest, result, aliases):
    rows = []
    all_rows = [row for row in aliases.values() if row.get("video_id")]
    if not all_rows:
        return rows
    source_id = digest.get("source_id") or all_rows[0]["video_id"]
    all_evidence = list({ref["id"]: ref for row in all_rows for ref in row.get("evidence", [])}.values())
    if isinstance(result, dict) and result.get("summary"):
        start = min(row.get("start", 0) for row in all_rows)
        end = max(row.get("end", 0) for row in all_rows)
        rows.append(dict(id=f"{source_id}-heavy-summary", video_id=source_id, start=start, end=end,
                         kind="heavy_recording_summary", answer=_clip(result["summary"], 1400),
                         evidence=all_evidence, uncertainty=_clip(result.get("uncertainty", ""), 300)))
        highlights = result.get("highlights", [])
        for index, highlight in enumerate(highlights if isinstance(highlights, list) else [], 1):
            if not isinstance(highlight, dict) or not highlight.get("text"):
                continue
            cited = []
            for ref in highlight.get("refs", []) if isinstance(highlight.get("refs"), list) else []:
                row = aliases.get(ref)
                if row is not None and row.get("video_id") and row not in cited:
                    cited.append(row)
            if not cited:
                continue
            evidence = list({ref["id"]: ref for row in cited for ref in row.get("evidence", [])}.values())
            if not evidence:
                continue
            start = min(row.get("start", 0) for row in cited)
            end = max(row.get("end", 0) for row in cited)
            rows.append(dict(id=f"{source_id}-heavy-highlight-{index}", video_id=source_id,
                             start=start, end=end, kind="heavy_synthesis_highlight",
                             answer=_clip(highlight["text"], 500), evidence=evidence))
    return rows


def deterministic_rows(digests):
    rows = []
    for digest in digests:
        source_rows = digest.get("rows", [])
        if not source_rows:
            continue
        content = digest.get("content", {})
        source_id = digest.get("source_id") or source_rows[0].get("video_id")
        parts = [content.get("title", ""), content.get("overview", "")]
        parts.extend(content.get("activities", [])[:3])
        for episode in content.get("episodes", [])[:3]:
            parts.append(episode.get("title", ""))
            parts.extend(episode.get("items", [])[:1])
        summary = _clip(" ".join(item for item in parts if item), 1400)
        if not summary:
            continue
        evidence = list({ref["id"]: ref for row in source_rows[:6]
                         for ref in row.get("evidence", [])}.values())
        if not evidence:
            continue
        uncertainty = _clip(" ".join(content.get("uncertainties", [])[:2]), 300)
        rows.append(dict(id=f"{source_id}-deterministic-summary", video_id=source_id,
                         start=min(row.get("start", 0) for row in source_rows[:6]),
                         end=max(row.get("end", 0) for row in source_rows[:6]),
                         kind="heavy_recording_summary", answer=summary, evidence=evidence,
                         uncertainty=uncertainty))
        for index, row in enumerate(source_rows[:2], 1):
            if not row.get("evidence"):
                continue
            rows.append(row | {"id": f"{row.get('id', source_id)}-deterministic-{index}",
                               "kind": row.get("kind", "episode_activity")})
    return rows
