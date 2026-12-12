"""Editorial suggestions attributed to existing project records."""
import json
import re

from .evidence import evidence_record
from .grounded_evidence import episode_rows, observation_answer, salient_words
from .project_facts import IDENTIFIER
from .project_knowledge import section
from .source_units import utterance_units, visual_units


CHANGE = re.compile(r"\b(?:discover\w*|reveal\w*|surpris\w*|unexpected\w*|emerg\w*|break\w*|collaps\w*|activat\w*|transform\w*)\b", re.I)
CONFLICT = re.compile(r"\b(?:fight\w*|combat|attack\w*|ambush\w*|escap\w*|defeat\w*|fall\w*|fell|died|death|rescu\w*|danger|crash\w*)\b", re.I)
ROUTINE = re.compile(r"\b(?:menu|inventory|cursor|interface|map view|settings|toolbar|interface)\b", re.I)
REACTION = re.compile(r"\b(?:wow|unbelievable|surprised|frightened|laughing|cheering|did not expect)\b", re.I)
DEATH = re.compile(r"\b(?:die[ds]|death|respawn\w*|defeat screen)\b", re.I)
REQUEST_TEXT = re.compile(r"^\s*(?:show|find|locate|list|tell me|give me|when|where|what)\b", re.I)
FRAME_LOCATOR = re.compile(r"\bF\d{2,}\b", re.I)
AT_SECONDS = re.compile(r"\bat (\d{1,9}(?:\.\d{1,9})?)\s*(?:s|sec|seconds)\b", re.I)
SHORT_MAX_US = 75_000_000
VALUE = {"verified_event": 5, "episode_outcomes": 4, "episode_events": 3, "episode_activity": 1,
         "episode_discussion": 0, "transcript": 0, "ai_observation": 0, "source_utterances": 4,
         "visual_change_candidate": -2}


def saved_event_rows(db, sid, include_speech):
    for row in db.execute("SELECT id,start,end,body FROM event WHERE source=? ORDER BY start,id", (sid,)):
        body = json.loads(row["body"])
        evidence = body.get("evidence", [])
        if body.get("verdict") != "supported" or (not include_speech and (
                body.get("used_transcript") or body.get("basis") == "speech"
                or any(ref.get("kind") in {"speech", "transcript"} for ref in evidence))):
            continue
        answer = body.get("answer", "")
        if (not answer or REQUEST_TEXT.search(answer) or any(
                not row["start"] <= round(float(at) * 1_000_000) < row["end"] for at in AT_SECONDS.findall(answer))):
            continue
        yield dict(id=row["id"], start=row["start"], end=row["end"], video_id=sid,
                   answer=answer, evidence=evidence, kind="verified_event")


def discovery_pool(store, sources, include_speech):
    rows = []
    with store.connect() as db:
        for source in sources:
            sid, version = source["id"], source["context_version"]
            if include_speech:
                bundle = store.multimodal(sid, version) or {}
                rows.extend(row for row in episode_rows(db, source, bundle.get("episodes", []), include_speech)
                            if row["kind"] != "episode_objectives")
            observations=[]
            for row in db.execute("SELECT id,start,end,body FROM observation WHERE source=? AND context_key=?",
                                  (sid, version or "")):
                body = json.loads(row["body"])
                if not include_speech and body.get("used_transcript"):
                    continue
                text = observation_answer(body)
                if text:
                    observations.append(dict(id=row["id"], start=row["start"], end=row["end"], video_id=sid,
                                     answer=text, evidence=body.get("evidence", []), kind="ai_observation",
                                     context=" ".join(body.get("state_changes", []) + body.get("events", []))))
            rows.extend(observations)
            rows.extend(visual_units(db,source,observations))
            rows.extend(saved_event_rows(db, sid, include_speech))
            if include_speech:
                rows.extend(utterance_units(db,sid))
                for row in db.execute("SELECT id,start,end,text,track FROM transcript WHERE source=?", (sid,)):
                    if REACTION.search(row["text"]):
                        rows.append(dict(id=row["id"], start=row["start"], end=row["end"], video_id=sid,
                                         answer=row["text"], evidence=[dict(row) | {"kind": "transcript"}],
                                         kind="transcript"))
        for row in rows:
            row["evidence"] = [resolved for item in row["evidence"][:9 if row["kind"]=="source_utterances" else 6]
                               if (resolved := evidence_record(db, row["video_id"], item.get("id"),
                                                               kind=item.get("kind")))
                               and (include_speech or resolved["kind"] != "transcript")
                               and ((row["start"] <= resolved["time"] < row["end"]) if resolved["kind"] == "frame"
                                    else row["start"] <= resolved["start"] < resolved["end"] <= row["end"])]
    return [row for row in rows if row["evidence"]]


def rank_shortlist(pool, durations, limit, query="", *, events=False):
    from .conversation_relevance import question_topics

    terms = question_topics(query, prefer_subjects=True) - set(
        "interesting moments clip editorial short stories ideas highlights pick example useful good snippets".split())
    explicit_topic = bool(terms and re.search(r"\b(?:about|regarding|concerning)\b",query,re.I))
    distinct = {}
    for row in pool:
        if not row["evidence"]:
            continue
        text = row["answer"] + " " + row.get("context", "")
        overlap = terms & salient_words(text)
        if explicit_topic and not overlap:
            continue
        if row.get("source_beats") and overlap:
            facts = [ref for ref in row["evidence"] if ref["kind"]=="transcript"]
            anchor = max(facts,key=lambda ref:len(overlap & salient_words(ref["text"])),default=None)
            if anchor and overlap & salient_words(anchor["text"]):
                row = row | {"source_beats":[beat if beat["role"]!="central_excerpt" else
                        {k:anchor[k] for k in ("id","text","start","end")} | {"role":"central_excerpt"}
                        for beat in row["source_beats"]]}
        conflict, change = bool(CONFLICT.search(text)), bool(CHANGE.search(text))
        reaction = (row["kind"] in {"transcript", "episode_discussion"} and bool(REACTION.search(text)))
        frame_locator = FRAME_LOCATOR.search(row["answer"])
        if frame_locator and row["kind"] == "verified_event" and not (conflict or change):
            continue
        if row["kind"] == "verified_event" and any(
            not row["start"] <= round(float(at) * 1_000_000) < row["end"]
            for at in AT_SECONDS.findall(row["answer"])
        ):
            continue
        span = row["end"] - row["start"]
        requires_selection = not events and span > SHORT_MAX_US
        score = (VALUE.get(row["kind"], 0) + 5*conflict + 4*change + 3*reaction
                 + min(2, len({ref["kind"] for ref in row["evidence"]}))
                 - 4*bool(ROUTINE.search(text) and not (conflict or change)) - 7*requires_selection)
        if terms:
            score += 18*len(overlap)/len(terms)
        if events:
            score += 4*(row["kind"] in {"episode_outcomes", "episode_events", "episode_objectives"})
        title = re.split(r"(?<=[.!?])\s+|;\s+|\n", row["answer"].strip(), maxsplit=1)[0].rstrip(".")
        if frame_locator:
            title = re.split(r"\s+(?:in|at|on) (?:the )?F\d{2,}\b", title, maxsplit=1, flags=re.I)[0]
        if len(title) > 115:
            title = title[:114].rsplit(" ", 1)[0] + "…"
        if reaction:
            why, angle = ("The cited speech gives this moment a human point of view.",
                          "Consider opening with the recorded reaction and then showing its context.")
        elif conflict:
            why, angle = ("A conflict or setback gives the clip a clear turning point.",
                          "Consider starting just before the encounter and ending on the last supported change.")
        elif change:
            why, angle = ("The action has a distinct before and after that can carry a short clip.",
                          "Consider saving the recorded reveal or change for the end.")
        elif row["kind"] == "episode_discussion":
            why, angle = ("The recorded discussion could give viewers context for what the participants are doing.",
                          "Consider using one self-contained exchange as the opening.")
        else:
            why, angle = ("This may work as a short example of the activity in the cited interval.",
                          "Consider a brief setup followed by the clearest supported action.")
        if requires_selection:
            angle += " This is a source interval. A shorter cut still needs to be selected."
        row = row | {"editorial": True, "why": why, "angle": angle, "title": title,
                     "score": score, "terms": salient_words(row["answer"]), "death": bool(DEATH.search(text)),
                     "requires_selection": requires_selection}
        key = (row["video_id"], row["start"], row["end"], row["answer"].casefold())
        if key not in distinct or distinct[key]["score"] < score:
            distinct[key] = row
    candidates = list(distinct.values())
    selected = []
    while candidates and len(selected) < limit:
        def similarity(row, other):
            shared = len(row["terms"] & other["terms"]) / max(1, len(row["terms"] | other["terms"]))
            overlap = (row["video_id"] == other["video_id"]
                       and max(row["start"], other["start"]) < min(row["end"], other["end"]))
            return shared, overlap

        def diversity(row):
            penalties = []
            for other in selected:
                shared, overlap = similarity(row, other)
                nearby = row["video_id"] == other["video_id"] and abs(row["start"] - other["start"]) < min(
                    120_000_000, durations[row["video_id"]] // 12)
                penalties.append(8*shared + 3*nearby + 4*overlap)
            return row["score"] - max(penalties, default=0), row["score"], row["id"]
        row = max(candidates, key=diversity)
        candidates.remove(row)
        selected.append(row)
        remaining = []
        for candidate in candidates:
            shared, overlap = similarity(row, candidate)
            if not (shared >= 0.7 or (overlap and shared >= 0.3) or (row["death"] and candidate["death"])):
                remaining.append(candidate)
        candidates = remaining
    return [{k: v for k, v in row.items() if k not in {"terms", "death"}} for row in selected], len(distinct)


def distribution(rows, durations):
    counts = {}
    for row in rows:
        sid = row["video_id"]
        buckets = counts.setdefault(sid, [0, 0, 0])
        buckets[min(2, row["start"] * 3 // max(1, durations[sid]))] += 1
    return counts


def discovery(engine, project, include_speech, limit):
    projection = engine.project_knowledge.refresh(project, include_speech=include_speech)
    with engine.store.connect() as db:
        topics = section(db, project, ["topic", "objective", "requirement"], include_speech,
                         limit=limit, speech_only=True) if include_speech else []
    sources = [engine.store.source(row["source"]) for row in engine.projects.members(project)]
    durations = {source["id"]: source["duration"] for source in sources}
    pool = discovery_pool(engine.store, sources, include_speech)
    ranked, considered = rank_shortlist(pool, durations, limit)
    moments = [row | {"text": row["answer"]} for row in ranked]
    important = [item for item in topics if item["origin"] in
                 {"episode_speech", "transcript"} and len(item["text"].split()) >= 4][:limit]
    ordered = [link for link in projection["relationships"] if link["chronology"]["order"] == "before"
               and link["kind"] == "fulfillment" and link["state"] == "supported"][:limit]
    sequences = [dict(kind="editorial_candidate", title="Plan and later outcome",
                      why="The cited discussion establishes an intention and the later visual evidence shows the result.",
                      citations=[link["left"], link["right"]], relationship=link["kind"]) for link in ordered]
    if len(sequences) < limit:
        for item in moments:
            later = min((other for other in moments if other["video_id"] == item["video_id"]
                         and item["end"] <= other["start"] and other["text"] != item["text"]),
                        key=lambda other: other["start"], default=None)
            if later:
                sequences.append(dict(kind="editorial_candidate", title="Two moments in source order",
                                      why="The source clock places these two separately cited moments in order.",
                                      citations=[item, later], relationship="source_timestamps"))
            if len(sequences) == limit:
                break
    short_form = [dict(kind="editorial_candidate", title=item["title"],
                       why=item["why"], angle=item["angle"],
                       citations=[item]) for item in moments[:limit]]
    questions = []
    for link in ordered:
        plan, outcome = link["left"], link["right"]
        identifier = IDENTIFIER.search(plan["text"])
        subject = " for " + identifier[0] if identifier else ""
        questions.append(dict(question=f"What was planned{subject}, and what outcome is visible?",
                              answer=plan["text"] + " " + outcome["text"], citations=[plan, outcome]))
    for item in moments[:max(0, limit-len(questions))]:
        identifier = IDENTIFIER.search(item["text"])
        question = f"What happens to {identifier[0]} in this interval?" if identifier else "What happens in this cited moment?"
        questions.append(dict(question=question, answer=item["text"], citations=[item]))
    return dict(version=projection["version"], partial=projection["partial"],
                significant=[dict(record=item, why="The index preserves this action or change with source evidence.")
                             for item in moments],
                short_form=short_form, narrative_sequences=sequences,
                ranking=dict(considered=considered, pool_distribution=distribution(pool, durations),
                             selected_distribution=distribution(ranked, durations)),
                recurring=projection["recurring"][:limit], important_conversations=[
                    dict(record=item, why="This speech excerpt directly supports an indexed topic or stated objective.")
                    for item in important],
                related_events=projection["relationships"][:limit], suggested_questions=questions)


# Use diversity as a candidate-ordering preference, not as proof of relevance.
def diversify_discovery_rows(rows, durations, query):
    if not re.search(r"\b(?:different|various|separate)\s+(?:parts|sections|regions|portions)\b|"
                     r"\b(?:across|throughout)\s+(?:the\s+)?(?:whole|entire|both|all)\b", query, re.I):
        return rows
    lanes = {}
    for row in rows:
        sid = row["video_id"]
        bucket = min(2, row["start"] * 3 // max(1, durations[sid]))
        lanes.setdefault((sid, bucket), []).append(row)
    # Each lane retains its original ranking. Weak candidates can still be rejected.
    return [lane[i] for i in range(max(map(len, lanes.values()), default=0))
            for lane in lanes.values() if i < len(lane)]
