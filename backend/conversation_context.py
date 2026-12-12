"""Select saved evidence according to the coverage and modality the question requires."""
import json
from pathlib import Path
import re

from .audio_index import speech_findings
from .grounded_evidence import episode_rows, observation_answer, salient_words
from .project_facts import REQUIREMENT


PHASES = ("Beginning", "Middle", "Ending")
PROGRESSION = re.compile(
    r"\b(?:from (?:the )?(?:beginning|start|opening) to (?:the )?(?:end|ending|finish)|"
    r"how (?:did|do|does) .{0,80}(?:evolve|change|progress) .{0,30}(?:over|across|throughout)|"
    r"(?:compare|contrast|difference) .{0,70}(?:beginning|opening|opens?|early|starts?)"
    r".{0,70}(?:ending|ends?|conclusion|concludes?|late|finish(?:es)?))\b", re.I)
BROAD = re.compile(
    r"\b(?:entire|whole|full)\s+(?:video|recording|session|footage|project)|"
    r"\b(?:give me an overview|what happened throughout|across (?:both|all)|"
    r"summari[sz]e (?:this|the|all|our)|walk me through (?:this|the) (?:video|recording|session)|"
    r"what(?:'s|s| is) (?:this|the|that) (?:video|recording|clip|session) about|"
    r"what (?:is (?:shown|demonstrated|covered)|does (?:this|the) (?:video|recording) (?:show|cover))"
    r"(?: in (?:this|the) (?:video|recording|clip))?)\b", re.I)
SPEECH = re.compile(
    r"\b(?:conversation\w*|discuss\w*|said|say|talk(?:ed|ing)?|spoken|warn\w*|motivat\w*|why)\b", re.I)
SIGNIFICANT = re.compile(r"\b(?:most important|mattered most|key|main|significant|biggest|pivotal)\b", re.I)
DECISION = re.compile(
    r"\b(?:decid\w*|agreed|plan\w*|we (?:will|can|should)|because|so that|in order to|need to)\b", re.I)


def saved_context(store, source, speech):
    sid, version = source["id"], source["context_version"]
    visual = store.overview(sid, version) or {}
    combined = (store.multimodal(sid, version) or {}) if speech else {}
    overview = combined if combined.get("overview") and combined.get("complete", True) else visual
    return overview, combined


def whole_records(store, source, speech):
    sid, version, duration = source["id"], source["context_version"], source["duration"]
    _, combined = saved_context(store, source, speech)
    with store.connect() as db:
        rows = list(episode_rows(db, source, combined.get("episodes", []), speech))
        for item in db.execute("""SELECT id,start,end,body FROM observation WHERE source=?
                                AND context_key=? ORDER BY start,id""", (sid, version or "")):
            body = json.loads(item["body"])
            if speech or not body.get("used_transcript"):
                rows.append(dict(item) | dict(video_id=sid, kind="ai_observation", answer=observation_answer(body),
                                             evidence=body.get("evidence", []), uncertainty=body.get("uncertainty", "")))
    return [row | {"phase": PHASES[min(2, ((row["start"] + row["end"]) * 3 // 2) // max(1, duration))]}
            for row in rows if row["answer"] and row["evidence"]]


def coverage_rows(rows, sources):
    priority = {"episode_activity": 4, "episode_events": 3, "episode_outcomes": 3,
                "episode_discussion": 2, "ai_observation": 1}
    groups = {}
    for row in rows:
        groups.setdefault((row["video_id"], row["phase"]), []).append(row)
    selected, supplements = [], []
    for sid in sources:
        for index, phase in enumerate(PHASES):
            group = groups.get((sid, phase), [])
            target = (sources[sid]["duration"] * index) // 2
            ranked = sorted(group, key=lambda r: (-priority.get(r["kind"], 0),
                                                 -r["start"] if phase == "Ending" else
                                                 abs((r["start"] + r["end"]) // 2 - target),
                                                 -min(3, len(r["evidence"])), r["id"]))
            if ranked:
                selected.append(ranked[0])
                extra = next((r for r in ranked[1:] if r["kind"] == "episode_discussion"), None)
                if not extra:
                    extra = next((r for r in ranked[1:] if r.get("episode_start") != ranked[0].get("episode_start")
                                  and r["kind"] != "ai_observation"), ranked[1] if len(ranked) > 1 else None)
                if extra:
                    supplements.append(extra)
    return selected, supplements


def coverage_reply(store, sources, rows, speech, progression):
    if not sources:
        return "There are no recordings in the requested scope.", []
    primary, extra = coverage_rows(rows, sources)
    paragraphs = []
    for sid, source in sources.items():
        overview, _ = saved_context(store, source, speech)
        if len(sources) > 1:
            paragraphs.append(Path(source["path"]).name)
        if not progression and overview.get("overview"):
            if overview.get("basis") == "visual":
                paragraphs.append("Visual overview")
            paragraphs.append(overview["overview"])
            if overview.get("uncertainty"):
                paragraphs.append("Uncertainty — " + overview["uncertainty"])
            continue
        for phase in PHASES:
            matching = [r for r in primary + extra if r["video_id"] == sid and r["phase"] == phase]
            paragraphs.append(phase + " — " + (" ".join(r["answer"].rstrip(".") + "." for r in matching)
                                               if matching else "The index has no playable evidence for this part."))
    return "\n".join(paragraphs), primary


def conversation_records(store, source, query, *, semantic_quota=0):
    sid, version = source["id"], source["context_version"]
    significant = bool(SIGNIFICANT.search(query))
    markers = {"conversation", "discussion", "spoke", "spoken", "said", "talk", "important", "significant",
               "pivotal", "main", "recording", "video", "biggest", "most", "why", "key"}
    terms = salient_words(query) - markers
    with store.connect() as db:
        bundle = store.multimodal(sid, version) or {}
        claims = [r for r in episode_rows(db, source, bundle.get("episodes", []), True)
                  if r["kind"] in {"episode_discussion", "episode_objectives"}
                  and any(ref["kind"] == "transcript" for ref in r["evidence"])]
        if significant:
            # Give stated decisions and requirements priority, and favor discussions whose subject
            # also appears in nearby recorded activities. This is an editorial judgment.
            linked = list(episode_rows(db, source, bundle.get("episodes", []), True))
            for segment in db.execute("SELECT id,start,end,track,text FROM transcript WHERE source=?", (sid,)):
                if DECISION.search(segment["text"]) and len(segment["text"].split()) >= 7:
                    claims.append(dict(segment) | dict(video_id=sid, kind="transcript", answer=segment["text"],
                                                       evidence=[dict(segment) | {"kind": "transcript"}]))
            for row in claims:
                text = row["answer"] + " " + row.get("support_text", "")
                topic = salient_words(row["answer"])
                connection = any(r["kind"] in {"episode_activity", "episode_events", "episode_outcomes"}
                                 and row["start"] < r["end"] <= row["end"] + 300_000_000
                                 and len(topic & salient_words(r["answer"])) >= 3 for r in linked)
                row["speech_score"] = (3 * bool(DECISION.search(text)) + 2 * bool(REQUIREMENT.search(text))
                                       + 3 * connection + 2 * (row["kind"] == "episode_discussion")
                                       + min(2, len(row["evidence"])))
            return sorted(claims, key=lambda r: (-r["speech_score"], r["start"], r["id"]))[:8]
        scored = []
        for row in claims:
            direct = terms & salient_words(row["answer"] + " " + row.get("support_text", ""))
            context = terms & salient_words(row.get("episode", ""))
            if direct or context:
                scored.append(row | {"speech_score": 3 * len(direct) + len(context)})
        scoped = sorted(scored, key=lambda row: (-row["speech_score"], row["start"]))[:6]
        return scoped + [r | {"video_id": sid} for r in speech_findings(
            db, sid, query, limit=5, semantic_quota=semantic_quota)]


def conversation_reply(rows, important):
    if not rows:
        return "The selected recordings have no indexed speech that answers this question.", []
    distinct, used = [], set()
    for row in sorted(rows, key=lambda r: -r.get("speech_score", 0)):
        ids = {ref["id"] for ref in row["evidence"]}
        if not used & ids:
            distinct.append(row)
            used.update(ids)
        if len(distinct) == 4:
            break
    intro = ("My pick is the first discussion below, based on its decisions, requirements, "
             "or links to later activity.\n" if important else "")
    return intro + "\n".join(r["answer"].rstrip(".") + "." for r in distinct), distinct


def original_dialogue(store, sources, rows, query, *, per_passage=None):
    """Retrieve the complete adjacent utterances around relevant speech evidence."""
    from .conversation_relevance import topics

    terms = topics(query)
    picked = {}
    seen = set()
    with store.connect() as db:
        for row in rows[:4]:
            sid = row["video_id"]
            refs = [ref for ref in row["evidence"] if ref["kind"] == "transcript"]
            if not refs:
                continue
            anchor = max(refs, key=lambda ref: (len(terms & topics(ref["text"])), -ref["start"]))
            center = (anchor["start"]+anchor["end"])//2
            if sid not in sources or any(sid==source and abs(center-at)<12_000_000 for source,at in picked):
                continue
            nearby = db.execute("""SELECT id,start,end,text,track FROM transcript WHERE source=?
                AND start>=? AND end<=? AND (? IS NULL OR track=?) ORDER BY start,end LIMIT 28""",
                (sid,max(0,center-14_000_000),min(sources[sid]["duration"],center+20_000_000),
                 anchor.get("track") if per_passage else None, anchor.get("track"))).fetchall()
            if per_passage is not None:
                nearby = sorted(sorted(nearby, key=lambda item: abs(
                    (item["start"]+item["end"])//2-center))[:per_passage], key=lambda item: item["start"])
            selected = []
            for item in nearby:
                norm=" ".join(item["text"].lower().split())
                if len(norm)<14 or (sid,norm) in seen:
                    continue
                seen.add((sid,norm))
                selected.append(dict(item) | dict(video_id=sid,kind="transcript",answer=item["text"],
                    evidence=[dict(item) | {"kind":"transcript"}],
                    speech_score=len(terms & topics(item["text"])),
                    semantic_speech_candidate=row.get("match") == "related"))
            picked[sid,center] = selected
    return [row for selected in picked.values() for row in selected][:24]
