"""Select saved evidence according to the coverage and modality the question requires."""
import json
from collections import Counter
from math import log1p, sqrt
from pathlib import Path
import re
from textwrap import shorten

from .audio_index import speech_findings
from .config import US
from .conversation_relevance import REQUEST_META
from .grounded_evidence import episode_rows, observation_answer, salient_words
from .media import ANCHOR
from .project_facts import REQUIREMENT
from .source_units import utterance_units
from .telemetry import progress


PHASES = ("Beginning", "Middle", "Ending")
PROGRESSION = re.compile(
    r"\b(?:from\s+(?:(?:the|its|their)\s+)?(?:beginning|start|opening)\b.{0,60}?"
    r"\bto\s+(?:(?:the|its|their)\s+)?(?:end|ending|finish)\b|"
    r"how (?:did|do|does) .{0,80}(?:evolve|change|progress) .{0,30}(?:over|across|throughout)|"
    r"(?:compare|contrast|difference) .{0,70}(?:beginning|opening|opens?|early|starts?)"
    r".{0,70}(?:ending|ends?|conclusion|concludes?|late|finish(?:es)?))\b", re.I)
BOUNDARY_PAIR = re.compile(
    r"\b(?:from\s+)?(?:the\s+)?(?:beginning|start|opening)"
    r"(?:\s+of\s+(?:the|this)\s+(?:recording|video|footage|session))?"
    r"[\s-]+(?:(?:all the way|up)\s+)?(?:to|through|until)[\s-]+"
    r"(?:the\s+)?(?:end|ending|finish|close)\b", re.I)
RECORDING_NOUN = re.compile(r"\b(?:recordings?|videos?|footage|sessions?)\b", re.I)
WHOLE_RECORDING = re.compile(r"\b(?:entire|whole|full)\s+(?:recording|video|footage|session)\b", re.I)
EDIT_SELECTION = re.compile(r"\b(?:suggest|recommend|choose|pick|edit|create)\b.{0,50}"
                            r"\b(?:clips?|cuts?|shorts?|montage|highlights?|recap reel|highlight reel)\b", re.I)
BROAD = re.compile(
    r"\b(?:entire|whole|full)\s+(?:video|recording|session|footage|project)|"
    r"\b(?:give me an overview|what happened throughout|across (?:both|all)|"
    r"summari[sz]e (?:this|the|all|our)|walk me through (?:this|the) (?:video|recording|session)|"
    r"what(?:'s|s| is) (?:this|the|that) (?:video|recording|clip|session) about|"
    r"what (?:is (?:shown|demonstrated|covered)|does (?:this|the) (?:video|recording) (?:show|cover))"
    r"(?: in (?:this|the) (?:video|recording|clip))?)\b", re.I)
SPEECH = re.compile(
    r"\b(?:conversation\w*|discuss\w*|said|say|talk(?:ed|ing)?|spoken|warn\w*|motivat\w*)\b", re.I)
ANALYSIS = re.compile(
    r"\b(?:analy[sz]e|break down|give (?:me )?a detailed (?:analysis|breakdown|overview) of)\b"
    r".{0,48}\b(?:video|recording|footage|session)\b|"
    r"\b(?:detailed|chronological|timestamped) (?:recording|video|footage) (?:analysis|breakdown)\b|"
    r"\b(?:detailed|chronological|timestamped) (?:analysis|breakdown) (?:of|for)"
    r".{0,38}\b(?:recording|video|footage|session)\b|"
    r"\b(?:what (?:is|was) happening|(?:main|key|major|different|multiple) activities)\b"
    r".{0,52}\b(?:recording|video|footage|session|throughout)\b", re.I)
SPEECH_ONLY_ANALYSIS = re.compile(
    r"\b(?:(?:only|solely) (?:the )?(?:speech|transcript|dialogue)|transcript.only|"
    r"what (?:did|do|does) .{0,60}\b(?:say|said|discuss|mention|talk about)|"
    r"analy[sz]e (?:the |this )?(?:transcript|speech|dialogue))\b", re.I)
SIGNIFICANT = re.compile(r"\b(?:most important|mattered most|key|main|significant|biggest|pivotal)\b", re.I)
DECISION = re.compile(
    r"\b(?:decid\w*|agreed|plan\w*|we (?:will|can|should)|because|so that|in order to|need to)\b", re.I)


def recording_analysis(query):
    return bool(ANALYSIS.search(query) and not SPEECH_ONLY_ANALYSIS.search(query))


def whole_recording_request(query):
    """An explicit recording boundary resets conversational time anchors."""
    return not EDIT_SELECTION.search(query) and bool(
        (BOUNDARY_PAIR.search(query) and (RECORDING_NOUN.search(query) or PROGRESSION.search(query)))
        or (WHOLE_RECORDING.search(query) and recording_analysis(query)))


def overview_frames(store, sources, available, rows, capacity=6):
    """Fill gaps in descriptive visual context with indexed anchors, across phases."""
    from .media import Frame

    existing = {(row["video_id"], row.get("phase")) for row in rows if row.get("overview_basis") != "frame"
                and any(ref["kind"] == "frame" for ref in row["evidence"])
                and row["kind"] in {"ai_observation", "episode_activity", "episode_events", "reviewed_event_context"}}
    selected = []
    with store.connect() as db:
        for index, phase in enumerate(PHASES):
            for sid in available:
                if (sid, phase) in existing:
                    continue
                duration = sources[sid]["duration"]
                start, end = [(duration * boundary + 2) // 3 for boundary in (index, index + 1)]
                row = db.execute("""SELECT frame.*,image.jpeg FROM frame JOIN image ON image.hash=frame.image
                                    WHERE source=? AND time>=? AND time<? AND flags&?<>0
                                    ORDER BY abs(time-?),time,frame.id LIMIT 1""",
                                 (sid, start, end, ANCHOR, (start + end) // 2)).fetchone()
                if row:
                    selected.append((sid, phase, Frame(row["id"], row["time"], row["pts"], row["time_base"],
                                                       row["image"], row["jpeg"], row["flags"])))
                if len(selected) >= capacity:
                    return selected
    return selected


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
    return [row | {"phase": phase_at((row["start"] + row["end"]) // 2, duration)}
            for row in rows if row["answer"] and row["evidence"]]


def phase_at(at, duration):
    return PHASES[min(2, at * 3 // max(1, duration))]


def indexed_overview_rows(store, source, missing, speech, *, speech_gaps=None, substantive=False):
    """Use representative passages or a timestamped frame for uncovered regions."""
    sid, duration = source["id"], source["duration"]
    speech_gaps = missing if speech_gaps is None else speech_gaps
    groups = {phase: [] for phase in speech_gaps}
    previous_terms = set()
    with store.connect() as db:
        if speech:
            progress("speech")
            for row in utterance_units(db, sid):
                phase = phase_at((row["start"] + row["end"]) // 2, duration)
                if phase in groups:
                    groups[phase].append(row)
        for index, phase in enumerate(PHASES):
            if phase not in missing and phase not in groups:
                continue
            start, end = [(duration * boundary + 2) // 3 for boundary in (index, index + 1)]
            passages = groups.get(phase, [])
            if speech and phase in groups and not passages:
                for ref in db.execute("""SELECT id,start,end,track,text FROM transcript WHERE source=?
                                         AND start>=? AND end<=? AND end>start AND length(trim(text))>0
                                         ORDER BY length(text) DESC,start,id LIMIT 8""", (sid, start, end)):
                    if not substantive or informative_passage(ref["text"]):
                        passages.append(dict(ref) | {"kind": "transcript", "answer": ref["text"],
                                                     "evidence": [dict(ref) | {"kind": "transcript"}]})
            if passages:
                terms = [salient_words(row["answer"]) for row in passages]
                time_buckets = {}
                for row, vocabulary in zip(passages, terms):
                    time_buckets.setdefault(row["start"] // (30 * US), set()).update(vocabulary)
                frequency = Counter(term for vocabulary in time_buckets.values() for term in vocabulary)
                ranked = sorted(zip(passages, terms), key=lambda item: (
                    -sum(log1p(frequency[term] - 1) for term in sorted(item[1] - previous_terms))
                    / sqrt(max(1, len(item[1]))),
                    -min(24, len(item[1])), item[0]["start"], item[0]["id"]))
                first, vocabulary = ranked[0]
                previous_terms.update(vocabulary)
                distinct = [first] + [row for row, _ in ranked[1:]
                                      if row["end"] <= first["start"] or row["start"] >= first["end"]][:1]
                for rank, row in enumerate(distinct):
                    yield row | {"video_id": sid, "phase": phase, "overview_rank": rank,
                                 "overview_basis": "transcript"}
                continue
            if phase not in missing:
                continue
            progress("visual")
            target = (start + end) // 2
            frame = db.execute("""SELECT id,time FROM frame WHERE source=? AND time>=? AND time<? AND flags&?<>0
                                  ORDER BY ABS(time-?),time,id LIMIT 1""", (sid, start, end, ANCHOR, target)).fetchone()
            if frame:
                yield dict(id=frame["id"], video_id=sid, start=frame["time"], end=min(end, frame["time"] + 2*US),
                           phase=phase, kind="indexed_frame", answer="Indexed frame preview",
                           overview_basis="frame", evidence=[{"id": frame["id"], "kind": "frame"}])


def informative_passage(text):
    """Avoid promoting short fragments to standalone whole-recording findings."""
    return len(text.split()) >= 6 and len(salient_words(text)) >= 3


def overview_time(at):
    seconds = at // US
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def overview_excerpt(row):
    if row.get("overview_basis") != "transcript":
        return row
    ref = max(row["evidence"], key=lambda item: (
        len(salient_words(item["text"])) / sqrt(max(1, len(item["text"].split())))
        + 0.35 * bool(DECISION.search(item["text"])), -item["start"]))
    return row | dict(id=ref["id"], start=ref["start"], end=ref["end"], kind="transcript",
                      answer=ref["text"], evidence=[ref])


def coverage_rows(rows, sources):
    priority = {"episode_activity": 4, "episode_events": 3, "episode_outcomes": 3,
                "episode_discussion": 2, "ai_observation": 1, "verified_event": 3}
    groups = {}
    for row in rows:
        groups.setdefault((row["video_id"], row["phase"]), []).append(row)
    selected, supplements = [], []
    for sid in sources:
        for index, phase in enumerate(PHASES):
            group = groups.get((sid, phase), [])
            target = (sources[sid]["duration"] * index) // 2
            ranked = sorted(group, key=lambda r: (-priority.get(r["kind"], 0),
                                                 r.get("overview_rank", 0),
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


def coverage_reply(store, sources, rows, speech, progression, *, keep_passages=False):
    if not sources:
        return "There are no recordings in the requested scope.", []
    primary, extra = coverage_rows(rows, sources)
    primary = [(row if keep_passages else overview_excerpt(row)) | {"label": str(index)}
               if row.get("overview_basis") else row
               for index, row in enumerate(primary, 1)]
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
        scoped = [row for row in primary if row["video_id"] == sid]
        if scoped and all(row.get("overview_basis") for row in scoped):
            if any(row["overview_basis"] == "transcript" for row in scoped):
                paragraphs.append("Indexed speech gives a partial overview. These excerpts show what was said. Visual activity is unverified.")
            else:
                paragraphs.append("The local index has timestamped frames. It has no description of the activity in these intervals.")
        for phase in PHASES:
            matching = [r for r in primary + extra if r["video_id"] == sid and r["phase"] == phase]
            if matching and (basis := matching[0].get("overview_basis")):
                item = matching[0]
                at = overview_time(item["start"])
                if basis == "transcript":
                    excerpt = shorten(item["answer"], width=190, placeholder="…")
                    paragraphs.append(f"{phase} ({at}) · Transcript excerpt: “{excerpt}” [{item['label']}]")
                else:
                    paragraphs.append(f"{phase} ({at}) · Indexed frame preview [{item['label']}]")
                continue
            paragraphs.append(phase + " — " + (" ".join(r["answer"].rstrip(".") + "." for r in matching)
                                               if matching else "The index has no playable evidence for this part."))
    return "\n".join(paragraphs), primary


def conversation_records(store, source, query, *, semantic_quota=0):
    sid, version = source["id"], source["context_version"]
    significant = bool(SIGNIFICANT.search(query))
    markers = {"conversation", "discussion", "spoke", "spoken", "said", "talk", "important", "significant",
               "pivotal", "main", "recording", "video", "biggest", "most", "why", "key"}
    terms = salient_words(query) - markers - REQUEST_META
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
        return [r | {"video_id": sid} for r in speech_findings(
            db, sid, query, limit=5, semantic_quota=semantic_quota)] + scoped


def conversation_reply(rows, important):
    if not rows:
        return "The selected recordings have no indexed speech that answers this question.", []
    distinct, used = [], set()
    ordered = (sorted(rows, key=lambda r: -r.get("speech_score", 0)) if important else
               sorted(rows, key=lambda r: (r["kind"] != "transcript", -r.get("speech_score", 0))))
    for row in ordered:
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
    seen_ids = set()
    by_text = {}
    anchor_rows = rows[:4]
    per_anchor_limit = 24 if len(anchor_rows) <= 1 else max(4, 24 // len(anchor_rows))
    with store.connect() as db:
        for row in anchor_rows:
            sid = row["video_id"]
            refs = [ref for ref in row["evidence"] if ref["kind"] == "transcript"]
            if not refs:
                continue
            anchor = max(refs, key=lambda ref: (len(terms & topics(ref["text"])), -ref["start"]))
            center = (anchor["start"]+anchor["end"])//2
            if sid not in sources or any(sid==source and abs(center-at)<12_000_000 for source,at in picked):
                continue
            nearby = db.execute("""SELECT id,start,end,text,track FROM transcript WHERE source=?
                AND start>=? AND end<=? AND (? IS NULL OR track=?) ORDER BY start,end LIMIT 60""",
                (sid,max(0,center-60_000_000),min(sources[sid]["duration"],center+24_000_000),
                 anchor.get("track") if per_passage else None, anchor.get("track"))).fetchall()
            selected = []
            for item in nearby:
                norm = " ".join(re.findall(r"\w+", item["text"].casefold()))
                if len(norm) < 14 or (sid, item["id"]) in seen_ids:
                    continue
                seen_ids.add((sid, item["id"]))
                ref = dict(item) | {"kind": "transcript"}
                readings = by_text.setdefault((sid, norm), [])
                duplicate = next((prior for prior in readings if same_utterance(prior["evidence"][0], ref)), None)
                if duplicate is not None:
                    duplicate["evidence"].append(ref)
                    duplicate["start"] = min(duplicate["start"], ref["start"])
                    duplicate["end"] = max(duplicate["end"], ref["end"])
                    continue
                reading = dict(item) | dict(video_id=sid, kind="transcript", answer=item["text"], evidence=[ref],
                    speech_score=len(terms & topics(item["text"])),
                    semantic_speech_candidate=row.get("match") == "related")
                readings.append(reading)
                selected.append(reading)
            limit = per_passage if per_passage is not None else per_anchor_limit
            if len(selected) > limit:
                focus = min(range(len(selected)), key=lambda i: abs(
                    (selected[i]["start"] + selected[i]["end"]) // 2 - center))
                left = max(0, min(len(selected) - limit, focus - (limit * 2 // 3)))
                right = left + limit
                allowed = limit + 2
                # Keep contiguous boundary utterances so sentence fragments split
                # across neighboring ASR rows stay complete after truncation.
                while (left > 0 and right - left < allowed
                       and selected[left]["start"] - selected[left - 1]["end"] <= 1_500_000):
                    left -= 1
                while (right < len(selected) and right - left < allowed
                       and selected[right]["start"] - selected[right - 1]["end"] <= 1_500_000):
                    right += 1
                selected = selected[left:right]
            picked[sid,center] = selected
    return [row for selected in picked.values() for row in selected][:24]


def attach_transcript_context(store, sources, rows, *, limit=20):
    """Add contiguous neighboring ASR lines as uncited context for split fragments."""
    result = list(rows)
    with store.connect() as db:
        for index, row in enumerate(result[:limit]):
            if row.get("kind") != "transcript" or row.get("support_text") or row.get("context_text"):
                continue
            sid = row.get("video_id")
            refs = [ref for ref in row.get("evidence", []) if ref.get("kind") == "transcript"]
            if sid not in sources or not refs:
                continue
            anchor = refs[0]
            text = row.get("answer", "").strip()
            track = anchor.get("track")
            cursor = anchor["start"]
            previous_rows = []
            for step in range(2):
                previous = db.execute(
                    """SELECT text,start,end FROM transcript WHERE source=? AND track=? AND end<=? AND end>=?
                       ORDER BY end DESC,start DESC LIMIT 1""",
                    (sid, track, cursor, cursor - 1_500_000)).fetchone()
                if previous is None:
                    break
                previous_text = previous["text"].strip()
                include = (not re.search(r"[.?!]\s*$", previous_text)
                           or (text and text[0].islower()))
                if step:
                    last = previous_rows[-1]
                    include = bool(
                        re.match(r"(?i)^(?:it|this|that|they|he|she|there|these|those)\b", last)
                        or not re.search(r"[.?!]\s*$", last))
                if not include:
                    break
                previous_rows.append(previous_text)
                cursor = previous["start"]
            following = db.execute(
                """SELECT text,start FROM transcript WHERE source=? AND track=? AND start>=? AND start<=?
                   ORDER BY start ASC LIMIT 1""",
                (sid, track, anchor["end"], anchor["end"] + 1_500_000)).fetchone()
            parts = list(reversed(previous_rows)) + [text]
            if following and (not re.search(r"[.?!]\s*$", text)
                              or (following["text"].strip()[:1].islower())):
                parts.append(following["text"].strip())
            if len(parts) > 1:
                result[index] = row | {"context_text": " ".join(part for part in parts if part)}
    return result


def same_utterance(first, second):
    overlap = min(first["end"], second["end"]) - max(first["start"], second["start"])
    return overlap * 10 >= 8 * max(first["end"] - first["start"], second["end"] - second["start"])
