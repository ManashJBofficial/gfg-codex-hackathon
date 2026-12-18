"""Local project conversations with explicitly scoped, evidence-backed follow-ups."""
import json
from pathlib import Path
import re
from uuid import uuid4

from .config import US, encode, key
from .evidence import evidence_record
from .media import assert_original
from .project_facts import words
from .project_knowledge import relationships
from .project_search import search_project
from .projects import project_row
from .telemetry import progress
from .temporal_reasoning import (AnchorRelation, parse_relation, relation_context_modality,
                                 surrounding_evidence)


FOLLOW_UP = re.compile(r"\b(?:after that|before that|what happened next|earlier discussion|earlier conversation|"
                       r"eventually complete|did they complete it|finish it|complete it|similar moments?|"
                       r"similar .*(?:other|earlier|later) recording)\b", re.I)
SUBJECT_REFERENCE = re.compile(r"\b(?:same|that|this|the)\s+"
                               r"(?:structure|location|place|building|object|scene|moment|clip|shot|area|"
                               r"thing|subject|landmark|site)\b", re.I)
POINT = re.compile(r"\b(first|second|third|fourth|fifth)\s+(?:point|citation)\b", re.I)
FOCUSED = re.compile(r"\b(?:show (?:me )?that (?:moment|part|scene|clip|shot)|shorter (?:version|summary)|summari[sz]e that)\b", re.I)
DIRECTION = re.compile(r"\b(?:before|after|afterwards?|next|previous|preceding|following|surrounding)\b", re.I)
IMPLICIT_DIRECTION = re.compile(r"\b(?:afterwards?|what happened next|(?:before|after|following)\s+(?:that|it|this))\b", re.I)
TOPIC_SWITCH = re.compile(r"\b(?:switching topics?|different question|new question|changing topics?|next question|"
                          r"unrelated (?:question|topic))\b", re.I)
CONVERSATION_SUMMARY = re.compile(
    r"\b(?:summari[sz]e|summarise|recap|review)\b.{0,45}\b(?:conversation|discussion|"
    r"what (?:we|i)(?:'ve| have)? (?:discussed|covered|talked about)|so far)\b|"
    r"\bwhat (?:have|did) we (?:discuss|discussed|cover|covered|talk about)\b|"
    r"\bconversation summary\b", re.I)
WHY_REFERENCE = re.compile(r"(?:^\s*why\s*\??\s*$|\bwhy\s+(?:does|do|did|is|are|was|were)\s+(?:that|this|it)\b)", re.I)
ELABORATION_REFERENCE = re.compile(
    r"\b(?:explain|elaborate|clarify|expand|continue|go on)\s+(?:that|this|it)\b|"
    r"\b(?:in|with)?\s*(?:a bit )?more detail\b|\btell me more\b|"
    r"^\s*(?:please\s+)?(?:elaborate|clarify|continue|go on)\b|"
    r"\bwhat do you mean\b|\bhow so\b", re.I)
MODALITY_RESUME = re.compile(
    r"\b(?:transcript|transcripts|speech|audio|sound)\b.{0,35}\b(?:back on|turned on|on again|re-?enabled)\b|"
    r"\b(?:turn|switch|bring)\s+(?:the\s+)?(?:transcript|transcripts|speech|audio|sound)\s+(?:back\s+)?on\b", re.I)
TIME_REFERENCE = re.compile(r"\b(?:that|this|the same)\s+time\b|\baround then\b|\bat that moment\b|"
                            r"\bthat moment\b|\bthe same moment\b", re.I)
CITATION_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
CONTEXT_SCAFFOLD = set(
    "bit more detail explain explaining make efficient want wants build get getting right time around turn back "
    "visually seen see show shown very really just actually now only look looking question different topic "
    "switching summarize summarise recap discussed far so ve you your yours we us our that this these those it "
    "its they them their he she his her one ones thing things moment moments part parts clip clips scene scenes "
    "view views work works worked mean means meant happen happened happening do does did ask asking said say says "
    "tell told about near start starts begin begins finish complete succeed achieve next previous before after "
    "immediately later earlier eventually other another same again structure".split())
MAX_CITATIONS = 8


class TurnChanged(RuntimeError):
    pass


SYNTHESIS_FALLBACK_REASONS = {"deadline", "citation_validation"}


def synthesis_fallback(result):
    return any(item.get("phase") == "synthesis" and item.get("reason") in SYNTHESIS_FALLBACK_REASONS
               for item in result.get("failures") or [])


class HybridUnavailable(RuntimeError):
    def __init__(self, execution, result):
        self.execution = execution
        profile = result.get("provider_usage") or {}
        diagnostics = result.get("diagnostics") or {}
        calls = []
        for call in profile.get("model_calls", []):
            usage = call.get("usage")
            safe_usage = {field: usage[field] for field in ("prompt_tokens", "completion_tokens")
                          if isinstance(usage, dict) and type(usage.get(field)) is int and usage[field] >= 0}
            calls.append({field: call.get(field) for field in ("kind", "frames", "wall_ms", "finish")} | safe_usage
                         | {"elapsed_ms": call.get("wall_ms"), "finish_reason": call.get("finish"),
                            "output_tokens": safe_usage.get("completion_tokens")})
        self.diagnostics = {
            "elapsed_seconds": result.get("elapsed_seconds"),
            "attempts": result.get("attempts"),
            "tasks": result.get("tools", []),
            "tool": diagnostics.get("tool"),
            "route": diagnostics.get("route"),
            "ranges": [{field: bounds[field] for field in ("start", "end")} for bounds in result.get("ranges", [])],
            "context_bytes": (result.get("knowledge_context") or {}).get("bytes"),
            "packet_bytes": diagnostics.get("packet_bytes"),
            "prompt_bytes": diagnostics.get("prompt_bytes"),
            "claim_limit": diagnostics.get("claim_limit"),
            "token_limit": diagnostics.get("token_limit"),
            "review": diagnostics.get("review"),
            "failure_phase": diagnostics.get("failure_phase"),
            "failure_reason": diagnostics.get("failure_reason"),
            "budget": diagnostics.get("budget"),
            "stages_ms": profile.get("stages_ms", {}),
            "failures": [{field: item[field] for field in ("phase", "reason", "validation") if field in item}
                         for item in result.get("failures", [])],
            "model_calls": calls,
        }
        reasons = execution.get("fallback") or []
        self.cause = hybrid_cause(reasons)
        self.retryable = self.cause != "settings"
        explanations = {
            "http_401": "The provider rejected the API key.",
            "http_403": "The provider denied access to this model.",
            "http_402": "The provider reports insufficient balance.",
            "http_404": "The provider endpoint or configured model was not found.",
            "authorization": "Sharing permissions do not cover this request.",
            "frame_authorization": "Sharing permissions do not allow sending frames for this request.",
            "vision_unverified": "Verify the configured model's image capability in Settings before visual analysis.",
            "local_mode": "Cloud reasoning is disabled.",
            "provider_configuration": "There is no active cloud provider.",
            "provider_timeout": "The provider timed out.",
            "deadline": "The hybrid request exceeded its deadline.",
            "rate_limit": "The provider rate limited the request.",
            "budget_exhausted": "The workspace provider budget is exhausted.",
            "provider_transport": "The provider is unavailable.",
            "citation_validation": "The model did not return valid supporting evidence.",
            "malformed_output": "The model returned an incompatible response.",
            "output_limit": "The model stopped before completing its response.",
            "visual_frames_unavailable": "The shortlisted frames could not be inspected.",
        }
        reason = next((explanations[code] for code in reversed(reasons) if code in explanations), None)
        if not reason:
            reason = ("The provider is unavailable." if any(code.startswith("http_5") for code in reasons)
                      else "Hybrid reasoning could not produce a supported answer.")
        super().__init__(reason + " Retry hybrid reasoning or choose Local search.")


SETTINGS_FAILURES = {"http_401", "http_402", "http_403", "http_404", "authorization", "frame_authorization",
                     "vision_unverified", "local_mode", "provider_configuration", "budget_exhausted"}
TRANSIENT_FAILURES = {"provider_timeout", "deadline", "rate_limit", "provider_transport", "http_408"}
OUTPUT_FAILURES = {"citation_validation", "malformed_output", "output_limit", "non_answer", "invalid_repaired_refs"}


def hybrid_cause(reasons):
    reasons = set(reasons)
    if reasons & SETTINGS_FAILURES:
        return "settings"
    if reasons & TRANSIENT_FAILURES or any(code.startswith("http_5") for code in reasons):
        return "unavailable"
    if reasons & OUTPUT_FAILURES:
        return "unverified_output"
    return "unavailable"


def scope_ids(scope, ids):
    unique = list(dict.fromkeys(ids))
    if (scope == "project" and unique or scope == "video" and len(unique) != 1
            or scope == "selected" and not unique):
        raise ValueError("Choose the videos for the conversation scope.")
    return unique


def conversation_row(db, project, conversation):
    row = db.execute("SELECT * FROM conversation WHERE project=? AND id=?", (project, conversation)).fetchone()
    if row is None:
        raise KeyError("Conversation does not exist in this project.")
    return dict(row) | {"video_ids": json.loads(row["video_ids"]), "include_speech": bool(row["include_speech"])}


def coverage_snapshot(db, conversation):
    rows = [dict(row) for row in db.execute(
        """SELECT s.id,s.fingerprint,s.revision,s.context_version,m.recorded_on,m.explicitly_ordered,
                    CASE WHEN m.explicitly_ordered=1 THEN m.position END AS explicit_position
           FROM project_video m JOIN source s ON s.id=m.source WHERE m.project=?
           AND (? OR s.id IN (SELECT value FROM json_each(?))) ORDER BY s.id""",
        (conversation["project"], conversation["scope"] == "project", encode(conversation["video_ids"])))]
    material = [dict(row) for row in db.execute("""SELECT s.id,s.fingerprint,s.path,s.size,s.mtime_ns,
        s.duration,s.visual_version,s.context_version,m.position,m.recorded_on,m.explicitly_ordered
        FROM project_video m JOIN source s ON s.id=m.source WHERE m.project=?
        AND (? OR s.id IN (SELECT value FROM json_each(?))) ORDER BY m.position,s.id""",
        (conversation["project"], conversation["scope"] == "project", encode(conversation["video_ids"])))]
    evidence_material = [dict(row) for row in material]
    for record in evidence_material:
        for field in ("path", "mtime_ns"):
            record.pop(field)
    return dict(digest=key(rows), material=key(material), evidence_material=key(evidence_material),
                ids=[row["id"] for row in material],
                include_speech=bool(conversation.get("include_speech", True)))


def normalized_citation(db, item, ids, include_speech):
    sid = item["video_id"]
    if sid not in ids:
        return None
    source = db.execute("SELECT id,path,size,mtime_ns,duration,fingerprint FROM source WHERE id=?", (sid,)).fetchone()
    if not source or not 0 <= item["start"] < item["end"] <= source["duration"]:
        return None
    refs = []
    for raw in item.get("evidence", []):
        ref = evidence_record(db, sid, raw.get("id"), kind=raw.get("kind"))
        if not ref or (ref["kind"] == "transcript" and not include_speech):
            continue
        refs.append(ref)
    if not refs:
        return None
    return dict(id=item["id"], video_id=sid, filename=Path(source["path"]).name, start=item["start"],
                end=item["end"], text=item.get("answer") or item.get("text") or "", kind=item.get("kind", "context"),
                playback=f"/api/sources/{sid}/media", evidence=refs,
                proof=proof(db, item["id"], sid, refs), label=item.get("label"))


def proof(db, item_id, source, refs):
    for table in ("knowledge_item", "observation", "event"):
        row = db.execute(f"SELECT id,body FROM {table} WHERE source=? AND id=?", (source, item_id)).fetchone()
        if row:
            support = [table, row["body"]]
            break
    else:
        support = None
    current = [evidence_record(db, source, ref["id"], kind=ref["kind"]) for ref in refs]
    return key(current, support) if all(current) else None


def public_turn(db, row, snapshot, *, include_discoveries=False):
    answer = json.loads(row["assistant"])
    historical = json.loads(row["snapshot"])
    unavailable = set(historical["ids"]) - set(snapshot["ids"])
    speech_narrowed = historical.get("include_speech", True) and not snapshot["include_speech"]
    citations = answer["citations"]
    snapshot_field = next(name for name in ("evidence_material", "material", "digest") if name in historical)
    scope_changed = historical[snapshot_field] != snapshot[snapshot_field]
    stale = speech_narrowed or scope_changed or any(
        cite["proof"] != proof(db, cite["id"], cite["video_id"], cite["evidence"])
        for cite in citations + answer.get("discovered_moments", []))
    if unavailable or speech_narrowed:
        answer = dict(answer="This historical answer belongs to an earlier conversation scope.",
                      mode="historical", citations=[], relationships=[])
    else:
        if stale:
            answer["citations"] = []  # Archived prose stays visible; old controls must not play changed evidence.
            answer["recommendations"] = []
            answer["relationships"] = []
            answer["discovered_moments"] = []
        else:
            output, originals = [], {}
            for item in citations:
                sid = item["video_id"]
                if sid not in originals:
                    source = db.execute("SELECT path,size,mtime_ns FROM source WHERE id=?", (sid,)).fetchone()
                    try:
                        assert_original(source)
                        available = True
                    except (OSError, ValueError):
                        available = False
                    originals[sid] = {"playback_available": available, "filename": Path(source["path"]).name}
                output.append({name: value for name, value in item.items() if name != "proof"} | originals[sid])
            answer["citations"] = output
            answer["recommendations"] = [clip for clip in answer.get("recommendations", [])
                if originals.get(clip["video_id"], {}).get("playback_available")]
    if not include_discoveries:
        answer.pop("discovered_moments", None)
    return dict(turn=row["turn"], user={"role": "user", "text": row["user_text"]},
                assistant={"role": "assistant", **answer, "stale": stale}, created=row["created"],
                request_id=row["request_key"],
                scope_source_ids=snapshot["ids"])


def substantive_terms(query):
    from .conversation_relevance import question_topics
    return {term for term in question_topics(query, prefer_subjects=True)
            if term not in CONTEXT_SCAFFOLD and not term.isdigit() and len(term) > 1}


def context_dependent_query(query):
    """Whether a turn needs the previous topic or cited interval to be self-contained."""
    if TOPIC_SWITCH.search(query) or CONVERSATION_SUMMARY.search(query):
        return False
    if WHY_REFERENCE.search(query) or ELABORATION_REFERENCE.search(query):
        return True
    if re.search(r"\b(?:those|these)\s+(?!recordings?\b|videos?\b|sessions?\b|clips?\b)[a-z]+", query, re.I):
        return True
    if substantive_terms(query):
        return False
    if MODALITY_RESUME.search(query) or TIME_REFERENCE.search(query):
        return True
    if IMPLICIT_DIRECTION.search(query):
        return True
    return bool(re.search(r"\b(?:that|this|it|its|they|them|those|these|same|previous|earlier|next|"
                          r"before|after|afterwards?|other|another)\b", query, re.I))


def boundary_citation(citations, *, after=True):
    usable = [cite for cite in citations
              if isinstance(cite, dict) and cite.get("video_id")
              and type(cite.get("start")) is int and type(cite.get("end")) is int
              and 0 <= cite["start"] < cite["end"]]
    if not usable:
        return None
    key = lambda cite: (cite["end"], cite["start"]) if after else (cite["start"], cite["end"])
    return max(usable, key=key) if after else min(usable, key=key)


def contextual_query(previous, current):
    """Carry the previous subject without re-injecting its speech wording into a visual-only turn."""
    if re.search(r"\b(?:visually|visible|shown|see|seen|looks? like|on.screen|frames?|appearance|setting)\b",
                 current, re.I):
        match = re.search(r"\b(?:about|regarding|concerning)\s+(.+?)(?=[?.!]|$)", previous, re.I)
        if match and (phrase := match.group(1).strip(" ,;:?.")):
            return f"{phrase} {current}"
    return f"{previous} {current}"


def focus_from_citation(citation, prior_query, *, metadata_only=False):
    return dict(
        id=citation.get("id") or "prior-citation", video_id=citation["video_id"],
        start=citation["start"], end=citation["end"], kind=citation.get("kind", "context"),
        text="" if metadata_only else citation.get("text", ""),
        evidence=[] if metadata_only else citation.get("evidence", []),
        prior_query=prior_query,
    )


def recent_state(db, conversation, snapshot, limit=8):
    """Derive a small read-only follow-up state from persisted turns and current scope."""
    rows = db.execute("""SELECT * FROM conversation_turn WHERE conversation=?
                         ORDER BY turn DESC LIMIT ?""", (conversation, limit)).fetchall()
    turns = []
    for row in rows:
        assistant = public_turn(db, row, snapshot)["assistant"]
        raw = json.loads(row["assistant"])
        historical = json.loads(row["snapshot"])
        field = next((name for name in ("evidence_material", "material", "digest") if name in historical), None)
        same_material = bool(field and historical.get(field) == snapshot.get(field))
        metadata = []
        if same_material:
            for cite in raw.get("citations") or []:
                if (isinstance(cite, dict) and cite.get("video_id") in snapshot["ids"]
                        and type(cite.get("start")) is int and type(cite.get("end")) is int
                        and 0 <= cite["start"] < cite["end"]):
                    metadata.append(dict(id=cite.get("id", ""), video_id=cite["video_id"],
                                         start=cite["start"], end=cite["end"],
                                         kind=cite.get("kind", "context")))
        turns.append(dict(turn=row["turn"], text=row["user_text"], assistant=assistant,
                          metadata_citations=metadata))
    previous_topic = next((item["text"] for item in turns if substantive_terms(item["text"])), None)
    return dict(turns=turns, latest=turns[0] if turns else None,
                latest_citations=(turns[0]["assistant"]["citations"] if turns else []),
                latest_metadata=(turns[0]["metadata_citations"] if turns else []),
                previous_topic_query=previous_topic)


def conversation_summary(db, conversation, snapshot, *, max_turns=6, max_citations=6):
    """Recap only user questions and currently validated saved citations, never unsupported prose."""
    rows = db.execute("""SELECT * FROM conversation_turn WHERE conversation=?
                         ORDER BY turn DESC LIMIT ?""", (conversation, max_turns)).fetchall()
    if not rows:
        return "There are no earlier turns in this conversation to summarize.", [], [], "clarify"
    lines = ["This recap uses only cited evidence saved in this conversation."]
    items, seen = [], set()
    for row in reversed(rows):
        assistant = public_turn(db, row, snapshot)["assistant"]
        question = " ".join(row["user_text"].split())
        citations = assistant.get("citations") or []
        if not citations:
            lines.append(f"- {question} — no current cited evidence is saved for this turn.")
            continue
        picks = []
        for cite in sorted(citations, key=lambda item: (item.get("start", 0), item.get("end", 0))):
            identity = (cite.get("video_id"), cite.get("id"), cite.get("start"), cite.get("end"))
            if identity in seen:
                continue
            seen.add(identity)
            picks.append(cite)
            if len(picks) == 2:
                break
        for cite in picks:
            if len(items) >= max_citations:
                break
            label = str(len(items) + 1)
            excerpt = " ".join(str(cite.get("text") or "").split())
            if len(excerpt) > 260:
                excerpt = excerpt[:257].rstrip() + "…"
            seconds = (cite.get("start") or 0) / US
            stamp = f"{int(seconds // 60)}:{seconds % 60:04.1f}"
            filename = cite.get("filename") or ""
            lines.append(f"- {question} — {excerpt} ({filename} · {stamp}) [{label}]")
            items.append(cite | {"label": label})
    if not items:
        return "\n".join(lines), [], [], "clarify"
    return "\n".join(lines), items, [], "local"


def sanitize_citation_markers(message, citations):
    labels = {str(citation.get("label")) for citation in citations if citation.get("label") is not None}
    removed = []

    def replace(match):
        tokens = [token.strip() for token in match.group(1).split(",") if token.strip()]
        invalid = [token for token in tokens if token not in labels]
        if not invalid:
            return match.group(0)
        removed.extend(invalid)
        keep = [token for token in tokens if token in labels]
        return "[" + ", ".join(keep) + "]" if keep else ""

    cleaned = CITATION_MARKER.sub(replace, message or "")
    if removed:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned).strip()
    return cleaned, removed


def normalize_citation_labels(message, citations):
    """Give playable citations stable sequential labels and remap answer markers in place."""
    mapping = {}
    for index, citation in enumerate(citations, 1):
        old = citation.get("label")
        if old is not None:
            mapping.setdefault(str(old), str(index))
        citation["label"] = str(index)
    removed = []

    def replace(match):
        tokens = [token.strip() for token in match.group(1).split(",") if token.strip()]
        invalid = [token for token in tokens if token not in mapping]
        removed.extend(invalid)
        mapped = [mapping[token] for token in tokens if token in mapping]
        if not mapped:
            return ""
        if not invalid and mapped == tokens:
            return match.group(0)
        return "[" + ", ".join(mapped) + "]"

    cleaned = CITATION_MARKER.sub(replace, message or "")
    if removed:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned).strip()
    return cleaned, removed


def contiguous_anchor(citations):
    """Resolve an implicit reference only when its evidence points to one passage."""
    native = [cite for cite in citations if cite.get("kind") in {"transcript", "speech"}]
    candidates = native or citations
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    ordered = sorted(candidates, key=lambda cite: (cite["video_id"], cite["start"], cite["end"]))
    first = ordered[0]
    sid, end = first["video_id"], first["end"]
    if not native:
        # Broad summaries can overlap even if their individual claims refer to different events.
        return None
    evidence, tracks = {}, set()
    for cite in ordered:
        if cite["video_id"] != sid or cite["start"] > end+2*US:
            return None
        end = max(end, cite["end"])
        for ref in cite["evidence"]:
            if ref["kind"] == "transcript":
                evidence[ref["id"]] = ref
                tracks.add(ref["track"])
    if len(tracks) != 1 or end-first["start"] > 90*US:
        return None
    return first | {"end": end, "evidence": list(evidence.values()),
                    "text": " ".join(dict.fromkeys(cite["text"] for cite in ordered))}


def focus_anchor(db, conversation, snapshot, anchor, ordinal=None, *, point=False, contiguous=False):
    row = db.execute("""SELECT * FROM conversation_turn WHERE conversation=?
                        AND (? IS NULL OR turn=?) ORDER BY turn DESC LIMIT 1""",
                     (conversation, anchor["turn"] if anchor else None, anchor["turn"] if anchor else None)).fetchone()
    if row is None:
        if anchor:
            raise KeyError("The referenced turn is outside this conversation.")
        return None
    answer = public_turn(db, row, snapshot)["assistant"]
    citations = [citation | {"prior_query":row["user_text"]} for citation in answer["citations"]]
    if anchor:
        if answer["stale"]:
            raise ValueError("The cited answer is stale. Search again to refresh its evidence.")
        if not 0 <= anchor["index"] < len(citations):
            raise KeyError("Citation was not found in this turn.")
        return citations[anchor["index"]]
    if ordinal is not None and point:
        points = answer.get("cited_points", [])
        if ordinal >= len(points) or answer["stale"]:
            return None
        match = next((cite for cite in citations if cite.get("label") in points[ordinal]["labels"]), None)
        return match | {"point_text": points[ordinal]["text"]} if match else None
    if ordinal is not None:
        return citations[ordinal] if ordinal < len(citations) else None
    if contiguous:
        return contiguous_anchor(citations)
    # A language reference such as "the same structure" needs a concrete anchor.
    # Prefer the first current citation; the UI can still anchor a different one.
    return citations[0] if citations else None


def subject_focus(db, conversation, snapshot, query):
    """Find the most relevant visual citation across recent turns for 'same X'."""
    terms = words(query) - {"same", "again", "inspect", "describe", "visible", "around",
                            "base", "can", "you", "could", "would", "please", "that", "this",
                            "the", "and", "or", "is", "are", "what", "happened"}
    rows = db.execute("""SELECT * FROM conversation_turn WHERE conversation=?
                         ORDER BY turn DESC LIMIT 4""", (conversation,)).fetchall()
    best = None
    for row in rows:
        answer = public_turn(db, row, snapshot)["assistant"]
        for index, citation in enumerate(answer["citations"]):
            text = citation.get("text", "")
            overlap = len(terms & words(text))
            visual = citation.get("kind") in {"sampled_frame_observation", "ai_observation",
                                              "visual_suggestion", "verified_event"}
            score = (overlap + (2 if visual else 0), -row["turn"], -index)
            if overlap or visual:
                if best is None or score > best[0]:
                    best = (score, citation)
    return best[1] if best else None


def continue_cited_utterance(db, focus):
    """Resolve a truncated point against adjacent native speech on its own track."""
    if not focus.get("point_text", "").rstrip().endswith(("…", "...")):
        return []
    spoken = [ref for ref in focus.get("evidence", []) if ref["kind"] == "transcript"]
    if len(spoken) != 1:
        return []
    anchor = spoken[0]
    rows = db.execute("""SELECT id,track,start,end,text FROM transcript
        WHERE source=? AND track=? AND start>=? AND end<=?
        ORDER BY start,end,id LIMIT 3""",
        (focus["video_id"], anchor["track"], anchor["end"], anchor["end"] + 12_000_000)).fetchall()
    end = anchor["end"]
    result = []
    for row in rows:
        if row["start"] - end > 2_000_000:
            break
        result.append(dict(row) | {"video_id": focus["video_id"], "kind": "transcript", "answer": row["text"],
                                  "evidence": [dict(row) | {"kind": "transcript"}]})
        end = row["end"]
    return result


def adjacent(store, focus, after):
    with store.connect() as db:
        order = "ASC" if after else "DESC"
        bound = "o.start>=?" if after else "o.end<=?"
        rows = db.execute(f"""SELECT o.id,o.start,o.end,o.body FROM observation o JOIN source s ON s.id=o.source
           WHERE o.source=? AND o.context_key=COALESCE(s.context_version,'') AND {bound}
             AND COALESCE(json_extract(o.body,'$.used_transcript'),0)=0
           ORDER BY o.start {order},o.id LIMIT 3""",
                          (focus["video_id"], focus["end"] if after else focus["start"])).fetchall()
    return [dict(id=row["id"], video_id=focus["video_id"], start=row["start"], end=row["end"], kind="ai_observation",
                 answer=body.get("progression") or body.get("environment") or "", evidence=body.get("evidence", []))
            for row in rows if (body := json.loads(row["body"])).get("evidence")]


def relation_answer(engine, project, focus, ids, include_speech, *, completion):
    engine.project_knowledge.refresh(project, include_speech=include_speech, seconds=1)
    with engine.store.connect() as db:
        links = relationships(db, project, include_speech=include_speech, limit=30,
                              kinds=["fulfillment"] if completion else ["fulfillment", "earlier_reference", "preparation"],
                              focus={name: focus[name] for name in ("video_id", "start", "end")})
    links = [link for link in links if link["left"]["video_id"] in ids and link["right"]["video_id"] in ids]
    for link in links:
        if completion:
            if link["state"] != "supported":
                continue
        elif (link["chronology"]["order"] != "before" or link["left"]["video_id"] == link["right"]["video_id"]
              and link["left"]["end"] > focus["start"] or link["right"]["video_id"] != focus["video_id"]
              or not any(ref["kind"] == "transcript" for ref in link["left"]["evidence"])):
            continue
        return [link["left"], link["right"]], [link]
    return [], []


def earlier_speech(store, focus):
    matches = []
    requested = words(focus["text"])
    if not requested:
        return matches
    with store.connect() as db:
        rows = db.execute("""SELECT id,track,text,start,end FROM transcript WHERE source=? AND end<=?
                             ORDER BY end DESC,id LIMIT 160""", (focus["video_id"], focus["start"]))
        for row in rows:
            if len(requested & words(row["text"])) >= min(2, len(requested)):
                matches.append(dict(id=row["id"], video_id=focus["video_id"], start=row["start"], end=row["end"],
                                    text=row["text"], kind="transcript", evidence=[dict(row) | {"kind": "transcript"}]))
            if len(matches) == 3:
                break
    return matches


def adjacent_speech(store, source, focus, *, after, immediate, topic=None, window=None):
    """Follow native transcript continuity on the cited source and track."""
    boundary = focus["end"] if after else focus["start"]
    span = window or (16 if immediate else 40)*US
    lo, hi = ((boundary, min(source["duration"], boundary+span)) if after
              else (max(0, boundary-span), boundary))
    anchors = [ref for ref in focus.get("evidence", []) if ref["kind"] == "transcript"]
    track = (max(anchors, key=lambda ref: ref["end"]) if after else min(anchors, key=lambda ref: ref["start"]))[
        "track"] if anchors else None
    order = "start,end,id" if after else "end DESC,start DESC,id"
    with store.connect() as db:
        rows = db.execute(f"""SELECT id,track,start,end,text FROM transcript
            WHERE source=? AND start>=? AND end<=? AND (? IS NULL OR track=?)
            ORDER BY {order} LIMIT 12""", (source["id"], lo, hi, track, track)).fetchall()
    items, seen = [], set()
    edge = boundary
    for row in rows:
        if track is not None and row["track"] != track:
            continue
        gap = row["start"]-edge if after else edge-row["end"]
        if immediate and gap > (4 if items else 6)*US:
            break
        fingerprint = " ".join(row["text"].casefold().split())
        if not fingerprint or fingerprint in seen:
            continue
        seen.add(fingerprint)
        track = row["track"]
        edge = row["end"] if after else row["start"]
        items.append(dict(row) | dict(video_id=source["id"], kind="transcript", answer=row["text"],
                                     evidence=[dict(row) | {"kind": "transcript"}]))
        if len(items) == 3:
            break
    if topic and not words(topic) & set().union(*(words(item["text"]) for item in items)):
        return []
    return items if after else list(reversed(items))


def answer_turn(engine, convo, query, focus, ids, cancelled, extras=None):
    project, include_speech = convo["project"], convo["include_speech"]
    lowered = query.casefold()
    if FOLLOW_UP.search(query) or focus:
        if not focus:
            return "Choose a citation from a current answer to identify the moment you mean.", [], [], "clarify"
        if focus["video_id"] not in ids:
            return "Choose an anchor within the current recording scope.", [], [], "clarify"
        relation = parse_relation(query)
        before_requested = bool(re.search(r"\b(?:before|previous|preceding|surrounding)\b", lowered))
        after_requested = bool(re.search(r"\b(?:after|afterward|afterwards|next|following|surrounding)\b", lowered))
        immediate = bool(re.search(r"\b(?:immediately|right after|right before|just after|just before|next)\b", lowered))
        spoken = bool(re.search(r"\b(?:say|said|says|speak\w*|spoke|spoken|hear|utter\w*|talk\w*|discuss\w*|repl\w*)\b",
                                lowered))
        cross_source = re.search(r"\b(?:earlier|previous|later|next|another|other)\s+(?:recording|video)\b", lowered)
        if spoken and (before_requested or after_requested):
            if cross_source:
                return "Choose a citation in the recording whose adjacent speech you want.", [], [], "clarify"
            if not include_speech:
                return "Speech evidence is excluded from this conversation scope.", [], [], "indexed_followup"
            source = engine.store.source(focus["video_id"])
            subject = re.search(r"\b(?:about|regarding|concerning)\s+([^?.]+)", query, re.I)
            items, parts = [], []
            for after, requested in ((False, before_requested), (True, after_requested)):
                if not requested:
                    continue
                lane = adjacent_speech(engine.store, source, focus, after=after, immediate=immediate,
                                       topic=subject[1] if subject else None,
                                       window=relation.window if relation is not None else None)
                if lane:
                    items.extend(lane)
                    parts.append(("After the cited passage" if after else "Before the cited passage")
                                 + " · “" + " ".join(row["answer"] for row in lane) + "”")
            return ("\n\n".join(parts) if parts else "The transcript does not establish what was said on the requested side of this citation.",
                    items, [], "indexed_followup")
        if "similar" in lowered:
            others = [sid for sid in ids if sid != focus["video_id"]]
            if re.search(r"\bnext (?:recording|video)\b", lowered):
                members = engine.projects.members(project, ids)
                here = next((i for i, row in enumerate(members) if row["source"] == focus["video_id"]), -1)
                pair = members[here:here+2] if here >= 0 else []
                ordered = len(pair) == 2 and (all(row["explicitly_ordered"] for row in pair) or
                           bool(pair[0]["recorded_on"] and pair[1]["recorded_on"] and
                                pair[0]["recorded_on"] < pair[1]["recorded_on"]))
                others = [pair[1]["source"]] if ordered else []
            terms = " ".join(sorted(words(focus["text"]))[:12])
            if others and terms:
                public = search_project(engine, project, "selected", others, terms, include_speech, cancelled)
                items = public["findings"][:MAX_CITATIONS]
                incomplete = bool(public.get("incomplete"))
                notice = ((public.get("notice") or
                           "Incomplete recording coverage: some selected recordings were not searched.")
                          if incomplete else "")
                if incomplete and extras is not None:
                    extras["notice"] = notice
                    extras["outcome"] = "partial"
                if items:
                    message = "These indexed moments share terms with the cited moment. They are related candidates."
                    if notice:
                        message += " " + notice
                    return message, items, [], "similar"
                if incomplete:
                    return ("No matching indexed moments were found in the searched recordings for this "
                            "citation. " + notice, [], [], "similar")
            return "The scoped recordings have no matching indexed moments for this citation.", [], [], "similar"
        if re.search(r"\b(?:complet|finish)", lowered):
            items, related = relation_answer(engine, project, focus, ids, include_speech, completion=True)
            return ("The project index links the plan to a supported later visual outcome." if items else
                    "The indexed evidence leaves completion unresolved."), items, related, "completion"
        if "discussion" in lowered or "conversation" in lowered:
            items, related = relation_answer(engine, project, focus, ids, include_speech, completion=False)
            if not items and include_speech:
                items = earlier_speech(engine.store, focus)
            return ("These indexed discussions precede the cited moment." if items else
                    "The scoped index has no matching earlier discussion with established timing."), items, related, "earlier_discussion"
        if before_requested or after_requested or immediate:
            from .conversational import playable_rows
            source = engine.store.source(focus["video_id"])
            wants_before, wants_after = before_requested, after_requested
            if not (wants_before or wants_after):
                wants_after = True
            modality = (relation_context_modality(query, relation) if relation is not None else
                        ("visual" if re.search(r"\b(?:visibl\w*|on.screen|see|shown?)\b", query, re.I)
                         else "mixed"))
            if modality == "speech" and not include_speech:
                return ("Speech evidence is excluded from this conversation scope.",
                        [], [], "timeline")
            anchor = {key: focus[key] for key in ("video_id", "start", "end")}

            def side_rows(kind):
                anchor_relation = AnchorRelation(kind, ("that",), False, query,
                                                 relation.window if relation is not None else None)
                context = surrounding_evidence(
                    engine.store, {source["id"]: source}, anchor_relation, [anchor],
                    speech=include_speech, modality=modality, playable=playable_rows,
                )
                return context.get("rows", [])[:3] if context.get("status") == "context" else []

            before = side_rows("before") if wants_before else []
            after_rows = side_rows("after") if wants_after else []
            if wants_before and wants_after:
                if before or after_rows:
                    items = ([row | {"sequence_phase": "Before"} for row in before]
                             + [focus | {"sequence_phase": "During"}]
                             + [row | {"sequence_phase": "After"} for row in after_rows])
                else:
                    items = []
            elif wants_before:
                items = [row | {"sequence_phase": "Before"} for row in before]
            else:
                items = [row | {"sequence_phase": "After"} for row in after_rows]
            parts = []
            if before:
                parts.append("Before: " + " / ".join(row["answer"] for row in before))
            if wants_before and wants_after and items:
                parts.append("During: " + focus.get("text", ""))
            if after_rows:
                parts.append("After: " + " / ".join(row["answer"] for row in after_rows))
            return ("\n\n".join(parts) if before or after_rows else
                    "There is no indexed evidence on the requested side of the cited interval."), items, [], "timeline"
    selected = convo["video_ids"] if convo["scope"] != "project" else None
    result = search_project(engine, project, convo["scope"], selected, query, include_speech, cancelled)
    context = result["project_context"]
    items = result["findings"][:MAX_CITATIONS]
    message = context["answer"] if context else " ".join(dict.fromkeys(
        item.get("answer", "") for item in items[:3] if item.get("answer")))
    if not message:
        message = "The searched index has no matching cited evidence."
    if result["incomplete"]:
        notice = (result.get("notice")
                  or "Incomplete recording coverage: some selected recordings were not searched.")
        message += " " + notice
        if extras is not None:
            extras["notice"] = notice
            extras["outcome"] = "partial"
    return message, items, context["relationships"] if context else [], "project_index"


class Conversations:
    def __init__(self, engine):
        self.engine = engine
        self.store = engine.store

    def list(self, project, query=""):
        with self.store.connect() as db:
            project_row(db, project)
            rows = db.execute("""SELECT c.id,c.name,c.scope,c.created,COUNT(t.turn) AS turns,
                                 COALESCE(MAX(t.created),c.created) AS updated FROM conversation c
                                 LEFT JOIN conversation_turn t ON t.conversation=c.id WHERE c.project=?
                                 GROUP BY c.id HAVING ?='' OR instr(lower(c.name),lower(?))>0
                                 OR MAX(instr(lower(t.user_text),lower(?)))>0
                                 ORDER BY updated DESC,c.rowid DESC LIMIT 100""", (project, query, query, query))
            return [dict(row) for row in rows]

    def create(self, project, name, scope, ids, include_speech, conversation_id=None):
        ids = scope_ids(scope, ids)
        if conversation_id is not None and not re.fullmatch(r"[0-9a-f]{32}", conversation_id):
            raise ValueError("Use a UUID without separators for a new conversation ID.")
        conversation = conversation_id or uuid4().hex
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            project_row(db, project)
            if conversation_id and db.execute("SELECT 1 FROM conversation WHERE id=?", (conversation,)).fetchone():
                existing = conversation_row(db, project, conversation)
                if (existing["name"], existing["scope"], existing["video_ids"], existing["include_speech"]) != (
                        name, scope, ids, include_speech):
                    raise TurnChanged("This conversation ID was already used with different settings.")
                return existing
            row = dict(project=project, scope=scope, video_ids=ids)
            if set(ids) - set(coverage_snapshot(db, row)["ids"]):
                raise KeyError("Conversation scopes must contain videos in the project.")
            db.execute("""INSERT INTO conversation(id,project,name,scope,video_ids,include_speech)
                          VALUES (?,?,?,?,?,?)""", (conversation, project, name, scope, encode(ids), include_speech))
            return conversation_row(db, project, conversation)

    def rename(self, project, conversation, name):
        with self.store.connect() as db:
            if not db.execute("UPDATE conversation SET name=? WHERE project=? AND id=?",
                              (name, project, conversation)).rowcount:
                raise KeyError("Conversation does not exist in this project.")
            return conversation_row(db, project, conversation)

    def delete(self, project, conversation):
        with self.store.connect() as db:
            if not db.execute("DELETE FROM conversation WHERE project=? AND id=?", (project, conversation)).rowcount:
                raise KeyError("Conversation does not exist in this project.")

    def rescope(self, project, conversation, scope, ids, include_speech):
        ids = scope_ids(scope, ids)
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = conversation_row(db, project, conversation)
            proposed = row | dict(scope=scope, video_ids=ids)
            if set(ids) - set(coverage_snapshot(db, proposed)["ids"]):
                raise KeyError("Conversation scopes must contain videos in the project.")
            db.execute("UPDATE conversation SET scope=?,video_ids=?,include_speech=? WHERE id=?",
                       (scope, encode(ids), include_speech, conversation))
            return conversation_row(db, project, conversation)

    def history(self, project, conversation, *, before, limit):
        with self.store.connect() as db:
            db.execute("BEGIN")
            convo = conversation_row(db, project, conversation)
            snapshot = coverage_snapshot(db, convo)
            rows = db.execute("""SELECT * FROM conversation_turn WHERE conversation=? AND (? IS NULL OR turn<?)
                                 ORDER BY turn DESC LIMIT ?""", (conversation, before, before, limit+1)).fetchall()
            active = db.execute("""SELECT r.payload,r.state,r.error,d.body AS failure_diagnostics,r.created,r.updated,
                                      EXISTS(SELECT 1 FROM conversation_turn t WHERE t.conversation=r.conversation
                                             AND t.request_key=r.request_key) AS committed
                                   FROM conversation_stream_request r LEFT JOIN conversation_failure_diagnostics d
                                   ON d.conversation=r.conversation AND d.request_key=r.request_key WHERE r.conversation=?
                                   ORDER BY r.rowid DESC LIMIT 1""", (conversation,)).fetchone()
            pending = None
            if before is None and active and not active["committed"] and active["state"] not in {"complete", "dismissed"}:
                pending = {field: active[field] for field in ("state", "error", "created", "updated")}
                pending["question"] = json.loads(active["payload"])
                if active["failure_diagnostics"]:
                    pending["failure_diagnostics"] = json.loads(active["failure_diagnostics"])
            return convo | dict(turns=[public_turn(db, row, snapshot) for row in reversed(rows[:limit])],
                               pending_request=pending,
                               next_before=rows[limit-1]["turn"] if len(rows) > limit else None)

    def send(self, project, conversation, text, anchor, cancelled, *, cloud=False, require_ready=False,
             request_key=None, streaming=False, strict_cloud=False, longer_budget=False):
        if request_key is not None:
            lock = self.engine.conversation_locks[hash(conversation) % len(self.engine.conversation_locks)]
            with lock:
                return self._send(project, conversation, text, anchor, cancelled, cloud, require_ready, request_key,
                                  streaming, strict_cloud, longer_budget)
        return self._send(project, conversation, text, anchor, cancelled, cloud, require_ready, None, streaming,
                          strict_cloud, longer_budget)

    def _send(self, project, conversation, text, anchor, cancelled, cloud, require_ready, request_key, streaming,
              strict_cloud, longer_budget=False):
        from .conversational import FOLLOWUP, UNRESOLVED_SUBJECT, converse
        from .conversation_context import whole_recording_request
        from .intent import requested_clock, requested_interval, visual_only
        from .production_planning import global_event_request, standalone_visual_sighting

        with self.store.connect() as db:
            db.execute("BEGIN")
            convo = conversation_row(db, project, conversation)
            progress("planning")
            snapshot = coverage_snapshot(db, convo)
            if request_key:
                request_digest = key(text, anchor, cloud, True) if longer_budget else key(text, anchor, cloud)
                prior_request = db.execute("SELECT * FROM conversation_turn WHERE conversation=? AND request_key=?",
                                           (conversation, request_key)).fetchone()
                if prior_request:
                    if json.loads(prior_request["snapshot"]).get("request_digest") != request_digest:
                        raise TurnChanged("This message request ID was already used for different input.")
                    return public_turn(db, prior_request, snapshot)
                if not streaming and db.execute("""SELECT 1 FROM conversation_stream_request
                                                   WHERE conversation=? AND request_key=?""",
                                                (conversation, request_key)).fetchone():
                    raise TurnChanged("Reconnect to the stream for this message request.")
            if cancelled.is_set():
                raise TurnChanged("The request was cancelled before processing the turn.")
            if set(convo["video_ids"]) - set(snapshot["ids"]):
                raise ValueError("A selected video has left the project. Start a conversation with the current membership.")
            prior = db.execute("SELECT COALESCE(MAX(turn),0) FROM conversation_turn WHERE conversation=?",
                               (conversation,)).fetchone()[0]
            state = recent_state(db, conversation, snapshot)
            summary_requested = bool(CONVERSATION_SUMMARY.search(text))
            topic_switch = bool(TOPIC_SWITCH.search(text))
            context_dependent = context_dependent_query(text)
            time_reference = bool(TIME_REFERENCE.search(text) and not anchor)
            latest_citations = state["latest_citations"] or []
            latest_metadata = state["latest_metadata"] or []
            point = POINT.search(text)
            ordinal = ("first", "second", "third", "fourth", "fifth").index(point[1].lower()) if point else None
            focused = bool(point or FOCUSED.search(text))
            implicit_direction = not anchor and ordinal is None and bool(IMPLICIT_DIRECTION.search(text))
            pronoun = UNRESOLVED_SUBJECT.search(text)
            reset_scope = (topic_switch or summary_requested or whole_recording_request(text)
                           or requested_clock(text) is not None or requested_interval(text) is not None
                           or visual_only(text) or standalone_visual_sighting(text))
            relation = parse_relation(text) if not reset_scope else None
            described_anchor = bool(relation is not None and relation.described)
            if summary_requested:
                focus = None
                focused = implicit_direction = False
            elif reset_scope:
                focus = None
                focused = implicit_direction = False
            elif described_anchor:
                # A fresh described anchor takes precedence over earlier citations.
                focus = None
                focused = implicit_direction = False
            elif SUBJECT_REFERENCE.search(text) and not anchor:
                focus = subject_focus(db, conversation, snapshot, text)
            else:
                focus = (focus_anchor(db, conversation, snapshot, anchor, ordinal,
                                      point=bool(point and point[0].lower().endswith("point")),
                                      contiguous=implicit_direction)
                         if (anchor or focused or FOLLOW_UP.search(text) or implicit_direction
                             or pronoun or context_dependent) else None)
                if implicit_direction and not anchor and focus is None:
                    after = bool(re.search(r"\b(?:after|afterwards?|next|following)\b", text, re.I))
                    cite = boundary_citation(latest_citations or latest_metadata, after=after)
                    if cite:
                        focus = focus_from_citation(
                            cite, state["latest"]["text"] if state["latest"] else "",
                            metadata_only=not latest_citations)
                if time_reference and not reset_scope and not described_anchor:
                    if latest_citations:
                        cite = contiguous_anchor(latest_citations) or boundary_citation(latest_citations, after=True)
                        if cite:
                            focus = focus_from_citation(cite, state["latest"]["text"] if state["latest"] else "")
                    elif latest_metadata:
                        cite = boundary_citation(latest_metadata, after=True)
                        if cite:
                            focus = focus_from_citation(cite, state["latest"]["text"] if state["latest"] else "",
                                                        metadata_only=True)
                if pronoun and not anchor and focus and not implicit_direction and len(latest_citations) > 1:
                    cite = boundary_citation(latest_citations, after=True)
                    if cite:
                        focus = cite
        if summary_requested:
            with self.store.connect() as db:
                message, items, links, mode = conversation_summary(db, conversation, snapshot)
            checks, evaluation_trace, reviewed_moments, extras = [], None, [], {}
        else:
            if require_ready and not described_anchor and (focused or not cloud and FOLLOW_UP.search(text)):
                from .readiness import require_conversation

                require_conversation(self.engine, snapshot["ids"])
            checks = []
            evaluation_trace = None
            reviewed_moments = []
            extras = {}
            if (not reset_scope and not described_anchor
                    and (focused or implicit_direction or (focus and DIRECTION.search(text))
                         or not cloud and FOLLOW_UP.search(text))):
                from .answer_snapshot import original_stats, scope_snapshot, validator

                ids = convo["video_ids"] or None
                with self.store.connect() as before:
                    before.execute("BEGIN")
                    scope_snapshot(before, project, ids)
                    assets = original_stats(before, snapshot["ids"])
                    if implicit_direction and not focus:
                        wording = ("Which passage do you mean? Choose a citation from the previous answer."
                                   if latest_citations or latest_metadata else
                                   "Which moment do you mean? Add a citation or describe the moment to inspect.")
                        message, items, links, mode = wording, [], [], "clarify"
                    elif focused:
                        message = (focus.get("point_text", focus["text"]) if focus else
                                   "Choose a citation from a current answer to identify the point or moment.")
                        items, links, mode = ([focus] if focus else []), [], (
                            "indexed_followup" if focus else "clarify")
                        if focus and point and point[0].lower().endswith("point") and convo["include_speech"]:
                            continuation = continue_cited_utterance(before, focus)
                            if continuation:
                                items.extend(continuation)
                                follow = " ".join(item["text"] for item in continuation)
                                message = f"That point continues in the next lines: “{follow}”"
                    else:
                        message, items, links, mode = answer_turn(self.engine, convo, text, focus, snapshot["ids"],
                                                                  cancelled, extras=extras)
                    checked = items + ([focus] if focus and focus.get("evidence") else [])
                    checks.append(validator(before, project, ids, checked, [], convo["include_speech"], None, assets))
            else:
                effective_query = text
                previous_topic = state["previous_topic_query"]
                if context_dependent and not topic_switch and previous_topic:
                    previous_topic = previous_topic.strip()
                    if previous_topic.casefold() != text.casefold():
                        effective_query = contextual_query(previous_topic, text)
                result = converse(self.engine, project, convo["video_ids"] or None, effective_query,
                                  convo["include_speech"], cloud, cancelled, focus=focus,
                                  observe_validation=checks.append, require_ready=require_ready,
                                  longer_budget=longer_budget)
                grounded_abstention = (result.get("outcome") == "insufficient_evidence"
                                       and not result.get("failures"))
                if (strict_cloud and cloud and not grounded_abstention
                        and result.get("outcome") != "clarification_required"
                        and not result.get("completed_empty_visual_search")
                        and not synthesis_fallback(result)
                        and (execution := result.get("execution")) and execution["mode"] == "local"):
                    raise HybridUnavailable(execution, result)
                message, items, links, mode = result["answer"], result["findings"], [], result["mode"]
                extras = {key: result[key] for key in ("ranges", "notice", "uncertainty", "attempts",
                                                      "provider_usage", "elapsed_seconds", "failures",
                                                      "claim_diagnostics", "ranking", "knowledge_context", "outcome",
                                                      "editorial_review", "evidence_plan", "synthesis_packets",
                                                      "event_candidate_batches", "execution", "diagnostics",
                                                      "heavy_synthesis")
                          if key in result}
                extras["cited_points"] = [dict(text=claim["text"], labels=[ref[1:] for ref in claim["refs"]])
                                          for claim in result.get("claims", [])]
                if (self.engine.settings.cloud and mode == self.engine.settings.provider
                        and global_event_request(text)
                        and result.get("evidence_plan", {}).get("execution", {}).get("tool") == "events"):
                    reviewed_moments = [row for row in items if row.get("sequence_phase") == "During"
                                        and row.get("event_index") is not None]
                evaluation_trace = result.get("evaluation_trace")
        if cancelled.is_set():
            raise TurnChanged("The request was cancelled before saving the turn.")
        progress("saving")
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = conversation_row(db, project, conversation)
            ended = coverage_snapshot(db, current)
            latest = db.execute("SELECT COALESCE(MAX(turn),0) FROM conversation_turn WHERE conversation=?",
                                (conversation,)).fetchone()[0]
            if latest != prior:
                raise TurnChanged("Another message arrived first. Reload the conversation and retry.")
            if (ended["material"] != snapshot["material"] or any(current[k] != convo[k]
                                                             for k in ("scope", "video_ids", "include_speech"))):
                raise TurnChanged("The scoped index changed while answering. Retry with the latest evidence.")
            for validate in checks:
                validate(db)
            citations = []
            seen = set()
            for item in items:
                for candidate in item.get("citations") or [item]:
                    units = candidate.get("support_units", []) if item.get("citations") else []
                    for unit in units or [candidate]:
                        clipped = candidate
                        if units:
                            start, end = unit["start"], unit["end"]
                            refs = [ref for ref in candidate["evidence"] if
                                    (start <= ref["time"] < end if ref["kind"] == "frame"
                                     else start <= ref["start"] < ref["end"] <= end)]
                            clipped = candidate | dict(start=start, end=end, evidence=refs)
                        key_parts = (clipped["video_id"], clipped["id"], clipped["start"], clipped["end"],
                                     clipped.get("label"))
                        if key_parts not in seen and (cite := normalized_citation(
                            db, clipped, ended["ids"], convo["include_speech"]
                        )):
                            citations.append(cite)
                            seen.add(key_parts)
            if items and not citations:
                message, links = "The current index has no playable evidence references for this result.", []
            message, removed_markers = normalize_citation_labels(message, citations)
            if removed_markers:
                extras["notice"] = " ".join(filter(None, (
                    extras.get("notice"),
                    "Removed citation markers that did not match playable evidence.")))
            recommendations = [
                item["recommended_clip"] | {"title": item.get("title", item["answer"]), "description": item["answer"]}
                | {field: item[field] for field in ("hook", "hook_kind", "why", "payoff", "editorial_status")
                   if item.get(field)}
                for item in items if item.get("recommended_clip")]
            if reviewed_moments:
                extras["discovered_moments"] = [
                    cite for item in reviewed_moments
                    if (cite := normalized_citation(db, item, ended["ids"], convo["include_speech"]))
                ]
            response = dict(answer=message, mode=mode, citations=citations, recommendations=recommendations,
                            **extras, relationships=[
                {name: link[name] for name in ("kind", "state", "chronology", "explanation", "uncertainty")}
                for link in links[:MAX_CITATIONS]])
            if request_key:
                ended["request_digest"] = request_digest
            if cancelled.is_set():
                raise TurnChanged("The request was cancelled before saving the turn.")
            db.execute("""INSERT INTO conversation_turn(conversation,turn,user_text,assistant,snapshot,request_key)
                          VALUES (?,?,?,?,?,?)""", (conversation, prior+1, text, encode(response), encode(ended), request_key))
            if streaming:
                db.execute("""UPDATE conversation_stream_request SET state='complete',error=NULL,updated=CURRENT_TIMESTAMP
                              WHERE conversation=? AND request_key=?""", (conversation, request_key))
            row = db.execute("SELECT * FROM conversation_turn WHERE conversation=? AND turn=?",
                             (conversation, prior+1)).fetchone()
            turn = public_turn(db, row, ended)
            if evaluation_trace is not None:
                turn["assistant"]["evaluation_trace"] = evaluation_trace
            return turn
