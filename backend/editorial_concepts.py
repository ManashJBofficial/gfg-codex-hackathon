"""Create editorial concepts from cuts whose evidence has already been contained."""
import re

from .config import encode
from .conversation_knowledge import contained_cut_evidence
from .conversation_relevance import topics
from .reasoner import array_of, object_schema, short_text, choice, invalid_field
from .production_planning import PAYOFF, duration_bounds

CONCEPT = object_schema(dict(id=short_text(8), title=short_text(110), description=short_text(500),
                             why=short_text(360), hook=short_text(180)))
CONCEPTS = object_schema(dict(concepts=array_of(CONCEPT, 6)))
MAX_REVIEW_REFS = 12
VERDICT = object_schema(dict(id=short_text(8), supported=choice([True, False], kind="boolean"),
                             duplicate_of=short_text(8), refs=array_of(short_text(8), MAX_REVIEW_REFS)))
# Validate the response envelope first and each verdict before publication.
REVIEW = object_schema(dict(verdicts=array_of({}, 6)))


def cut_packet(store, rows, speech, context_bytes=None):
    packet = {}
    with store.connect() as db:
        for i,row in enumerate(rows,1):
            cut = row.get("recommended_clip")
            if not cut:
                continue
            citations=[cite for cite in row.get("citations", []) if contained_cut_evidence(cut,cite)]
            lines=[]
            if speech and any(ref["kind"]=="transcript" for c in citations for ref in c["evidence"]):
                if row.get("duration_window"):
                    # Include the entire indexed transcript of the chosen track inside this cut.
                    # Never silently review only the opening 32 entries of a long clip.
                    lines=[dict(item) for item in db.execute("""SELECT id,track,start,end,text FROM transcript
                        WHERE source=? AND track=? AND start>=? AND end<=? AND end>start ORDER BY start,end,id""",
                        (cut["video_id"],row["clip_track"],cut["start"],cut["end"]))]
                else:
                    lines=[dict(item) for item in db.execute("""SELECT id,track,start,end,text FROM transcript
                        WHERE source=? AND start>=? AND end<=? ORDER BY start,end,id LIMIT 32""",
                        (cut["video_id"],cut["start"],cut["end"]))]
            visuals=[dict(text=c["answer"], start=c["start"], end=c["end"], evidence=[
                ref for ref in c["evidence"] if ref["kind"] == "frame"])
                     for c in citations if c["kind"] in {"verified_event","sampled_frame_observation"}
                     and any(ref["kind"]=="frame" for ref in c["evidence"])]
            if lines or visuals:
                item = dict(
                    transcript=[line | {"ref": f"T{j}"}
                                for j, line in enumerate(lines, 1)],
                    visual=[visual | {"ref": f"V{j}"} for j, visual in enumerate(visuals, 1)],
                )
                if row.get("duration_window"):
                    # Leave space for instructions and the generated concepts in the second call.
                    # A complete packet that does not fit is skipped, not truncated.
                    cap = max(0, int(context_bytes or 48000)-6000)
                    if len(encode(packet | {f"C{i}":item}).encode("utf-8")) > cap:
                        continue
                packet[f"C{i}"] = item
    return packet


_DURATION = re.compile(r"\bfor (?:\d+ |several |many |a few )?(?:days?|weeks?|months?|years?|decades?)\b", re.I)


def grounded_hook(hook, cut):
    """Remove promotional duration qualifiers missing from the cut evidence."""
    text = " ".join(item["text"] for lane in cut.values() for item in lane).casefold()
    hook = _DURATION.sub(lambda match: match[0] if re.search(
        r"\b" + re.escape(match[0].casefold()) + r"\b", text) else "", hook)
    return re.sub(r"\s+([?!,])", r"\1", " ".join(hook.split()))


def duration_batches(store, rows, speech, context_bytes, *, max_batch=3):
    """Pack complete cuts, without dropping a cut merely because another filled the packet.

    The aliases are relative to the yielded rows. Oversized individual packets are
    omitted rather than truncated. No candidate crosses a source or time boundary.
    """
    cap = max(0, int(context_bytes or 48000) - 6000)
    batch, packet = [], {}
    for row in rows:
        item = cut_packet(store, [row], speech, context_bytes).get("C1")
        if not item:
            continue
        candidate = packet | {f"C{len(batch)+1}": item}
        if batch and (len(batch) >= max_batch or len(encode(candidate).encode("utf-8")) > cap):
            yield batch, packet
            batch, packet = [], {}
            candidate = {"C1": item}
        if len(encode(candidate).encode("utf-8")) <= cap:
            batch.append(row)
            packet = candidate
    if batch:
        yield batch, packet


def editorial_count_notice(requested, returned, reviewed):
    if returned == requested and reviewed:
        return ""
    qualifier = "reviewed clips" if reviewed else "unreviewed indexed candidates"
    if returned < requested:
        return (f"Returned {returned} of {requested} requested {qualifier}. "
                "The remaining clips could not be established within the current search and verification limits.")
    return ""


def cut_identity(row):
    cut = row.get("recommended_clip")
    return (cut["video_id"], cut["start"], cut["end"]) if cut else None


def final_clips(concepts, sources, requested, *, execution=None, spec=None, bounds=None, rejected=()):
    """Check the published intervals, after editorial review and deduplication."""
    selected = []
    if execution and execution.count_max is not None:
        requested = min(requested, execution.count_max)
    timing = execution.timing if execution else {}
    each_min, each_max, _ = duration_bounds(timing, "each")
    total_min, total_max, _ = duration_bounds(timing, "total")
    denied = set(rejected)
    total = 0
    for row in concepts:
        if len(selected) >= requested:
            break
        identity = cut_identity(row)
        if row.get("editorial_status") != "in_cut_semantically_reviewed" or identity is None or identity in denied:
            continue
        sid, start, end = identity
        if sid not in sources or row["video_id"] != sid or not 0 <= start < end <= sources[sid]["duration"]:
            continue
        if spec is not None and not spec.accepts(start, end, sources[sid]["duration"]):
            continue
        length = end-start
        if length < each_min or each_max is not None and length > each_max:
            continue
        if bounds is not None:
            lo, hi = bounds(sources[sid])
            if not lo <= start < end <= hi:
                continue
        if total_max is not None and total+length > total_max:
            continue
        if any(sid == other and start < right and left < end
               for other, left, right in map(cut_identity, selected)):
            continue
        if execution and execution.distinct and not distinct_editorial(row, selected):
            continue
        selected.append(row)
        total += length
    order = {sid: i for i, sid in enumerate(sources)}
    selected.sort(key=lambda row: (order[row["recommended_clip"]["video_id"]], row["recommended_clip"]["start"]))
    required = (execution.count or execution.count_min or requested) if execution else requested
    return selected, total, len(selected) >= required and total >= total_min


def review_counts(candidates, concepts, rejected, selected):
    """Keep editorial review status separate from recommendations and plan fit."""
    eligible = {cut_identity(row) for row in candidates} - {None}
    verified = {cut_identity(row) for row in concepts} - {None}
    rejected = set(rejected) & eligible
    return dict(verified=len(verified-rejected), rejected=len(rejected),
                unreviewed=len(eligible-verified-rejected), selected=len(selected))


def reviewed_verdicts(response, ideas, packet, schema, *, payoff_required, known_ideas=None):
    entries, invalid = {}, {}
    known_ideas = ideas if known_ideas is None else known_ideas
    for verdict in response["verdicts"]:
        alias = verdict.get("id") if isinstance(verdict, dict) else None
        if not isinstance(alias, str) or alias not in ideas:
            continue
        if alias in entries or alias in invalid:
            entries.pop(alias, None)
            invalid[alias] = "duplicate_verdict"
            continue
        field = invalid_field(verdict, schema, "verdict")
        if field or type(verdict.get("supported")) is not bool:
            invalid[alias] = field or "verdict.supported must be boolean"
            continue
        allowed = {item["ref"] for lane in packet[alias].values() for item in lane}
        refs, payoff = verdict["refs"], verdict.get("payoff_refs", [])
        duplicate = verdict["duplicate_of"]
        if (len(set(refs)) != len(refs) or len(set(payoff)) != len(payoff)
                or not set(refs) <= allowed or not set(payoff) <= set(refs)
                or duplicate and (duplicate not in known_ideas or duplicate == alias)
                or verdict["supported"] and (not refs or payoff_required and not payoff)):
            invalid[alias] = "invalid_in_cut_refs_or_duplicate"
            continue
        entries[alias] = verdict
    return entries, {alias: invalid.get(alias, "missing_verdict") for alias in ideas if alias not in entries}


def concept_rows(store, rows, query, limit, speech, invoke, *, context_bytes=None, packet=None, episode=False,
                 repair_review=None):
    if packet is None:
        packet=cut_packet(store,rows,speech,context_bytes)
    if not packet:
        return [],[]
    closing_cuts = [alias for i, row in enumerate(rows, 1) if row.get("terminal")
                    and (alias := f"C{i}") in packet]
    chronology = (" Cuts " + ", ".join(closing_cuts) + " are sampled from the ends of their source "
                  "recordings. A display normally used for starting a session can appear at the end of a "
                  "recording. Describe the visible display without claiming that someone began or quit "
                  "unless the sampled evidence actually shows that action." if closing_cuts else "")
    duration_aware = any(row.get("duration_window") for row in rows)
    payoff_required = bool(PAYOFF.search(query))
    payoff_guidance = ("The user explicitly requires a payoff. A topic introduction, static image or promise "
                       "of a later result is insufficient. State the actual in-cut payoff; omit a cut with no payoff. "
                       if payoff_required else "")
    episode_guidance = ("Treat each clip as a distinct beat in the requested narrative. Favor setup, meaningful "
                        "developments, decisions or outcomes over filler. Explain its contribution without asserting "
                        "continuity or causal links to other cuts unless the supplied evidence establishes them. "
                        if episode else "")
    concept_schema = CONCEPTS
    verdict_schema = VERDICT
    if payoff_required:
        concept_schema = object_schema(dict(concepts=array_of(
            object_schema(CONCEPT["properties"] | {"payoff": short_text(280)}), 6)))
        verdict_schema = object_schema(VERDICT["properties"] |
                                       {"payoff_refs": array_of(short_text(8), MAX_REVIEW_REFS)})
    length_guidance = ("These continuous clips have explicit length constraints already checked locally. "
        "Assess the complete indexed speech, not just the opening. Reject disconnected topic changes, filler, "
        "missing setup or unresolved payoff that make the segment unsuitable as a standalone clip. "
        "Do not claim audiovisual continuity from speech alone. " if duration_aware else "")
    draft=invoke(
        ("Write engaging editorial concepts for up to the requested number of these continuous cuts. "
         if duration_aware else "Write engaging short-form editorial concepts for up to the requested number of these continuous cuts. ") + length_guidance +
        "Choose different discussions or events, not merely different quotations from the same topic. "
        "When the request compares subjects or recordings, select a cut for each supported side. "
        "If the request asks for different parts, prefer meaningfully separated relevant cuts using their source times. "
        "Do not fill the requested count with weak or repetitive examples. "
        "Each concept must use one supplied cut ID. Give a short human-written title (not an ASR fragment), "
        "a description of what actually happens in that cut, including setup and payoff when both are present, "
        "a specific subjective explanation of viewer appeal, "
        "and a short written opening hook phrased as a question without presupposing unrecorded facts. "
        "Do not infer a speaker’s thoughts, a precise timeline, a role, or an outcome from implication. "
        "Keep each description and rationale to at most two short sentences. Ground every factual implication inside its own cut. Do not promise missing context, consequences or quotes. "
        "A payoff should answer the hook or resolve the central beat of the same story. "
        "Omit weak ideas. Use only the contained evidence attached to that ID. "
        + chronology + payoff_guidance + episode_guidance +
        f"Count: {limit}. Request: {encode(query)}. In-cut evidence: {encode(packet)}",
        concept_schema, max(880, 500*min(limit, len(packet))) if duration_aware else 880, "editorial_concept")
    ideas={}
    for idea in draft["concepts"]:
        alias=idea["id"]
        if alias in packet and alias not in ideas and all(idea[key].strip() for key in ("title", "description", "why", "hook")) \
                and (not payoff_required or idea["payoff"].strip()) \
                and idea["hook"].strip().endswith("?") and not idea["hook"].lstrip().startswith(('"', '“', '”')):
            ideas[alias] = idea | {"hook": grounded_hook(idea["hook"], packet[alias])}
    if not ideas:
        return [],[]
    review_instructions = (
        "Verify each proposed concept using only the evidence inside its own cut ID. " + length_guidance +
        "Reject cuts that do not answer the requested subject or that offer only an unrelated adjacent moment. "
        "Reject a payoff from a different topic, even if it occurs inside the same cut. "
        "Mark supported false if any factual assertion or promise in the title, description, hook or rationale "
        "is unsupported, or if the hook is presented as recorded speech. A clearly subjective viewer appeal is allowed. "
        "Reject even minor invented details, including thoughts, precise timing, roles, or later outcomes. "
        "Reject generic mechanical rationales about evidence or timestamps. "
        + chronology + payoff_guidance + episode_guidance +
        ("For supported concepts, payoff_refs must cite the specific in-cut evidence establishing the payoff. "
         "Include those same IDs in refs. " if payoff_required else "") +
        f" Return at most {MAX_REVIEW_REFS} distinct refs per verdict. Cite the minimum sufficient set "
        "for every factual assertion. Omit background lines. If that limit cannot cover every assertion, return "
        "supported false. Never omit necessary citations to fit. "
        "If two supported concepts repeat substantially the same discussion or event, set duplicate_of to the preferred "
        "other ID on the weaker item. Otherwise use an empty duplicate_of. Return one verdict per concept. "
        f"Fields per verdict: id, supported (boolean), duplicate_of, refs{', payoff_refs' if payoff_required else ''}. "
        f"Request: {encode(query)}. ")

    def review_prompt(items):
        return f"Concepts: {encode(items)}. In-cut evidence: {encode({alias:packet[alias] for alias in items})}"

    reviewed = invoke(review_instructions + review_prompt(ideas), REVIEW, max(380, 220*len(ideas)),
                      "editorial_containment_review")
    verdicts, invalid = reviewed_verdicts(reviewed, ideas, packet, verdict_schema, payoff_required=payoff_required)
    accepted_count = sum(verdict["supported"] and not verdict["duplicate_of"] for verdict in verdicts.values())
    if invalid and repair_review and accepted_count < limit:
        items = {alias: ideas[alias] for alias in invalid}
        repaired = repair_review(review_instructions + "Review only these invalid or missing verdicts. "
                                 + encode(invalid) + ". " + review_prompt(items), REVIEW, max(380, 220*len(items)))
        if repaired is not None:
            recovered, invalid = reviewed_verdicts(repaired, items, packet, verdict_schema,
                                                   payoff_required=payoff_required, known_ideas=ideas)
            verdicts.update(recovered)
    published, skipped=[],[]
    for alias,idea in ideas.items():
        verdict=verdicts.get(alias,{})
        if not verdict:
            skipped.append(dict(cut_id=alias, cut=cut_identity(rows[int(alias[1:])-1]),
                                state="unreviewed", reason=invalid.get(alias, "missing_verdict")))
            continue
        packet_refs = {e["ref"]: e for lane in packet[alias].values() for e in lane}
        refs = verdict.get("refs", [])
        if not verdict["supported"] or verdict["duplicate_of"]:
            skipped.append(dict(cut_id=alias, cut=cut_identity(rows[int(alias[1:])-1]),
                                reason="duplicate_topic" if verdict.get("duplicate_of") else "in_cut_support_unverified"))
            continue
        row=rows[int(alias[1:])-1]
        cut = row["recommended_clip"]
        citations = {cite["id"]: cite for cite in row["citations"] if contained_cut_evidence(cut, cite)}
        supporting = {}
        for ref in refs:
            item = packet_refs[ref]
            if ref.startswith("T"):
                transcript = {key: item[key] for key in ("id", "track", "start", "end", "text")}
                citations[item["id"]] = dict(id=item["id"], video_id=cut["video_id"], kind="transcript",
                                             start=item["start"], end=item["end"], answer=item["text"],
                                             evidence=[transcript | {"kind": "transcript"}])
                supporting[item["id"]] = transcript | {"kind": "transcript"}
            else:
                supporting.update((frame["id"], frame) for frame in item.get("evidence", [])
                                  if cut["start"] <= frame["time"] < cut["end"])
        if not supporting:
            skipped.append(dict(cut_id=alias, cut=cut_identity(row), reason="missing_cut_evidence"))
            continue
        published.append(row | dict(title=idea["title"],answer=idea["description"],why=idea["why"],
                                    citations=list(citations.values()),
                                    recommended_clip=cut | {"evidence": list(supporting.values())},
                                    hook=idea["hook"],angle="",hook_kind="editorial_copy",
                                    editorial_status="in_cut_semantically_reviewed",
                                    **({"payoff": idea["payoff"]} if payoff_required else {})))
    return published[:limit],skipped


def distinct_editorial(candidate, selected):
    cut=candidate.get("recommended_clip")
    if not cut:
        return True
    footprint=topics(" ".join(beat.get("text","") for beat in candidate.get("clip_beats", [])) or candidate["answer"])
    for old in selected:
        prior=old.get("recommended_clip")
        if not prior or prior["video_id"]!=cut["video_id"]:
            continue
        older=topics(" ".join(beat.get("text","") for beat in old.get("clip_beats", [])) or old["answer"])
        shared=len(footprint & older)
        near=max(cut["start"],prior["start"])-min(cut["end"],prior["end"])<=30_000_000
        if shared>=2 and (shared>=.42*max(1,min(len(footprint),len(older))) or near):
            return False
    return True
