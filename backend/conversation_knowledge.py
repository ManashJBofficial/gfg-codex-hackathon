"""Request-local representation of persisted, scoped video knowledge."""
from collections import defaultdict, deque
from pathlib import Path
import re

from .config import encode
from .conversation_context import PHASES, saved_context
from .grounded_evidence import normalized_claim, salient_words
from .project_facts import REQUIREMENT


KNOWLEDGE_VERSION = "episode-evidence-v1"
IMPORTANT = {"episode_activity": 4, "episode_discussion": 3, "episode_objectives": 4,
             "episode_outcomes": 4, "episode_events": 2, "verified_event": 3, "sampled_frame_observation": 3}


def with_phase(row, source):
    phase = min(2, ((row["start"] + row["end"]) * 3 // 2) // max(1, source["duration"]))
    return row | {"phase": PHASES[phase]}


def row_identity(row):
    return (row["video_id"], row["start"], row["end"], row["kind"], normalized_claim(row["answer"]),
            tuple(sorted(ref["id"] for ref in row["evidence"])))


def knowledge_context(store, sources, rows, speech, query, max_bytes, *, editorial=False, links=(),
                      include_summaries=True, overview_digest=False):
    """Fit complete episode evidence first, with whole-scope coverage when branches must be selected."""
    numbers = {sid: index for index, sid in enumerate(sources, 1)}
    summaries = []
    for sid, source in sources.items():
        overview, _ = saved_context(store, source, speech) if include_summaries else ({}, {})
        summaries.append(dict(video=numbers[sid], title=Path(source["path"]).name, duration_us=source["duration"],
                              overview=overview.get("overview", "")[:800] if overview_digest else overview.get("overview", ""),
                              uncertainty=overview.get("uncertainty", "")[:200] if overview_digest else overview.get("uncertainty", "")))
    unique = {}
    for row in rows:
        unique.setdefault(row_identity(row), row)
    rows = list(unique.values())
    groups = {(row["video_id"], row["episode_start"]) for row in rows if "episode_start" in row}

    def serialize(chosen, summaries):
        aliases, packet, support_names, supports, episodes = {}, {}, {}, {}, {}
        ordered = sorted(chosen, key=lambda r: (numbers[r["video_id"]], r["start"], r["kind"], r["end"]))
        identities = {}
        for i, row in enumerate(ordered, 1):
            alias = f"E{i}"
            aliases[alias] = row | {"editorial": True} if editorial else row
            identities[row_identity(row)] = alias
            sid = row["video_id"]
            entry = dict(v=numbers[sid], t=[row["start"], row["end"]], k=row["kind"], text=row["answer"])
            if row.get("status"):
                entry["status"] = row["status"]
            if row.get("uncertainty") and "episode_start" not in row:
                entry["uncertain"] = row["uncertainty"]
            if row.get("support_units") and not overview_digest:
                unit_ids = []
                for unit in row["support_units"]:
                    identity = (sid, unit["kind"], unit["id"])
                    name = support_names.get(identity)
                    if name is None:
                        name = f"S{len(supports) + 1}"
                        support_names[identity] = name
                        supports[name] = [numbers[sid], unit["start"], unit["end"], unit["kind"], unit["text"]]
                    unit_ids.append(name)
                entry["support"] = list(dict.fromkeys(unit_ids))
            elif (row.get("support_text") or row.get("context_text")) and not overview_digest:
                entry["excerpt"] = row.get("support_text") or row["context_text"]
            if row["kind"] == "episode_objectives" and REQUIREMENT.search(
                row["answer"] + " " + row.get("support_text", "")
            ):
                entry["requirement_discussed"] = True
            packet[alias] = entry
            if "episode_start" in row:
                group = episodes.setdefault((sid, row["episode_start"]), dict(
                    v=numbers[sid], t=[row["episode_start"], row.get("episode_end", row["end"])],
                    title=row["episode"], uncertain=row.get("uncertainty", ""), refs=[]))
                group["refs"].append(alias)
        relationships = [[identities[left], identities[right], kind, state] for left, right, kind, state in links
                         if left in identities and right in identities]
        nav = dict(schema=KNOWLEDGE_VERSION, videos=summaries,
                   episodes=sorted(episodes.values(), key=lambda episode: (episode["v"], episode["t"][0])),
                   editorial_candidates=[alias for alias, row in aliases.items() if row.get("ranking_candidate")],
                   support=supports,
                   support_fields=["video", "start_us", "end_us", "modality", "excerpt"],
                   relationships=relationships)
        size = len(encode(nav).encode("utf-8")) + len(encode(packet).encode("utf-8"))
        return aliases, packet, nav, size

    chosen_summaries = summaries
    result = serialize(rows, summaries)
    summaries_shortened = False
    # Keep request instructions and the question outside the data budget. A small configured
    # budget keeps a short identifying overview for each authorized source before selecting claims.
    # Leave headroom for the answer instructions and question envelope on
    # normal conversational budgets while preserving the compact fixture budget.
    reserve = 2048 + (4096 if max_bytes >= 32_000 else 0)
    if 4096 < max_bytes < 32_000:
        reserve = min(4096, max(2048, max_bytes // 2))
    data_budget = max(0, max_bytes - reserve)
    if result[3] > data_budget:
        if serialize([], summaries)[3] > data_budget // 2:
            summaries_shortened = True
            length = max(0, data_budget // max(1, len(sources) * 8) - 110)
            chosen_summaries = [dict(video=row["video"], title=row["title"][:80], duration_us=row["duration_us"],
                                     overview=row["overview"][:length], uncertainty=row["uncertainty"][:80])
                                for row in summaries]
        terms = salient_words(query)
        lanes = defaultdict(list)
        for row in rows:
            lanes[row["video_id"], row.get("phase"), row.get("mixed_role")].append(row)
        queues = deque(deque(sorted(lane, key=lambda row: (
            -(len(terms & salient_words(row["answer"])) + IMPORTANT.get(row["kind"], 0)),
            row["start"], row["end"]))) for lane in lanes.values())
        ranked = []
        while queues:
            queue = queues.popleft()
            ranked.append(queue.popleft())
            if queue:
                queues.append(queue)
        left, right = 0, len(ranked)
        result = serialize([], chosen_summaries)
        while left <= right:
            middle = (left + right) // 2
            candidate = serialize(ranked[:middle], chosen_summaries)
            if candidate[3] <= data_budget:
                result, left = candidate, middle + 1
            else:
                right = middle - 1
    aliases, packet, nav, size = result
    included = {(r["video_id"], r["episode_start"]) for r in aliases.values() if "episode_start" in r}
    by_source = set(row["video_id"] for row in aliases.values())
    provenance_bytes = len(encode(rows).encode("utf-8"))
    metrics = dict(schema=KNOWLEDGE_VERSION, bytes=size, estimated_tokens=max((size + 3) // 4, len(
        re.findall(r"\w+|[^\w\s]", encode([nav, packet])))), budget_bytes=max_bytes,
        local_records_bytes=provenance_bytes, available_rows=len(rows), included_rows=len(aliases),
        available_episodes=len(groups), included_episodes=len(included),
        omitted_episodes=len(groups - included), omitted_rows=len(rows) - len(aliases),
        available_relationships=len(links), included_relationships=len(nav["relationships"]),
        sources_without_citations=len(sources) - len(by_source), summaries_shortened=summaries_shortened,
        over_budget=size > data_budget,
        source_versions=[dict(video_id=sid, revision=s["revision"], context_version=s["context_version"])
                         for sid, s in sources.items()])
    return aliases, packet, nav, metrics


def playback_segments(rows):
    """Keep individual citations independently playable, including across videos."""
    segments = {}
    for row in rows:
        units = row.get("support_units") or [row]
        for unit in units:
            key = (row["video_id"], unit["start"], unit["end"])
            segment = segments.setdefault(key, dict(video_id=key[0], start=key[1], end=key[2], labels=[]))
            label = row.get("label")
            if label and label not in segment["labels"]:
                segment["labels"].append(label)
    return list(segments.values())


def recommended_clip(rows, principal_video, maximum=60_000_000, *, target="", headline=""):
    """Pick one continuous cut within the cited source instead of listing each support span."""
    spans = sorted((part for part in playback_segments(rows)
                    if part["video_id"] == principal_video and 0 < part["end"] - part["start"] <= maximum),
                   key=lambda part: (part["start"], part["end"]))
    if not spans:
        return None
    # Score the actual cut rather than every interval's shared episode label.
    from .conversation_relevance import topics

    primary = topics(headline)
    query_terms = topics(target) | primary
    support = defaultdict(set)
    for row in rows:
        if row["video_id"] != principal_video:
            continue
        units = row.get("support_units") or [row]
        for unit in units:
            support[unit["start"], unit["end"]].update(
                query_terms & topics(unit.get("text") or unit.get("answer", "")))
    frequencies = defaultdict(int)
    for terms in support.values():
        for term in terms:
            frequencies[term] += 1
    best = None
    quality = (-1, -1, -1, -1)
    for i, part in enumerate(spans):
        end, labels = part["end"], list(part["labels"])
        covered = set()
        for j, following in enumerate(spans[i:], 1):
            candidate_end = max(end, following["end"])
            if following["start"] > end + 3_000_000 or candidate_end - part["start"] > maximum:
                break
            end = candidate_end
            labels = list(dict.fromkeys(labels + following["labels"]))
            covered.update(support[following["start"], following["end"]])
            strength = sum(1 / frequencies[term] for term in covered)
            primary_strength = sum(1 / frequencies[term] for term in covered & primary)
            score = ((primary_strength, strength, len(labels), -end + part["start"])
                     if query_terms else (len(labels), j, 0, 0))
            if score > quality:
                quality = score
                best = dict(video_id=principal_video, start=part["start"], end=end, labels=labels)
    return best if not query_terms or (quality[1] > 0 and (not primary or quality[0] > 0)) else None


def contextual_cut(store, cut, row):
    """Select a continuous spoken cut with nearby topic-bearing turns."""
    from .conversation_relevance import topics

    if not cut or not any(ref.get("kind") == "transcript" for item in row.get("citations", [row])
                          for ref in item.get("evidence", [])):
        return cut
    sid, start, end = cut["video_id"], cut["start"], cut["end"]
    terms = topics(row["answer"]) | topics(row.get("title", "")) | topics(row.get("hook", ""))
    with store.connect() as db:
        lines = db.execute("""SELECT start,end,text FROM transcript WHERE source=? AND start>=?
            AND end<=? AND end>start ORDER BY start,end,id LIMIT 100""",
            (sid, max(0,start-28_000_000), end+28_000_000)).fetchall()
    anchors = [line for line in lines if line["start"]<end and start<line["end"]]
    if not anchors or not terms:
        return cut
    left, right = anchors[0]["start"], anchors[-1]["end"]
    for direction in (1, -1):
        flank = ([line for line in lines if line["start"]>=right] if direction>0 else
                 [line for line in reversed(lines) if line["end"]<=left])
        edge = right if direction>0 else left
        accepted = edge
        for line in flank:
            near, far = (line["start"],line["end"]) if direction>0 else (line["end"],line["start"])
            if abs(near-edge)>3_500_000 or abs(far-(left if direction>0 else right))>60_000_000:
                break
            edge = far
            if terms & topics(line["text"]):
                accepted = far
            if abs(edge-accepted)>10_000_000:
                break
        if direction>0:
            right = accepted
        else:
            left = accepted
    if not 0 < right-left <= 60_000_000:
        return cut
    return cut | dict(start=left, end=right, selection_basis="contiguous_topic_context")


def contained_cut_evidence(clip, citation):
    if citation["video_id"] != clip["video_id"] or not (
        clip["start"] <= citation["start"] < citation["end"] <= clip["end"]
    ):
        return False
    refs = citation.get("evidence", [])
    return bool(refs) and all(
        clip["start"] <= ref["time"] < clip["end"] if ref["kind"] == "frame"
        else clip["start"] <= ref["start"] < ref["end"] <= clip["end"]
        for ref in refs
    )


def ground_cut(store, row, clip):
    """Publish only editorial beats that can be located inside the actual cut."""
    from .conversation_relevance import topics

    if not clip:
        return row | dict(hook="", angle="", why="Supporting evidence is available for review.",
                          clip_review="no_playable_cut")
    source_beats = row.get("source_beats", [])
    if source_beats:
        refs = {ref["id"]:ref for ref in row["evidence"] if ref["kind"]=="transcript"}
        verified = []
        for beat in source_beats:
            ref = refs.get(beat["id"])
            if not ref or not clip["start"] <= ref["start"] < ref["end"] <= clip["end"] or ref["text"] != beat["text"]:
                break
            verified.append(beat | {"evidence_id":ref["id"]})
        if len(verified)==len(source_beats):
            excerpts = list({beat["id"]:beat for beat in verified}.values())
            evidence = [dict(id=b["id"],video_id=clip["video_id"],kind="transcript",start=b["start"],end=b["end"],
                             answer=b["text"],evidence=[refs[b["id"]]]) for b in excerpts]
            return row | dict(answer="In the suggested cut: "+" / ".join("“"+b["text"]+"”" for b in excerpts),
                              title="Conversation excerpt", hook="", angle="",
                              why="A continuous exchange that lets viewers hear the participants’ own account.",
                              clip_review="in_cut_transcript",clip_beats=verified,citations=evidence,
                              segments=playback_segments(evidence))
    has_speech = any(ref.get("kind") == "transcript" for item in row.get("citations", [row])
                     for ref in item.get("evidence", []))
    words = []
    if has_speech:
        with store.connect() as db:
            words = [dict(line) for line in db.execute("""SELECT id,track,start,end,text FROM transcript
            WHERE source=? AND start>=? AND end<=? AND end>start ORDER BY start,end,id LIMIT 100""",
            (clip["video_id"],clip["start"],clip["end"]))]
    desired=topics(row["answer"]) | topics(row.get("title","")) | topics(row.get("hook",""))
    matching=[line for line in words if len(line["text"].split())>=4 and topics(line["text"]) & desired]
    if not matching:
        citations = [cite for cite in row.get("citations", [row]) if contained_cut_evidence(clip,cite)]
        return row | dict(title="Visual clip candidate",hook="",angle="",why="Review the cited scene before selecting a cut.",
                          clip_review="visual_candidate",
                          answer=(row["answer"] if citations
                                  else "Preview this candidate in playback."), citations=citations,
                          segments=playback_segments(citations))
    ranked=sorted(matching,key=lambda line:(-len(topics(line["text"]) & desired),line["start"],line["end"]))
    lead=ranked[0]
    tail=next((line for line in ranked[1:] if line["start"]>=lead["end"] and line["end"]-lead["end"]<=35_000_000),None)
    beats=sorted([lead]+([tail] if tail else []),key=lambda line:line["start"])
    evidence=[dict(id=line["id"],video_id=clip["video_id"],kind="transcript",start=line["start"],
                   end=line["end"],answer=line["text"],evidence=[line | {"kind":"transcript"}])
              for line in beats]
    return row | dict(title="Conversation excerpt", answer="In the suggested cut: "+" / ".join("“"+line["text"]+"”" for line in beats),
        hook="", why="A short firsthand excerpt that could make a direct opening.",
        angle="",clip_review="in_cut_transcript",
        citations=evidence,segments=playback_segments(evidence),
        clip_beats=[dict(kind="indexed_excerpt", start=line["start"],end=line["end"],text=line["text"],
                         evidence_id=line["id"]) for line in beats])


def editorial_selection(rows, limit, store=None):
    """Collapse overlapping recommended cuts while preserving each idea's evidence."""
    kept = []
    for row in rows:
        citations = row.get("citations") or [row]
        headline = row.get("title", "") + " " + row.get("hook", "")
        if row.get("duration_window"):
            # The native window already satisfies the request. Keep it intact; the legacy
            # contextual_cut and ground_cut are short-form selectors.
            clip = {k:row[k] for k in ("video_id","start","end")} | {"selection_basis":"native_duration_window"}
            citations = [dict(id=ref["id"],video_id=row["video_id"],kind="transcript",
                              start=ref["start"],end=ref["end"],answer=ref["text"],evidence=[ref])
                         for ref in row["evidence"] if ref["kind"] == "transcript"]
            if citations:
                kept.append(row | dict(recommended_clip=clip,citations=citations,
                    segments=playback_segments(citations),clip_review="duration_candidate",hook="",why="",angle=""))
            if len(kept)>=limit:
                break
            continue
        clip = recommended_clip(citations, row["video_id"], target=row["answer"], headline=headline)
        if store:
            if row.get("terminal"):
                clip = {k: row[k] for k in ("video_id", "start", "end")} | {"selection_basis": "ending_interval"}
            elif row.get("source_beats") and row["end"]-row["start"]<=60_000_000:
                clip = {k:row[k] for k in ("video_id","start","end")} | {"selection_basis":"native_utterance_unit"}
            else:
                clip = contextual_cut(store, clip, row)
        if clip and any(
            clip["video_id"] == previous["video_id"]
            and max(0, min(clip["end"], previous["end"]) - max(clip["start"], previous["start"]))
                >= .65 * min(clip["end"]-clip["start"], previous["end"]-previous["start"])
            for item in kept if (previous := item["recommended_clip"])
        ):
            continue
        result = row | {"recommended_clip": clip, "segments": row.get("segments") or playback_segments(citations)}
        if store:
            result = ground_cut(store,result,clip)
        elif clip and row.get("angle"):
            result["angle"] = row["angle"].removesuffix(" This is a source interval. A shorter cut still needs to be selected.")
        kept.append(result)
        if len(kept) >= limit:
            break
    return kept
