"""Translate a validated structured plan into bounded production operations."""
from dataclasses import dataclass, field
import re

from .clip_duration import ClipDuration, N, RANGE, US, micros, number
from .structured_plan import INSTRUCTIONS, normalize_response, plan_fields, schema_check, validate
from .reasoner import object_schema
from .config import encode
from .intent import visual_only
from .temporal_reasoning import explicit_mixed, requested_modality


SEQUENCE = re.compile(r"\bbefore\b.{0,60}\bduring\b.{0,60}\bafter\b", re.I)
OCCURRENCES = re.compile(r"\b(?:every|all)\s+(?:times?|instances?|occurrences?|appearances?|moments?|places?|clips?|scenes?)\b|\bwherever\b", re.I)
VISUAL = re.compile(r"\b(?:visibl\w+|visually|on.screen|look(?:s|ed)?\s+like|appearance|in the frames)\b", re.I)
VISUAL_COMPARE_CUE = re.compile(
    r"\b(?:visibl\w*|visually|on.screen|shown|shows?|appear\w*|same|shared|locations?|places?|"
    r"structures?|buildings?|landmarks?|environments?|settings?|scenes?|footage|clips?|views?|"
    r"camera|framing|framed|perspective|looks?\s+like|contain\w*)\b", re.I,
)
PAYOFF = re.compile(r"\b(?:payoff|punch\s*line|punchline|resolution|reveal|self.contained ending)\b", re.I)
PROGRESSION = re.compile(r"\b(?:progression|evolution|changed?|developed?|progressed?|built on)\b", re.I)
AGGREGATE = re.compile(r"\b(?:combined|in total|altogether|total (?:runtime|duration|length)|overall runtime)\b", re.I)
EPISODE_COUNT = re.compile(rf"\b({N})\s*(?:-part|(?:\s+\w+){{0,2}}\s+(?:clips?|segments?|excerpts?|cuts?))\b", re.I)
EVENT_REQUEST = re.compile(r"\b(?:interesting|notable|significant|memorable|important|standout)\b.{0,36}\b(?:moments?|events?|incidents?)\b", re.I)
STORY_CHANGE = re.compile(r"\b(?:turning points?|milestones?|breakthroughs?|watershed moments?|"
                          r"decisive (?:changes|events|moments|decisions)|changes? of direction)\b", re.I)
SELECT_EVENTS = re.compile(r"\b(?:find|identify|which|pick|select|list|watch|show|give|choose|highlight|"
                           r"what (?:were|are))\b", re.I)
MULTI_EVENT = re.compile(r"\b(?:moments?|events?|encounters?|occurrences?|instances?)\b", re.I)
MULTI_COUNT = re.compile(rf"\b(?:{N}|several|multiple|a few)\b", re.I)
SPEECH_REQUEST = re.compile(r"\b(?:say|says|said|mention|discuss|talk|conversation|speech|quote|spoken)\b", re.I)
SPOKEN_LOOKUP = re.compile(
    r"\b(?:what (?:did|do|does|was|were).{0,70}\b(?:say|said|discuss|mention|talk about)|"
    r"(?:find|locate|list|quote)\s+(?:the\s+)?(?:quotes?|statements?|utterances?|spoken mentions?))\b", re.I)
SHARED_SCOPE = re.compile(r"\b(?:both|two|each|across)\s+(?:the\s+)?(?:recordings?|videos?|sessions?|clips?)\b", re.I)
SHARED_SUBJECT = re.compile(r"\b(?:appear|appears|appeared|contain|contains|show|shows|same|shared|"
                            r"locations?|places?|structures?|buildings?|landmarks?|environments?|settings?|"
                            r"compare|contrast|differences?|changed?)\b", re.I)
EPISODE_REQUEST = re.compile(r"\b(?:episode|chapter|long[- ]form|documentary|montage)\b", re.I)
TOTAL_DURATION = re.compile(r"\b(?:combined|total|overall)\b.{0,24}\b(?:duration|runtime|length|minutes?)\b|"
                            r"\b\d+\s*(?:-|to)?\s*(?:minute|min)s?\b.{0,36}\bepisode\b", re.I)
CUT_REQUEST = re.compile(r"\b(?:clips?|cuts?|shorts?|hooks?|payoff|montage|episode|reel)\b", re.I)
COUNTED_MOMENTS = re.compile(rf"\b({N})\s+(?:(?:distinct|separate|different)\s+)?"
                             r"(?:moments?|times?|instances?|occurrences?|sightings?)\b", re.I)
SIGHTING_REQUEST = re.compile(r"\b(?:moments?|times?|instances?|occurrences?|sightings?)\s+"
                              r"(?:where|when|in which)\b", re.I)


def visual_sighting_request(query):
    return bool((SIGHTING_REQUEST.search(query) or COUNTED_MOMENTS.search(query)) and SELECT_EVENTS.search(query)
                and not CUT_REQUEST.search(query)
                and (visual_only(query) or VISUAL.search(query) and not SPEECH_REQUEST.search(query)))


def standalone_visual_sighting(query):
    return visual_sighting_request(query) and not re.search(
        r"\b(?:before|after|following)\s+(?:that|this|it)\b|"
        r"\b(?:that|this|the same|the previous|the cited)\s+(?:scene|moment|place|object|event|shot)\b", query, re.I)


def visual_occurrence_count(query):
    if match := COUNTED_MOMENTS.search(query):
        count = number(match[1].lower())
        if count.is_integer() and count > 0:
            return int(count)
    return None


def global_event_request(query):
    return (not CUT_REQUEST.search(query) and not SPOKEN_LOOKUP.search(query)
            and bool(SELECT_EVENTS.search(query) and (STORY_CHANGE.search(query) or EVENT_REQUEST.search(query))))


@dataclass(frozen=True)
class Execution:
    objective: str
    tool: str
    source_ids: tuple
    reach: str = "targeted"
    required: tuple = ()
    excluded: tuple = ()
    channels: tuple = ()
    timing: dict = field(default_factory=dict)
    count: int | None = None
    count_min: int | None = None
    count_max: int | None = None
    distinct: bool = False
    chronological: bool = False
    non_overlap: bool = False
    disposition: str = "plan"
    origin: str = "local"
    targets: tuple = ()
    verification: str = "cited_claim"
    temporal_context: bool = False


def local_execution(query, tool, sources, focus=None):
    """Protect explicit compound requests before legacy keyword routes run."""
    ids = tuple(sources)
    text = query.casefold()
    if tool in {"search", "speech"} and explicit_mixed(query):
        # A coordinated spoken+visible request must keep both lanes through planning,
        # retrieval and answer verification instead of collapsing into one modality.
        return Execution("search", "search", ids, required=("speech", "visual"),
                         excluded=("audio",), verification="cited_claim")
    if SEQUENCE.search(query):
        # A sequence needs one anchor. Requests for several events with before/during/after
        # context are occurrence discovery, not a single anchored timeline.
        if focus or re.search(r"\b(?:that|this|previous|earlier|cited)\s+"
                              r"(?:moment|event|encounter|interval|scene)\b", text):
            return Execution("sequence", "sequence", ids, required=("visual",) if VISUAL.search(query) else (),
                             verification="ordered_frames")
        if MULTI_EVENT.search(query) and MULTI_COUNT.search(query):
            from .conversation_relevance import requested_count
            return Execution("events", "events", ids, "whole_scope",
                             required=("visual",) if VISUAL.search(query) else (),
                             count=requested_count(query), verification="events", temporal_context=True)
    if AGGREGATE.search(query) and (match := EPISODE_COUNT.search(query)):
        count = int(number(match[1].lower()))
        duration = RANGE.search(query.lower())
        timing = {}
        if duration and len(list(RANGE.finditer(query.lower()))) == 1 and not re.search(r"\b(?:each|per clip)\b", query, re.I):
            timing = {"total_min": micros(duration["a"], duration["au"] or duration["bu"])//US,
                      "total_max": micros(duration["b"], duration["bu"])//US, "total_mode": "strict",
                      "total_preferred": timing_target(duration)}
        return Execution("episode_plan", "episode_plan", ids, "whole_scope", timing=timing,
                         count=count, distinct=True, chronological=True, non_overlap=True,
                         verification="episode")
    if EPISODE_REQUEST.search(query) and TOTAL_DURATION.search(query) and (
            match := re.search(rf"\b({N})\s+(?:distinct\s+)?(?:clips?|segments?|excerpts?|cuts?|parts?|chapters?)\b",
                               query, re.I)):
        count = int(number(match[1].lower()))
        duration = RANGE.search(query.lower())
        timing = {}
        if duration and len(list(RANGE.finditer(query.lower()))) == 1 and not re.search(r"\b(?:each|per clip)\b", query, re.I):
            timing = {"total_min": micros(duration["a"], duration["au"] or duration["bu"])//US,
                      "total_max": micros(duration["b"], duration["bu"])//US, "total_mode": "strict",
                      "total_preferred": timing_target(duration)}
        return Execution("episode_plan", "episode_plan", ids, "whole_scope", timing=timing,
                         count=count, distinct=True, chronological=True, non_overlap=True,
                         verification="episode")
    if visual_sighting_request(query):
        return Execution("occurrences", "occurrences", ids, "whole_scope", required=("visual",),
                         excluded=("speech",), count=visual_occurrence_count(query), distinct=True,
                         verification="coverage")
    if OCCURRENCES.search(query):
        return Execution("occurrences", "occurrences", ids, "whole_scope",
                         required=("speech",) if SPEECH_REQUEST.search(query) and not VISUAL.search(query) else ("visual",),
                         verification="coverage")
    if (not focus and tool in {"speech", "search", "discovery", "overview", "events"}
            and global_event_request(query)):
        from .conversation_relevance import requested_count

        return Execution("discovery", "events", ids, "whole_scope",
                         required=("visual",) if VISUAL.search(query) else (),
                         count=requested_count(query) if MULTI_COUNT.search(query) else None,
                         distinct=True, verification="events")
    if len(ids) > 1 and PROGRESSION.search(query) and tool in {"overview", "progression", "cross_comparison"}:
        return Execution("overview", "progression", ids, "whole_scope", verification="progression")
    if (len(ids) > 1 and SHARED_SCOPE.search(query) and SHARED_SUBJECT.search(query)
            and VISUAL_COMPARE_CUE.search(query)
            and not (SPEECH_REQUEST.search(query) and not VISUAL.search(query))
            and not (tool == "cross_comparison" and not VISUAL.search(query) and not visual_only(query))):
        return Execution("compare", "visual_comparison", ids, "whole_scope", required=("visual",),
                         targets=(query,), verification="per_target")
    if (VISUAL.search(query) and tool in {"search", "cross_comparison", "visual_comparison", "speech"}
            and not (tool == "speech" and not visual_only(query))):
        compare = tool in {"cross_comparison", "visual_comparison"} or bool(
            re.search(r"\b(?:compare|same|similar|differences?)\b", query, re.I))
        required = ("visual", "speech") if SPEECH_REQUEST.search(query) else ("visual",)
        return Execution("compare" if compare else "search", "visual_comparison" if compare else "search",
                         ids, required=required, targets=(query,) if compare else (),
                         verification="per_target" if compare else "original_frame")
    return None


def timing_target(duration):
    """Preferred midpoint for an explicit combined-duration range."""
    low = micros(duration["a"], duration["au"] or duration["bu"])
    high = micros(duration["b"], duration["bu"])
    return (low + high) // 2 // US


def normalize_plan_scope(value):
    """Canonicalize explicit aliases only. Leave source ordinals and references intact."""
    if not isinstance(value, dict) or not isinstance(value.get("scope"), str):
        return value
    scope = re.sub(r"[\s-]+", "_", value["scope"].strip().casefold())
    aliases = {"current_video": "current", "current_recording": "current",
               "selected_sources": "selected", "selected_videos": "selected", "selected_recordings": "selected",
               "whole_project": "project", "entire_project": "project", "anchored_evidence": "anchor"}
    return value | {"scope": aliases.get(scope, scope)}


def request_plan(query, sources, focus, invoke):
    evidence = []
    if focus and focus.get("video_id") in sources:
        # Identifies an available anchor without disclosing any evidence text.
        evidence.append({"source": list(sources).index(focus["video_id"]) + 1,
                         "interval_seconds": [focus["start"]//US, focus["end"]//US]})
    prompt = INSTRUCTIONS + ("\nThe scope field must use exactly one of: current, selected, project, anchor. "
        "Use current for one identified recording, selected for a source subset, project for the supplied scope, "
        "and anchor for prior cited evidence. whole_scope is a reach value only. "
        "An explicit recording restriction belongs in source_ordinals. Never assume a recording outside the supplied list. "
        "\nInput: ") + encode({
        "query": query, "evidence": evidence,
        "sources": [{"ordinal": i, "duration_seconds": source["duration"]//US}
                    for i, source in enumerate(sources.values(), 1)],
    })
    schema = object_schema(plan_fields())
    payload = normalize_plan_scope(invoke(prompt, schema, 640, "conversation_plan"))
    schema_check(payload, schema)
    normalized, _ = normalize_response(payload, query)
    return validate(normalized, len(sources), len(evidence))


def project_execution(plan, fallback, sources, focus, scope_limit=0, query="", speech_allowed=True):
    """Project ordinals only onto the existing project scope, never outside it."""
    ids = tuple(sources)
    chosen = tuple(ids[n-1] for n in plan["source_ordinals"] if n <= len(ids)) or ids
    plural_scope = bool(query and re.search(
        r"\b(?:each|both|all|across)\s+(?:the\s+)?(?:recordings?|videos?|sessions?|days?|clips?)\b|"
        r"\bbetween\b.{0,40}\b(?:recordings?|videos?|sessions?|days?)\b", query, re.I))
    if (len(ids) > 1 and plural_scope
            and (plan["intent"] == "compare" or fallback and fallback.tool in {"cross_comparison", "visual_comparison"})):
        # A comparison across the whole selection must not let a provider plan
        # silently drop one of the recordings the user asked to compare.
        chosen = ids
    global_events = fallback and fallback.tool == "events" and fallback.reach == "whole_scope" and not fallback.temporal_context
    if global_events:
        chosen = tuple(sid for sid in ids if sid in fallback.source_ids)
    if scope_limit:
        chosen = tuple(sid for sid in chosen if sid == ids[scope_limit-1]) if scope_limit <= len(ids) else ()
    anchor_requested = plan["scope"] == "anchor" or bool(plan["reference"])
    if anchor_requested:
        if focus and focus.get("video_id") in chosen:
            chosen = (focus["video_id"],)
        else:
            # An anchor request without a resolved citation is a clarification, not a scope violation.
            disposition = "scope_conflict" if focus else "clarify"
            return Execution("clarify", "clarify", (), plan["reach"], disposition=disposition, origin="provider")
    if plan["scope"] == "current" and len(chosen) > 1:
        # A project-scoped request has no trusted current-video identity.
        return None
    state = plan["effective_disposition"] if chosen else "scope_conflict"
    if state == "unsubstantiated":
        return None
    required = tuple(plan["required_modalities"])
    excluded = tuple(plan["excluded_modalities"])
    timing = plan["timing"]
    intent = plan["intent"]
    if intent == "episode_plan" and (
            not any(plan[name] for name in ("count", "count_min", "count_max"))
            or (query and not re.search(
                r"\b(?:episodes?|chapters?|montage|shorts?|clips?|cuts?|segments?|excerpts?|reel|trailer)\b",
                query, re.I))):
        # Episode planning requires explicit count/runtime constraints. Do not
        # let an underspecified provider route replace a validated local summary.
        return None
    tools = {"overview": "overview", "compare": "cross_comparison", "discovery": "events",
             "search": "search", "editorial": "discovery", "episode_plan": "episode_plan",
             "clarify": "clarify", "follow_up": "search"}
    tool = tools[intent]
    if "audio" in required:
        tool = "acoustic_event"
    elif intent == "search" and "speech" in required and "visual" not in required:
        tool = "speech"
    elif intent == "compare" and "visual" in required and "speech" not in required:
        tool = "visual_comparison"
    if any(k.startswith("total_") for k in timing) and intent in {"editorial", "episode_plan"}:
        tool = "episode_plan"
    reach = plan["reach"]
    count = plan["count"]
    minimum, maximum = plan["count_min"], plan["count_max"]
    targets = ()
    verification = ("per_target" if tool == "visual_comparison" else
                    "episode" if tool == "episode_plan" else
                    "coverage" if tool == "occurrences" else
                    "events" if tool == "events" else "cited_claim")
    if fallback:
        # Hard local constraints survive a malformed or under-specified model interpretation.
        hard = (fallback.verification in {"episode", "coverage", "per_target", "ordered_frames"}
                or fallback.tool in {"visual_comparison", "episode_plan", "occurrences", "acoustic_event"}
                or fallback.tool == "events" and fallback.reach == "whole_scope"
                or fallback.temporal_context)
        if hard and tool != "acoustic_event":
            tool = fallback.tool
            intent = fallback.objective
            verification = fallback.verification
            targets = fallback.targets
        required = fallback.required if global_events else tuple(dict.fromkeys(fallback.required + required))
        excluded = tuple(item for item in excluded if item not in required)
        if hard:
            reach = fallback.reach
            timing = timing | fallback.timing
            count = fallback.count or count
        else:
            timing = timing | {k: v for k, v in fallback.timing.items() if k not in timing}
            count = count or fallback.count
        if fallback.temporal_context:
            tool = "events"
            verification = "events"
    fallback_mixed = bool(fallback and fallback.tool == "search"
                          and {"speech", "visual"} <= set(fallback.required))
    if fallback_mixed and query and explicit_mixed(query) and tool != "acoustic_event":
        if tool != "search" or intent != "search":
            tool, intent, verification = "search", "search", "cited_claim"
        required = tuple(dict.fromkeys(required + ("speech", "visual")))
        excluded = tuple(item for item in excluded if item not in {"speech", "visual"})
    # Do not let a provider plan silently narrow a mixed/general question to
    # visual-only retrieval when the user did not request visual evidence only.
    if speech_allowed and query and not visual_only(query) and requested_modality(query) != "visual":
        if "speech" in excluded:
            excluded = tuple(item for item in excluded if item != "speech")
        if "visual" in required and "speech" not in required:
            required = tuple(dict.fromkeys(required + ("speech",)))
    if tool == "episode_plan" and count is None:
        count = minimum or maximum
    if tool in {"visual_comparison", "cross_comparison"} and not targets:
        targets = fallback.targets if fallback and fallback.targets else ()
    return Execution(intent, tool, chosen, reach, required, excluded, tuple(plan["channels"]), timing,
                     count, minimum, maximum, plan["distinct"] or bool(fallback and fallback.distinct),
                     plan["chronological"] or bool(fallback and fallback.chronological),
                     plan["non_overlap"] or bool(fallback and fallback.non_overlap), state, "provider",
                     tuple(targets), verification, bool(fallback and fallback.temporal_context))


def duration_bounds(timing, group):
    lo, hi, target = (timing.get(f"{group}_{name}") for name in ("min", "max", "preferred"))
    if target is not None and lo is None and hi is None:
        approximate = timing.get(f"{group}_mode") == "approximate"
        lo, hi = (target*.9, target*1.1) if approximate else (target, target)
    return round((lo or 0)*US), round(hi*US) if hi is not None else None, round(target*US) if target else None


def individual_window(execution):
    lo, hi, target = duration_bounds(execution.timing, "each")
    total_lo, total_hi, total_target = duration_bounds(execution.timing, "total")
    if execution.tool == "episode_plan" and execution.count:
        aim = total_target or ((total_lo + total_hi)//2 if total_hi is not None else total_lo)
        target = target or aim//execution.count
        if target and not lo:
            lo = round(target*.55)
        if target and hi is None:
            hi = round(target*1.6)
    if not (lo or hi or target):
        return None
    lo = max(lo, 1)
    target = max(lo, target or ((lo + hi)//2 if hi is not None else lo))
    if hi is not None:
        target = min(hi, target)
    timing = execution.timing
    start, end = timing.get("range", (None, None))
    position, span = timing.get("relative", (None, None))
    part = {"beginning": "first", "ending": "last"}.get(position, "")
    anchor = timing.get("at")
    return ClipDuration(execution.count or execution.count_min or 1, lo, hi, target, part, (span or 0)*US,
                        start*US if start is not None else None, end*US if end is not None else None,
                        anchor*US if anchor is not None else None, error="Invalid duration bounds." if hi is not None and lo > hi else "")


def episode_selection(rows, execution, sources, budget):
    """Bounded search over real cuts. A complete result always satisfies hard constraints."""
    total_min, total_max, target = duration_bounds(execution.timing, "total")
    source_order = {sid: i for i, sid in enumerate(sources)}
    ordered = sorted((row for row in rows if row["video_id"] in sources),
                     key=lambda row: (source_order[row["video_id"]], row["start"], row["end"]))
    goal = target or ((total_min + total_max)//2 if total_max is not None else total_min)
    # Retain several running durations and last-ending positions per count.
    pools = [[((), 0, 0.0)]] + [[] for _ in range(execution.count)]
    for row in ordered:
        budget.check()
        length = row["end"] - row["start"]
        if length <= 0:
            continue
        for count in range(execution.count, 0, -1):
            candidates = pools[count][:]
            for picked, total, score in pools[count-1]:
                if total_max is not None and total+length > total_max:
                    continue
                if picked and picked[-1]["video_id"] == row["video_id"] and picked[-1]["end"] > row["start"]:
                    continue
                if execution.distinct and any(row["id"] == item["id"] or
                                              row["answer"].casefold() == item["answer"].casefold() for item in picked):
                    continue
                candidates.append((picked+(row,), total+length, score+row.get("score", 0)))
            candidates.sort(key=lambda state: (abs(state[1]-goal*count/execution.count) if goal else 0, -state[2]))
            pools[count] = candidates[:96]
    feasible = [state for state in pools[-1] if state[1] >= total_min]
    if not feasible:
        return []
    return list(max(feasible, key=lambda state: (state[2], -abs(state[1]-goal)))[0])
