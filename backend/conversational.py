"""Bounded planning and grounded synthesis over saved project knowledge."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from itertools import zip_longest
import re
from time import perf_counter

import numpy as np

from .config import ConfigurationError, US, encode, key
from .conversation_context import (BROAD, PHASES, PROGRESSION, SIGNIFICANT, SPEECH, SPEECH_ONLY_ANALYSIS,
                                   attach_transcript_context, conversation_records, conversation_reply,
                                   coverage_reply, coverage_rows,
                                   indexed_overview_rows, informative_passage, original_dialogue, overview_frames,
                                   overview_time, recording_analysis, saved_context,
                                   whole_recording_request, whole_records)
from .conversation_relevance import (AUDIO_ONLY, COUNT_WORDS, REACTIONS, global_stories, reaction_records, relevant,
                                     question_topics, requested_count, select_stories, story_records, temporal_topics,
                                     visual_reaction_query)
from .conversation_knowledge import KNOWLEDGE_VERSION, editorial_selection, knowledge_context, playback_segments, row_identity, with_phase
from .deadline import Budget
from .evidence import evidence_record
from .evidence_plan import Operation, QueryPlan, project_comparison
from .clip_duration import parse_clip_duration, window_rows
from .intent import (mixed_clock_visual_request, polar_question, requested_clock, requested_clocks,
                     requested_interval, visual_clock_request, visual_only)
from .project_discovery import discovery_pool, distribution, rank_shortlist, saved_event_rows
from .grounded_evidence import episode_rows, inspect_claim, normalized_claim, salient_words
from .project_facts import words
from .project_search import (record_search_coverage, requested_recording_ordinal, search_project,
                             strip_recording_reference)
from .source_references import resolve as resolve_source_references
from .production_planning import (Execution, VISUAL_COMPARE_CUE, episode_selection, global_event_request,
                                  individual_window, local_execution, normalize_plan_scope, project_execution,
                                  request_plan, standalone_visual_sighting, visual_sighting_request)
from .temporal_reasoning import (_explicit_speech_only, anchor_label, asks_both, explicit_mixed, parse_relation,
                                 relation_context_modality, requested_components, requested_modality,
                                 resolve_relation, surrounding_evidence)
from .reasoner import BudgetExhausted, InvalidModelOutput, ModelError, ProviderAccountUnavailable, RateLimited, array_of, choice, conforms, object_schema, short_text
from .reasoner_errors import QueryStopped
from .telemetry import Profile, answer_execution, progress, stage
from .provider_budget import HARD_CAP_SECONDS, context_budget, stage_budgets
from .heavy_synthesis import (SUB_SCHEMA, build_recording_digests, combine_digest_rows, deterministic_rows,
                              rows_from_sub_synthesis, sub_synthesis_prompt)


TOOLS = ("temporal", "search", "speech", "overview", "progression", "relationships", "discovery")
PARTS = ("none", "beginning", "middle", "ending", "before", "after", "clock")
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
INTEGER = {"type": "integer"}
REQUEST = object_schema(dict(tool=choice(TOOLS), query=short_text(300), part=choice(PARTS),
                             seconds=INTEGER, span_seconds=INTEGER, video=INTEGER))
PLAN = object_schema(dict(requests=array_of(REQUEST, 2)))
LANE_TERMS = object_schema(dict(queries=array_of(short_text(100), 2)))
DRAFT = object_schema(dict(claims=array_of({}), uncertainty=short_text(500), more=array_of(REQUEST, 1)))
REVIEW = object_schema(dict(verdicts=array_of({})))
VERDICTS = {"supported", "unsupported", "incorrect_attribution", "incorrect_time",
            "unqualified_inference", "unsupported_editorial", "off_topic", "non_answer"}
SPEECH_PACKET_GAP = re.compile(
    r"\b(?:supplied|provided|retrieved|indexed|available) (?:transcript |speech )?"
    r"(?:passages|excerpts|evidence|context)\s+(?:(?:do|does|did) not|cannot|"
    r"is insufficient to|are insufficient to)\s+(?:include|establish|answer|show|say|mention|contain|confirm)\b",
    re.I,
)
FOLLOWUP = re.compile(r"\b(?:that|previous|earlier discussion|it|they|them)\b", re.I)
CREATOR = re.compile(r"\b(?:shorts|(?:short|editorial|visual) clips?|(?:\d+|two|three|four)[ -]clips?|"
                     r"(?:vertical[- ]video|short[- ]form|short)\s+(?:concepts?|ideas?)|video concepts?|"
                     r"video ideas?|content ideas?|interesting moments?|standout moments?|recap reel|highlight reel|"
                     r"moments? worth|highlights?|viral)\b", re.I)
THEMATIC_MOMENTS = re.compile(r"\b(?:moments?|examples?|excerpts?)\s+(?:for|to inform)\s+"
                             r"(?:a |the )?(?:discussion|conversation|analysis)\s+(?:about|on|of)\s+(.+)", re.I)
CLIP_ENDINGS = re.compile(r"\b(?:closing|endings?|(?:recordings?|sessions?|videos?)\s+(?:close|end))\b", re.I)
RELATION_FILLER = set("they them trying try goal goals finish finished completed complete accomplish "
                      "accomplished accomplishes objective objectives earlier plans later eventually happen "
                      "unfinished remained remain change changed throughout recording portion status our the main "
                      "progress progressed progression unresolved resolved primary major key outcome outcomes "
                      "requirements requirement actions action summarize broad video project list explain important "
                      "partially success successful overall overview session identify describe state".split())
ACTIVITY_COUNT = re.compile(r"\b(1\d|20|[1-9]|" + "|".join(COUNT_WORDS)
                            + r")\s+(?:(?:distinct|different|main|key|major)\s+){0,3}"
                              r"(?:activities|activity|actions?|stages?|steps?|tasks?)\b", re.I)
OBJECTIVE_QUESTION = re.compile(r"\b(?:objectives?|accomplish\w*|finish(?:es|ing)?|complete(?:s|ing)?|goals?|plans?)\b", re.I)
COMPARISON = re.compile(r"\b(?:compar\w+|contrast\w+|between (?:the )?(?:two|both)|"
                        r"each (?:recording|session|video)|(?:other|next) recording|continu\w+ from|"
                        r"which (?:recording|session|video).{1,180}\band which)\b", re.I)
WHOLE_SESSION_COMPARISON = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ(?:s|ed|ence|ences)?|versus|vs)\b\.?"
    r"|\bbetween\s+(?:the\s+)?(?:two|both)\b", re.I)
TERMINAL_COMPARISON = re.compile(
    r"\b(?:final|last|closing)\s+(?:minutes?|seconds?|moments?|part|portion|section|ending)\b"
    r"|\bend(?:s|ed|ing|ings)?\b", re.I)
RECORDING_ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth)\s+(?:video|recording|session|clip)\b", re.I)
UNRESOLVED_SUBJECT = re.compile(
    r"\b(?:did|does|has|had|can|could|would|was|were)\s+(?:she|he|they|it)\s+"
    r"(?:(?:ever|eventually|actually|finally|really)\s+)*(?:succeed\w*|fail\w*|manag\w*|finish\w*|complet\w*|achiev\w*)\b",
    re.I,
)
UNRESOLVED_REFERENCE = re.compile(
    r"\b(?:what did (?:she|he|they) (?:think|say) (?:of|about) it\b|"
    r"when did (?:she|he|they) (?:say|mention) that\b|"
    r"what happened to the (?:thing|item|object|person|place|moment)s? "
    r"(?:she|he|they) mentioned)\b",
    re.I,
)
PERIOD = re.compile(r"\b(?P<part>first|initial|last|final|opening|beginning|ending|closing|middle)"
                    r"(?:\s+(?P<count>\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
                    r"eleven|twelve|fifteen|twenty|thirty|few|couple)\s+(?P<unit>seconds?|minutes?|hours?))?\b", re.I)
COUNTS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | dict(
        fifteen=15, twenty=20, thirty=30, few=3, couple=2)


def temporal_pair(query, video):
    if not re.search(r"\b(?:chang\w*|compar\w*|contrast\w*|differ\w*|versus|vs\.?)\b", query, re.I):
        return []
    clocks = requested_clocks(query)
    if len(clocks) >= 2:
        return [dict(tool="temporal", part="clock", seconds=clock//US, span_seconds=0,
                     video=video, query=query) for clock in clocks[:2]]
    plan = {}
    for match in PERIOD.finditer(query):
        word = match["part"].lower()
        if word in {"first", "last", "initial", "final"} and not match["count"] and not re.match(r"\s+(?:seconds?|minutes?|hours?)\b", query[match.end():],re.I):
            continue
        part = ("beginning" if word in {"first", "initial", "opening", "beginning"} else
                "middle" if word == "middle" else "ending")
        amount = match["count"]
        seconds = int(COUNTS.get(amount.lower(), 0) * unit(match["unit"])) if amount and not amount[0].isdigit() else (
            int(float(amount) * unit(match["unit"])) if amount else (unit(trailing[1]) if (trailing := re.match(r"\s+(seconds?|minutes?|hours?)\b", query[match.end():],re.I)) else 120))
        plan[part] = dict(tool="temporal", part=part, seconds=0, span_seconds=seconds, video=video, query=query)
    return list(plan.values())[:2] if len(plan) >= 2 else []


def visual_comparands(query):
    query = query.strip().rstrip(".?!")
    paired = re.search(r"\bwhich (?:recording|session|video) (?:has|contains|shows|includes)\s+"
                       r"(.+?),?\s+and which (?:(?:recording|session|video) )?"
                       r"(?:has|contains|shows|includes)\s+(.+?)\??$", query, re.I)
    if paired:
        return [paired[1].rstrip(", "), paired[2].rstrip("? ")]
    separate = re.search(r"^\s*(?:find|show(?: me)?|locate)\s+(.+?)\s+in one (?:recording|session|video)"
                         r"\s*(?:,|and)\s*(?:and\s+)?(.+?)\s+in the other(?:\s+(?:recording|session|video))?\s*\??$",
                         query, re.I)
    if separate:
        return [separate[1], separate[2]]
    repeated = re.search(r"^\s*(?:find|show me|locate)\s+(.+?)\s+in each (?:recording|session|video)\b",
                         query, re.I)
    return [repeated[1]] if repeated else []


def comparison_missing(query, sources, rows):
    if not rows or not COMPARISON.search(query):
        return False
    cross_recording = len(sources) > 1 or re.search(r"\b(?:recordings|sessions|videos|other recording|next recording)\b",
                                                   query, re.I)
    if not cross_recording:
        return False
    supported = {row["video_id"] for row in rows if row["video_id"] in sources and row.get("evidence")}
    required = max(2, len(sources)) if re.search(r"\beach (?:recording|session|video)\b", query, re.I) else 2
    return len(supported) < required


def location_qualifiers(query):
    groups = (("underground", r"underground|subterranean|caves?|caverns?|tunnels?"),
              ("underwater", r"underwater|submerged|beneath the (?:water|surface)|seabed|ocean floor"),
              ("outdoors", r"outdoors?|outside|open air|open sky"),
              ("indoors", r"indoors?|interiors?|inside (?:a|the) (?:room|building|house)"))
    return [re.compile(r"\b(?:" + alternatives + r")\b", re.I) for cue, alternatives in groups
            if re.search(r"\b" + cue + r"\b", query, re.I)]


SCOPE_PHRASE = re.compile(r"\b(?:across|in|from|within|for)\s+(?:both|all|each|every|the two|these|those|"
                          r"all (?:the |of the )?selected|the selected)?\s*(?:of\s+)?(?:the\s+)?(?:selected\s+)?"
                          r"(?:recordings|videos|sessions|clips|project)\b|\bacross (?:both|all)\b", re.I)
SEQUEL = re.compile(r"\b(?:eventually|later on|later in|afterwards?|subsequently|in the end|ultimately|"
                    r"end(?:ed|s)? up|by the end)\b", re.I)
TOPICAL = re.compile(r"\b(?:about|regarding|concerning|mentions? of|discussions? of|references? to|talk(?:s|ed)? of)"
                     r"\s+(?!(?:the|this|that|these|those|both|all|each)\s+(?:recordings?|videos?|sessions?|project)\b)\w",
                     re.I)
AFTER_ANCHOR = re.compile(r"\b(?:after|following|since)\b", re.I)
BEFORE_ANCHOR = re.compile(r"\b(?:before|prior to|leading up to)\b", re.I)


VISUAL_DISCOVERY = re.compile(r"^\s*(?:please\s+)?(?:find|show|list|locate|identify|give me)\b[^?]{0,30}\b(?:moments?|"
                              r"times?|scenes?|parts?|clips?|places?|instances?|points?)\b[^?]{0,12}\b(?:where|when|in which|"
                              r"that|showing)\b", re.I)
SPEECH_VERB = re.compile(r"\b(?:say|says|said|saying|talk|talks|talked|talking|discuss\w*|mention\w*|speak\w*|spoke|"
                         r"explain\w*|ask\w*|tell|told|joke\w*|quote\w*|conversation)\b", re.I)
WHILE_STATE = re.compile(r"\bwhile\s+((?:the|a|an|they|he|she|we|i)?\s*(?:[a-z]+\s+)?(?:was|were|is|are)?\s*[a-z][^?.,;]*)", re.I)


VISUAL_SECONDS = 35
LONGER_BUDGET_SECONDS = 60
TIMESTAMP_REQUEST = re.compile(r"\b(?:time\s*stamps?|time\s*codes?|with (?:the )?times|include (?:the )?times)\b", re.I)


def visual_discovery_request(query):
    return bool(VISUAL_DISCOVERY.search(query) and not SPEECH_VERB.search(query))


def visual_condition(query):
    match = WHILE_STATE.search(query)
    if not match or not SPEECH_VERB.search(query[:match.start()]) or SPEECH_VERB.search(match.group(1)):
        return None
    clause = re.sub(r"\s+(?:and|provide|include|with)\b.*$", "", match.group(1), flags=re.I).strip()
    if not clause:
        return None
    return clause if re.search(r"\b(?:was|were|is|are)\b", clause) else "the scene shows someone " + clause


def semantic_layer(store, sources):
    with store.connect() as db:
        return any(db.execute("SELECT 1 FROM observation WHERE source=? LIMIT 1", (sid,)).fetchone()
                   or db.execute("SELECT 1 FROM event WHERE source=? LIMIT 1", (sid,)).fetchone() for sid in sources)


def sequel_window(text, window):
    if not window or window["part"] not in {"beginning", "range"}:
        return None
    start = window["seconds"] if window["part"] == "range" else 0
    end = start + window["span"]
    after = AFTER_ANCHOR.search(text)
    if SEQUEL.search(text) or (after and after.start() < window["at"]):
        return dict(part="range", seconds=end, span=max(1, 24 * 60 * 60 - end), anchor=[start, end], direction="after")
    before = BEFORE_ANCHOR.search(text)
    if window["part"] == "range" and start > 0 and before and before.start() < window["at"]:
        return dict(part="range", seconds=0, span=start, anchor=[start, end], direction="before")
    return None


def local_plan(query, focus=None):
    text = query.casefold()
    scoped = SCOPE_PHRASE.sub(" ", text) if TOPICAL.search(text) or visual_discovery_request(query) else text
    ordinals = set(RECORDING_ORDINAL.findall(text))
    video = ORDINALS[next(iter(ordinals))] if len(ordinals) == 1 and not COMPARISON.search(query) else 0
    if visual_clock_request(query):
        clocks = requested_clocks(query)
        if len(clocks) > 3:
            return [dict(tool="clarify", part="none", seconds=0, span_seconds=0, video=0, query=query)]
        video = ORDINALS[next(iter(ordinals))] if len(ordinals) == 1 else 0
        return [dict(tool="temporal", part="clock", seconds=clock//US, span_seconds=0, video=video, query=query)
                for clock in clocks]
    # A combined-runtime episode request is a plan, never a single clip duration.
    if re.search(r"\b(?:episode|chapter|long[- ]form|documentary|montage)\b", text) and (
            re.search(r"\b(?:combined|total|overall)\b.{0,24}\b(?:duration|runtime|length|minutes?)\b", text)
            or re.search(r"\b\d+\s*(?:-|to)?\s*(?:minute|min)s?\b.{0,36}\bepisode\b", text)):
        return [dict(tool="episode_plan", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    analysis = recording_analysis(text)
    overview = analysis or BROAD.search(scoped) or re.search(
        r"\b(?:guide to (?:the )?(?:range|topics)|what kind of (?:session|recording|video)|"
        r"broad stages of (?:this|the)|introduce (?:this|the) .{0,45}collection|how (?:is|was) it presented)\b",scoped)
    topic = re.search(r"\b(?:about|regarding|concerning)\s+(.+)", text)
    speech_topic = bool(SPEECH.search(text) and topic
                        and not re.search(r"\b(?:entire|whole|overall|throughout)\b", scoped))
    mixed = (explicit_mixed(query) and not analysis
             and not re.search(r"\b(?:entire|whole|full|overall|throughout|summari[sz]e|overview)\b", text))
    broad = (None if mixed else
             "progression" if PROGRESSION.search(text) else
             "speech" if SPEECH_ONLY_ANALYSIS.search(text) else
             "speech" if speech_topic and not analysis and requested_modality(query) == "speech" else
             "overview" if overview else
             "speech" if (SPEECH.search(text) and requested_modality(query) == "speech"
                          and (SIGNIFICANT.search(text) or not OBJECTIVE_QUESTION.search(text)))
             else "overview" if BROAD.search(scoped)
             else None)
    if not focus and (UNRESOLVED_SUBJECT.search(text) or UNRESOLVED_REFERENCE.search(text) or
                      re.search(r"\b(?:(?:finish|complet\w*|accomplish|resolve) (?:it|that|this)|"
                                r"was (?:that|the) (?:goal|objective) achieved|which one turned out|when did that happen)\b", text)):
        return [dict(tool="clarify", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if focus and focus.get("prior_query") and re.search(r"\bsimilar\b.*\b(?:other|earlier|later) recording",text):
        return [dict(tool="cross_comparison", part="none", seconds=0, span_seconds=0, video=0,
                     query=query, targets=[focus["prior_query"]])]
    if focus and UNRESOLVED_SUBJECT.search(text):
        return [dict(tool="relationships", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if REACTIONS.search(text) and (AUDIO_ONLY.search(text) or
            re.search(r"\b(?:sounds?|audio|audibly|off.camera)\b",text)):
        return [dict(tool="acoustic_event", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if not focus and requested_clock(query) is None and global_event_request(query):
        return [dict(tool="events", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if (requested_clock(query) is None and not overview
            and (CREATOR.search(text) or THEMATIC_MOMENTS.search(query))
            and not (global_stories(text) or visual_reaction_query(text))):
        return [dict(tool="discovery", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if not CREATOR.search(text) and (interval := requested_interval(query)):
        start, end = interval
        return [dict(tool="temporal", part="range", seconds=start//US, span_seconds=(end-start)//US, video=video, query=query)]
    if whole_recording_request(query):
        tool = "overview" if SPEECH_ONLY_ANALYSIS.search(query) else "progression"
        return [dict(tool=tool, part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if pair := temporal_pair(query, video):
        return pair
    if targets := visual_comparands(query):
        return [dict(tool="visual_comparison", part="none", seconds=0, span_seconds=0, video=0,
                     query=query, targets=targets)]
    if cross := project_comparison(query):
        _,targets = cross
        return [dict(tool="cross_comparison", part="none", seconds=0, span_seconds=0, video=0,
                     query=query, targets=targets)]
    if (len(ordinals) != 1 and re.search(r"\b(?:both|two|each|across)\s+(?:the\s+)?(?:recordings?|videos?|sessions?)\b", text)
            and re.search(r"\b(?:appear|appears|contain|contains|show|shows|same|shared|locations?|places?|"
                          r"structures?|buildings?|landmarks?|compare|contrast|differences?|changed?)\b", text)
            and VISUAL_COMPARE_CUE.search(query)
            and not (re.search(r"\b(?:say|says|said|mention|discuss|talk|conversation|speech)\b", text)
                     and not re.search(r"\b(?:visibl\w+|visual|on.screen|looks? like)\b", text))):
        return [dict(tool="visual_comparison", part="none", seconds=0, span_seconds=0, video=0,
                     query=query, targets=[query])]
    program_end = bool(re.search(
        r"\b(?:at|near|towards?|by) the (?:very )?end of (?:the )?(?:program|recording|video|session)\b",
        text))
    relation = None if program_end else parse_relation(query)
    if relation is not None and relation.described and not visual_sighting_request(query):
        return [dict(tool="temporal", part=relation.kind, seconds=0, span_seconds=0, video=video, query=query)]
    if parse_clip_duration(query) is not None and requested_clock(query) is None:
        return [dict(tool="discovery", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    if (not focus and not CREATOR.search(text) and requested_clock(query) is None
            and (global_stories(text) or visual_reaction_query(text))):
        tool = "stories" if global_stories(text) else "reactions"
        return [dict(tool=tool, part="none", seconds=0, span_seconds=0, video=video, query=query)]
    late = bool(re.search(r"\b(?:at|near|towards?|by) the (?:very |absolute )?end\b|\blate in\b", text))
    selected_region = bool(re.search(
        r"\b(?:only (?:the )?|at the |in the |the |(?:recording|video|session)'s )"
        r"(?:opening|beginning|middle|ending)\b", text))
    window = time_window(text) if requested_interval(query) is None else None
    sequel = sequel_window(text, window) if requested_clock(query) is None else None
    if sequel and not CREATOR.search(text):
        return [dict(tool="temporal", part="range", seconds=sequel["seconds"], span_seconds=sequel["span"],
                     video=video, query=query, anchor_window=sequel["anchor"], anchor_direction=sequel["direction"])]
    if (broad and not focus and requested_clock(query) is None and (overview or not CREATOR.search(text))
            and not late and not selected_region and window is None
            and not (analysis and any(match["count"] for match in PERIOD.finditer(query)))):
        return [dict(tool=broad, part="none", seconds=0, span_seconds=0, video=video, query=query)]
    duration = window
    span = window["span"] if window else 0
    if not duration and late and re.search(r"\b(?:very|absolute) end\b|\b(?:final|last|closing) moments?\b", text):
        span = 60
    if relation is not None and relation.window and focus and relation.kind in {"before", "after"}:
        span = max(1, relation.window // US)
    clock = requested_clock(query)
    if clock is None and not duration and not mixed:
        number = re.search(r"\b(?:around|near|at|about)\s+(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?)\b", text)
        if number:
            clock = round(float(number[1]) * unit(number[2]) * US)
    if mixed and clock is None:
        # Coordinated speech+visual questions keep the search route so both lanes
        # remain retrievable; mixed_component_rows applies any start/end/minute window.
        return [dict(tool="search", part="none", seconds=0, span_seconds=0, video=video, query=query)]
    part = "none"
    if window and window["part"] == "range" and clock is None:
        return [dict(tool="temporal", part="range", seconds=window["seconds"], span_seconds=window["span"],
                     video=video, query=query)]
    if clock is not None:
        part = "clock"
    elif focus and re.search(r"\b(before|after|next|previous)\b", text) and "discussion" not in text:
        part = "before" if re.search(r"\b(before|previous)\b", text) else "after"
    elif window:
        part = window["part"]
    elif re.search(r"\b(?:last|final|first|initial)\s+(?:part|portion|section|bit|few|couple|minutes?|seconds?|\d+)", text):
        part = "ending" if re.search(r"\b(last|final)\b", text) else "beginning"
    elif late or re.search(r"\b(?:ending|(?:at|near|towards?|by) the end|(?:recording|video|clip)\s+ends?)\b", text):
        part = "ending"
    elif re.search(r"\b(?:beginning|opening|at the start|(?:recording|video|clip)\s+(?:start|begin)s?)\b", text):
        part = "beginning"
    elif re.search(r"\b(?:middle|halfway|midpoint)\b", text):
        part = "middle"
    tools = ["search"]
    if CREATOR.search(text) and part == "none":
        tools = ["discovery"]
    elif part != "none":
        tools = ["temporal"]
    elif OBJECTIVE_QUESTION.search(text) and not mixed:
        tools = ["relationships"]
    elif re.search(r"\b(overall|throughout|summari[sz]e|overview|entire recording)\b", scoped):
        tools = ["overview"]
    elif ((SPEECH.search(text)
           or re.search(r"^\s*(?:where|when|find|show me)\b[^?]{0,100}\b(?:said|says?|mentions?|explains?|recalls?|asks?|describes?)\b", text))
          and requested_modality(query) != "visual" and not mixed):
        tools = ["speech"]
    return [dict(tool=tool, part=part, seconds=round((clock or 0) / US), span_seconds=span,
                 video=video, query=query) for tool in tools]


def unit(name):
    return {"s": 1, "m": 60, "h": 3600}[name[0]]


SPELLED = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
           "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "few": 3, "couple": 2}
AMOUNT = r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, SPELLED), key=len, reverse=True)) + r")"
TIME_UNIT = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)"
EDGE_WINDOW = re.compile(rf"\b(last|final|first|initial|opening|closing)\s+(?:{AMOUNT}\s+)?{TIME_UNIT}\b", re.I)
UNIT_RANGE = re.compile(rf"\b(?:from|between)?\s*{AMOUNT}\s*(?:{TIME_UNIT}\s*)?(?:to|-|–|—|and|until)\s*{AMOUNT}\s*"
                        rf"{TIME_UNIT}\b", re.I)


def amount(value):
    value = value.casefold()
    return float(value) if re.fullmatch(r"\d+(?:\.\d+)?", value) else SPELLED.get(value)


def time_window(text):
    match = UNIT_RANGE.search(text)
    if match:
        start, end = amount(match[1]), amount(match[3])
        scale = unit(match[4] or match[2] or "m")
        start_scale = unit(match[2]) if match[2] else scale
        if start is not None and end is not None and end * scale > start * start_scale:
            return dict(part="range", seconds=int(start * start_scale), span=int(end * scale - start * start_scale),
                        at=match.start())
    match = EDGE_WINDOW.search(text)
    if match:
        quantity = amount(match[2]) if match[2] else 1
        if quantity:
            part = "ending" if match[1].casefold() in {"last", "final", "closing"} else "beginning"
            return dict(part=part, seconds=0, span=int(quantity * unit(match[3])), at=match.start())
    return None


def packet_context(row):
    return " ".join(filter(None, (row.get("support_text", ""), row.get("context_text", ""))))


def default_edge_span(duration_us):
    return max(1, min(duration_us // 5, 5 * 60 * US))


def clock_direction(query):
    if re.search(r"\b(?:before|precedes?|prior to|leading up to)\b", query, re.I):
        return -1
    return int(bool(re.search(r"\b(?:after|follows?|following|afterwards?|next)\b", query, re.I)))


def source_range(command, source, focus):
    duration = source["duration"]
    part = command["part"]
    fraction = bool(re.search(r"\b(?:part|portion|section|half|third|quarter|middle|halfway|midpoint)\b",
                              command.get("query") or "", re.I))
    span = (min(duration, command["span_seconds"] * US) if command["span_seconds"] > 0
            else max(1, duration // 5) if fraction or part == "middle" else default_edge_span(duration))
    if part == "beginning":
        return 0, span
    if part == "ending":
        return duration - span, duration
    if part == "middle":
        left = (duration - span) // 2
        return left, left + span
    if part == "range":
        start = command["seconds"] * US
        return start, min(duration, start + command["span_seconds"] * US)
    if part == "clock":
        at = command["seconds"] * US
        if 0 <= at < duration:
            direction = clock_direction(command["query"])
            if direction > 0:
                return max(0, at - 2*US), min(duration, at + 40*US)
            if direction < 0:
                return max(0, at - 40*US), min(duration, at + 2*US)
            return max(0, at - 15*US), min(duration, at + 15*US)
    if focus and focus["video_id"] == source["id"]:
        if part == "after":
            return focus["end"], min(duration, focus["end"] + span)
        if part == "before":
            return max(0, focus["start"] - span), focus["start"]
    return None


def local_clock_frames(store, source, plan):
    """Return exact stored frame anchors as candidates when visual verification is unavailable."""
    sid = source["id"]
    candidates = []
    with store.connect() as db:
        for command in plan:
            at = command["seconds"]*US
            frame = db.execute("""SELECT id,time FROM frame WHERE source=? AND time BETWEEN ? AND ?
                ORDER BY ABS(time-?),time LIMIT 1""",(sid,at-US,at+US,at)).fetchone()
            if frame:
                t = frame["time"]
                candidates.append(dict(id=frame["id"],video_id=sid,kind="frame_candidate",
                    start=max(0,t-250_000),end=min(source["duration"],t+300_000),
                    answer=f"Indexed frame near {at/US:.0f}s.",
                    evidence=[dict(id=frame["id"],kind="frame",time=t)]))
    return candidates


def even(rows, count):
    if len(rows) <= count:
        return rows
    return [rows[i*(len(rows)-1)//(count-1)] for i in range(count)]


def temporal_records(store, source, bounds, speech, *, slice_words=False, detail_query=None, nearby_speech=False,
                     all_speech=False, include_spanning=False):
    start, end = bounds
    sid = source["id"]
    result = []
    with store.connect() as db:
        observations = db.execute("""SELECT id,start,end,body FROM observation WHERE source=?
            AND context_key=? AND start<? AND end>? ORDER BY start,id""",
            (sid, source["context_version"] or "", end, start)).fetchall()
        bundle = (store.multimodal(sid, source["context_version"]) or {}) if speech else {}
        structured = list(episode_rows(db, source, bundle.get("episodes", []), speech, bounds))
        groups = {}
        for row in structured:
            groups.setdefault((row["episode_start"], row["kind"]), row)
        result.extend(groups.values())
        for row in even(observations, 6):
            body = json.loads(row["body"])
            if not speech and body.get("used_transcript"):
                continue
            description = body.get("progression") or ". ".join(body.get("events", [])[:2]) or body.get("environment")
            if description:
                support = " ".join(dict.fromkeys(
                    str(item) for field in ("environment", "activities", "events", "state_changes",
                                            "visible_entities", "progression")
                    for item in ([body.get(field)] if isinstance(body.get(field), str) else
                                 body.get(field) or []) if isinstance(item, str) and item))
                result.append(dict(id=row["id"], video_id=sid, start=row["start"], end=row["end"],
                                   kind="ai_observation", answer=description,
                                   support_text=support if support != description else "",
                                   evidence=[ref for ref in body.get("evidence", [])
                                             if ref.get("kind") != "frame" or start <= ref.get("time", -1) < end],
                                   uncertainty=body.get("uncertainty", "")))
        if speech:
            transcripts = db.execute("""SELECT id,start,end,text,track,details FROM transcript WHERE source=?
                AND start<? AND end>? ORDER BY start,id""", (sid, end, start)).fetchall()
            ranked = {}
            selected = []
            if all_speech:
                selected = list(transcripts)
            elif detail_query:
                from .audio_index import speech_findings

                ranked = {item["id"]:index for index,item in enumerate(
                    speech_findings(db,sid,detail_query,limit=12,bounds=bounds,overlap=True))}
                selected = sorted((row for row in transcripts if row["id"] in ranked),
                                  key=lambda row:ranked[row["id"]])[:5] if ranked else []
            if not selected:
                selected = even(transcripts, 16 if nearby_speech else 5)
            seen_exact = []
            for row in selected:
                if all_speech:
                    normalized = re.sub(r"[^\w\s]", "", row["text"].casefold())
                    normalized = " ".join(normalized.split())
                    duplicate = any(abs(row["start"] - prior[0]) < 1_000_000
                                    and abs(row["end"] - prior[1]) < 1_000_000
                                    and normalized == prior[2] for prior in seen_exact)
                    if duplicate:
                        continue
                    seen_exact.append((row["start"], row["end"], normalized))
                entry = dict(id=row["id"], video_id=sid, start=row["start"], end=row["end"],
                             kind="transcript", answer=row["text"], evidence=[{"id":row["id"], "kind":"transcript"}])
                if row["start"] < start or row["end"] > end:
                    if include_spanning and row["start"] < end and row["end"] > start:
                        pass
                    elif not slice_words:
                        continue
                    else:
                        words = [word for word in json.loads(row["details"] or "{}").get("words", [])
                                 if start <= word["start"] < word["end"] <= end]
                        if not words:
                            continue
                        entry.update(start=words[0]["start"], end=words[-1]["end"],
                                     answer="".join(word["text"] for word in words).strip(),
                                     original_span=[row["start"], row["end"]])
                if detail_query and row["id"] in ranked:
                    entry["primary_rank"] = ranked[row["id"]]
                result.append(entry)
    return result


def playable_rows(store, rows, sources, speech):
    result = []
    with store.connect() as db:
        for row in rows:
            sid = row["video_id"]
            if sid not in sources or not 0 <= row["start"] < row["end"] <= sources[sid]["duration"]:
                continue
            if row["kind"] == "ai_observation" and not db.execute(
                "SELECT 1 FROM observation WHERE id=? AND source=? AND context_key=?",
                (row["id"], sid, sources[sid]["context_version"] or ""),
            ).fetchone():
                continue
            refs = []
            for locator in row.get("evidence", []):
                ref = evidence_record(db, sid, locator.get("id"), kind=locator.get("kind"))
                in_span = ref and ((row["start"] <= ref["time"] < row["end"]) if ref["kind"] == "frame"
                                   else row["start"] <= ref["start"] < ref["end"] <= row["end"]
                                   or row.get("original_span") == [ref["start"],ref["end"]]
                                   and ref["start"] <= row["start"] < row["end"] <= ref["end"])
                if in_span and (speech or ref["kind"] != "transcript"):
                    refs.append(ref)
            if refs and row.get("answer"):
                result.append(row | {"evidence": refs})
    return result


def investigation_rows(response, sid):
    """Adapt supported source-level visual findings, retaining their uncertainty and exact evidence."""
    if response.get("source") != sid:
        return []
    from .reaction_verification import readable_visual_text

    result = []
    for clip in response.get("clips", []):
        if (clip.get("verdict") != "supported" or clip.get("basis") not in {"visible_state", "visible_change"}
                or not clip.get("answer") or not clip.get("evidence")):
            continue
        refs = clip["evidence"]
        if any(ref.get("kind") != "frame" or not ref.get("id") or not isinstance(ref.get("time"), int)
               or not clip["start"] <= ref["time"] < clip["end"] for ref in refs):
            continue
        result.append(dict(id=key("investigation-finding", sid, clip["start"], clip["end"],
                                  [ref["id"] for ref in refs]), video_id=sid,
                           start=clip["start"], end=clip["end"], kind="sampled_frame_observation",
                           answer=readable_visual_text(clip["answer"]), evidence=refs,
                           uncertainty=readable_visual_text(clip.get("uncertainty") or "")))
    return result


def execution_bounds(execution, source, focus):
    timing = execution.timing
    lo, hi = 0, source["duration"]
    if absolute := timing.get("range"):
        lo, hi = max(lo, absolute[0]*US), min(hi, absolute[1]*US)
    if relative := timing.get("relative"):
        position, span = relative
        bounds = source_range(dict(part=position, span_seconds=span or 0), source, focus)
        if bounds is None:
            return 0, 0
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return lo, hi


def structured_records(engine, project, sources, execution, query, speech, focus, cancelled, budget,
                       *, occurrence_requirements=(), occurrence_inspection=None, search_diagnostics=None,
                       ordinal_applied=False):
    if not execution or execution.disposition != "plan":
        return [], []
    if execution.tool == "episode_plan":
        spec = individual_window(execution)
        if spec is None or spec.error:
            return [], []
        # A visual evidence requirement does not make a continuous speech-backed
        # episode impossible. The review still labels the modality of each cut.
        if not speech:
            return [], []
        rows = []
        for sid, source in sources.items():
            budget.check()
            overview = engine.store.overview(sid, source["context_version"]) or {}
            combined = engine.store.multimodal(sid, source["context_version"]) or {}
            boundaries = sorted({item[field] for item in combined.get("episodes", []) + overview.get("chapters", [])
                                 for field in ("start", "end") if isinstance(item.get(field), int)})
            rows.extend(window_rows(engine.store, {sid: source}, spec, query, budget,
                                    limit=min(200, max(80, 12*(execution.count or 1))), allow_overlap=True,
                                    episode_boundaries={sid: boundaries}))
        return rows, []
    if execution.tool == "events":
        with engine.store.connect() as db:
            pool = [row for sid in sources for row in saved_event_rows(db, sid, speech)]
        pool.extend(row for row in discovery_pool(engine.store, list(sources.values()), speech)
                    if row["kind"] not in {"screen_text", "semantic_chapter"})
        if "visual" in execution.required:
            # A visual discovery request must not be filled with transcript-only windows.
            pool = [row for row in pool
                    if any(ref.get("kind") == "frame" for ref in row.get("evidence", []))]
        lanes = [{**row, "editorial": False, "ranking": None} for row in pool]
        return rank_shortlist(lanes, {sid: source["duration"] for sid, source in sources.items()},
                              min(40, max(20, 4*(execution.count or 5))), query, events=True)[0], []
    if execution.tool == "occurrences":
        if execution.required == ("speech",):
            from .audio_index import speech_findings

            rows = []
            with engine.store.connect() as db:
                for sid, source in sources.items():
                    budget.check()
                    bounds = execution_bounds(execution, source, focus)
                    if bounds[0] < bounds[1]:
                        rows.extend(row | {"video_id": sid, "occurrence_indexed_speech": True}
                                    for row in speech_findings(db, sid, occurrence_predicate(query), limit=20, bounds=bounds)
                                    if row["match"] == "direct")
            return rows, []
        if "speech" in execution.required:
            return [], []
        return visual_occurrence_rows(engine, project, sources, query, cancelled, budget, execution=execution,
                                      focus=focus, required=occurrence_requirements, inspection=occurrence_inspection)
    # The anchor establishes an indexed interval, not exact event boundaries or causation.
    anchor = focus if focus and focus["video_id"] in sources and focus.get("evidence") else None
    if not anchor:
        match = search_project(engine, project, "selected", list(sources), query, speech, cancelled,
                               allow_visual_suggestions=False, deadline=budget.until,
                               ordinal_applied=ordinal_applied)
        if isinstance(search_diagnostics, dict):
            record_search_coverage(search_diagnostics, match)
        terms = question_topics(query, prefer_subjects=True)
        candidates = [row for row in match["findings"] if relevant(row, terms)
                      and ("visual" not in execution.required or
                           any(ref["kind"] == "frame" for ref in row.get("evidence", [])))]
        anchor = next(iter(candidates), None)
    if not anchor:
        return [], []
    sid, start, end = anchor["video_id"], anchor["start"], anchor["end"]
    span = 30*US
    rows, ranges = [], []
    for phase, left, right in (("Before", max(0, start-span), start),
                               ("During", start, end),
                               ("After", end, min(sources[sid]["duration"], end+span))):
        if left >= right:
            continue
        budget.check()
        bounds = dict(video_id=sid, start=left, end=right)
        ranges.append(bounds)
        lane = temporal_records(engine.store, sources[sid], (left, right), speech)
        if phase == "During" and anchor.get("kind") and anchor.get("answer"):
            lane.insert(0, anchor)
        lane = [row for row in lane if left <= row["start"] < row["end"] <= right]
        for row in lane[:4]:
            rows.append(row | {"sequence_phase": phase, "region": bounds})
    return rows, ranges


def occurrence_predicate(query, *, keep_modality=False):
    """Remove the search preamble without dropping actors, actions or logic."""
    predicate = re.sub(r"^\s*(?:find|show|list|give|locate|search for)\b.*?\b(?:where|when|in which)\b\s*", "",
                       query, count=1, flags=re.I).strip()
    if keep_modality:
        return predicate or query
    return re.sub(r"(?<=[.!?])\s+(?:use (?:only )?(?:visual evidence|visuals|frames)|"
                  r"(?:do not|don't) (?:use|include|rely on) (?:the )?(?:audio|speech|transcripts?))\b[^.!?]*[.!?]?",
                  "", predicate, flags=re.I).strip() or query


def occurrence_anchor_times(times, matrix, scores, limit):
    """Rank visual runs once each, leaving room to verify other intervals."""
    norms = np.linalg.norm(matrix, axis=1)
    similarity = np.einsum("ij,ij->i", matrix[:-1], matrix[1:]) / np.maximum(norms[:-1] * norms[1:], 1e-9)
    runs = np.r_[0, np.cumsum((np.diff(times) > 2*US) | (similarity < .985))]
    chosen, selected_runs = [], set()
    ranked = np.argsort(-scores, kind="stable")
    # Give distinct temporal neighborhoods an early verification slot. Fill
    # unused slots with nearby candidates without merging separate sightings.
    for separation in (45*US, 8*US):
        for index in ranked:
            at = int(times[index])
            if runs[index] in selected_runs or any(abs(at - previous) < separation for previous, _ in chosen):
                continue
            selected_runs.add(runs[index])
            chosen.append((at, float(scores[index])))
            if len(chosen) == limit:
                return chosen
    return chosen


def prior_visual_anchors(db, project, sources, predicate):
    """Reuse visual citations only as shortlist seeds for the same scoped predicate."""
    rows = db.execute("""SELECT t.user_text,t.assistant FROM conversation_turn t
                         JOIN conversation c ON c.id=t.conversation
                         WHERE c.project=? ORDER BY t.created DESC,t.turn DESC LIMIT 24""", (project,))
    for turn in reversed(rows.fetchall()):
        if normalized_claim(occurrence_predicate(turn["user_text"])) != normalized_claim(predicate):
            continue
        for citation in json.loads(turn["assistant"]).get("citations", []):
            sid = citation["video_id"]
            if sid not in sources or citation["kind"] != "sampled_frame_observation":
                continue
            for ref in citation["evidence"]:
                if ref["kind"] == "frame" and (current := evidence_record(db, sid, ref["id"], kind="frame")):
                    yield sid, current["time"]
                    break


def visual_occurrence_rows(engine, project, sources, query, cancelled, budget, *, execution, focus, required, inspection):
    """CLIP-rank the predicate and verify it in a bounded pool of original frames."""
    from .reaction_verification import verify_occurrence_frames

    rows, ranges = [], []
    if not required:
        return rows, ranges
    predicate = occurrence_predicate(query)
    encoder = engine.encoder
    query_vector = encoder.text([occurrence_predicate(query, keep_modality=True)])[0]
    candidates = []
    candidate_limit = min(8, execution.count * 2) if execution.count else 2
    with engine.store.connect() as db:
        seeds = list(prior_visual_anchors(db, project, sources, predicate)) if execution.count else []
        for sid, source in sources.items():
            budget.check()
            if source.get("encoder") != encoder.identity:
                continue
            lo, hi = execution_bounds(execution, source, focus)
            if lo >= hi:
                continue
            frames = db.execute("""SELECT f.time,e.vector,e.dtype
                                   FROM frame f JOIN embedding e ON f.image=e.image AND e.model=?
                                   WHERE f.source=? AND f.flags&1<>0 AND f.time>=? AND f.time<? ORDER BY f.time""",
                                (source["encoder"], sid, lo, hi)).fetchall()
            if not frames:
                continue
            matrix = np.stack([np.frombuffer(row["vector"], dtype=np.float16 if row["dtype"] == "f16"
                                            else np.float32).astype(np.float32) for row in frames])
            times = np.array([row["time"] for row in frames])
            ranked = occurrence_anchor_times(times, matrix, matrix @ query_vector, candidate_limit)
            chosen = ranked[:1]
            for seed_sid, at in seeds:
                if seed_sid == sid and lo <= at < hi and all(abs(at - other) >= 8*US for other, _ in ranked[:2]):
                    chosen.append((at, None))
                    break
            for at, score in ranked[1:]:
                if all(abs(at - other) >= 8*US for other, _ in chosen):
                    chosen.append((at, score))
            for rank, (at, score) in enumerate(chosen[:candidate_limit]):
                candidates.append((rank, -score if score is not None else None, sid,
                                   max(lo, at-4*US), min(hi, at+4*US), at))
    shortlisted = sorted(candidates, key=lambda item: (item[0], float("-inf") if item[1] is None else item[1]))[:8]
    inspection["shortlisted"] = len(shortlisted)

    def inspected():
        inspection["reviewed"] += 1

    for _, score, sid, start, end, at in shortlisted:
        if cancelled.is_set() or not budget.remaining():
            inspection["failures"].append(provider_failure(QueryStopped("Search stopped before all candidates were checked."),
                                                           cancelled, "visual_occurrence_verification"))
            break
        bounds = dict(video_id=sid, start=start, end=end)
        bounds.update({"origin": "prior_frame_citation"} if score is None else {"score": round(-score, 4)})
        ranges.append(bounds)
        try:
            row = verify_occurrence_frames(engine.store, engine.reasoner, sources[sid], start, end, predicate, budget,
                                           required=required, on_inspected=inspected,
                                           anchor_at=at if score is None else None)
        except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
            inspection["failures"].append(provider_failure(error, cancelled, "visual_occurrence_verification"))
            continue
        if row:
            rows.append(row)
            if execution.count and sum(bool(item.get("occurrence_verified")) for item in rows) >= execution.count:
                break
    return rows, ranges


def event_context_rows(store, sources, events, speech, *, seconds=30*US):
    """Return bounded before/during/after evidence for each selected event."""
    result = []
    for number, event in enumerate(events, 1):
        source = sources.get(event["video_id"])
        if source is None:
            continue
        start, end = event["start"], event["end"]
        spans = (("Before", max(0, start-seconds), start),
                 ("During", start, end),
                 ("After", end, min(source["duration"], end+seconds)))
        for phase, left, right in spans:
            if left >= right:
                continue
            lane = [row for row in temporal_records(store, source, (left, right), speech)
                    if left <= row["start"] < row["end"] <= right]
            if phase == "During":
                lane.insert(0, event)
            seen = set()
            for row in lane:
                identity = row_identity(row)
                if identity in seen:
                    continue
                seen.add(identity)
                result.append(row | {"event_index": number, "sequence_phase": phase,
                                     "region": dict(video_id=source["id"], start=left, end=right)})
                if len(seen) >= 4:
                    break
    return result


def event_context_reply(rows):
    groups = {}
    for row in rows:
        phases = groups.setdefault(row["event_index"], {})
        phases.setdefault(row["sequence_phase"], []).append(row["answer"])
    parts = []
    for number in sorted(groups):
        parts.append(f"**Event {number}**")
        for phase in ("Before", "During", "After"):
            texts = groups[number].get(phase)
            if texts:
                parts.append(f"{phase}: " + " / ".join(texts[:3]))
    return "\n\n".join(parts)


def review_events(engine, sources, rows, query, speech, temporal, desired, invoke, budget, focus, execution,
                  *, previous=(), visual_limit=2, batches=None):
    """Review indexed candidates and their phase evidence before publishing a timeline."""
    from .reaction_verification import predicate_requirements, verify_occurrence_frames

    candidates = rows[:10]
    if not candidates:
        return [], 0
    packet, lanes = {}, {}
    event_packet_limit = context_budget(engine.store, engine.settings)["effective_bytes"]
    for index, event in enumerate(candidates, 1):
        if not budget.remaining():
            break
        if any(row["video_id"] == event["video_id"] and row["sequence_phase"] == "During"
               and row["start"] < event["end"] and event["start"] < row["end"] for row in previous):
            continue
        alias = f"C{index}"
        around = event_context_rows(engine.store, sources, [event], speech) if temporal else [
            event | {"sequence_phase": "During"}]
        around = playable_rows(engine.store, around, sources, speech)
        lane, seen = {}, set()
        lo, hi = execution_bounds(execution, sources[event["video_id"]], focus)
        for row in around:
            phase = row["sequence_phase"]
            refs = {ref["id"] for ref in row["evidence"]}
            if not lo <= row["start"] < row["end"] <= hi or not refs or refs <= seen:
                continue
            seen.update(refs)
            lane[f"E{len(lane)+1}"] = row
        if not any(row["sequence_phase"] == "During" for row in lane.values()):
            continue
        candidate_packet = {name: dict(phase=row["sequence_phase"], start=row["start"], end=row["end"],
                                    text=row["answer"][:400], provenance=sorted({ref["kind"] for ref in row["evidence"]}))
                         for name, row in lane.items()}
        if len(encode(packet | {alias: candidate_packet}).encode("utf-8")) + 2400 > event_packet_limit:
            continue
        lanes[alias] = event, lane
        packet[alias] = candidate_packet
    if not lanes:
        return [], 0
    if batches is not None:
        batches.append([dict(source_id=event["video_id"], candidate_id=event["id"],
                             start=event["start"], end=event["end"]) for event, _ in lanes.values()])
    section = object_schema(dict(phase=choice(["Before", "During", "After"]), description=short_text(360),
                                  refs=array_of(short_text(8), 4)))
    schema = object_schema(dict(events=array_of(object_schema(dict(
        id=choice(list(lanes)), state=choice(["supported", "unresolved_visual", "irrelevant"]),
        phases=array_of(section, 3))), len(lanes))))
    event_criteria = ("Assess each candidate against the specific requested event predicate. "
                      "Reject an activity or change that does not establish that predicate. ")
    if not temporal and global_event_request(query):
        event_criteria = ("Rank candidates by relevance to the request. Require evidence for any requested "
                          "actor, action or other restriction. Prefer distinct developments, consequential "
                          "decisions, discoveries or setbacks. Explain what changed or why it mattered when "
                          "the supplied evidence supports it. Speech can establish a stated decision. "
                          "Omit isolated chatter and repeated descriptions. ")
    result = invoke(
        event_criteria + "Speech cannot prove a visual act. Use "
        "unresolved_visual for plausible actions or outcomes that the index does not establish. Only include "
        "evidenced phase summaries that explain the event; omit unrelated dialogue and repetitive observations. "
        "Use the supplied phase aliases from the same candidate, and include a During phase for supported events. "
        "Treat the supplied intervals as approximate. Preserve meaningful action, decision and outcome. "
        "If evidence is weak return fewer events. Request: " + encode(query) + " Indexed candidates: " + encode(packet),
        schema, 1450, "event_context_review")
    selected, accepted, inspected = [], 0, 0
    required = None
    by_id = {}
    for item in result["events"]:
        alias = item["id"]
        by_id[alias] = item if alias not in by_id else None
    for alias, item in by_id.items():
        if accepted >= desired or not budget.remaining():
            break
        if not item or alias not in lanes or item["state"] == "irrelevant":
            continue
        event, lane = lanes[alias]
        if any(row["video_id"] == event["video_id"] and row["sequence_phase"] == "During"
               and row["start"] < event["end"] and event["start"] < row["end"] for row in selected):
            continue
        phases = []
        if item["state"] == "unresolved_visual":
            frame_times = [ref["time"] for ref in event["evidence"] if ref["kind"] == "frame"]
            if inspected >= visual_limit or not frame_times or budget.remaining() < 5:
                continue
            inspected += 1
            at = frame_times[len(frame_times)//2]
            try:
                if required is None:
                    required = predicate_requirements(query, invoke)
                if not required:
                    continue
                match = verify_occurrence_frames(engine.store, engine.reasoner, sources[event["video_id"]],
                                                 max(event["start"], at-4*US), min(event["end"], at+4*US),
                                                 query, budget, required=required)
            except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError):
                continue
            if not match or not match["occurrence_verified"]:
                continue
            phases.append(match | {"sequence_phase": "During"})
        used_phases = {row["sequence_phase"] for row in phases}
        for phase in item["phases"]:
            name, refs = phase["phase"], phase["refs"]
            if (name in used_phases or not refs or not phase["description"].strip()
                    or any(ref not in lane or lane[ref]["sequence_phase"] != name for ref in refs)):
                continue
            support = [lane[ref] for ref in dict.fromkeys(refs)]
            evidence = {ref["id"]: ref for row in support for ref in row["evidence"]}
            if (name == "During" and "visual" in execution.required
                    and not any(ref["kind"] == "frame" for ref in evidence.values())):
                continue
            reported = name == "During" and all(ref["kind"] == "transcript" for ref in evidence.values())
            phases.append(dict(id=key("event-phase", event["id"], name, list(evidence)),
                               video_id=event["video_id"], start=min(row["start"] for row in support),
                               end=max(row["end"] for row in support), kind="reviewed_event_context",
                               answer=("Speech report: " if reported else "") + phase["description"],
                               evidence=list(evidence.values()), citations=support,
                               event_basis="reported_speech" if reported else "indexed_context",
                               sequence_phase=name))
            used_phases.add(name)
        if ("During" in used_phases and ("speech" not in execution.required or any(
                ref["kind"] == "transcript" for row in phases for ref in row["evidence"]))):
            accepted += 1
            selected.extend(row | {"event_index": accepted} for row in phases)
    return selected, accepted


def tool_records(engine, project, command, sources, speech, focus, cancelled, budget):
    budget.check()
    videos = list(sources)
    tool, query = command["tool"], command["query"]
    ordinal = command["video"]
    ordinal_applied = bool(command.get("ordinal_scope_applied"))
    if ordinal:
        if 1 <= ordinal <= len(videos):
            videos = [videos[ordinal-1]]
            ordinal_applied = True
        elif tool == "search":
            # Let project search report the requested recording as outside the selected scope.
            ordinal_applied = False
        else:
            return [], []
    execution = command.get("execution")
    if execution:
        videos = [sid for sid in videos if sid in execution.source_ids]
    if tool == "occurrences" and not command.get("verify_occurrences") and (
            not execution or execution.required != ("speech",)):
        return [], []
    if tool in {"episode_plan", "events", "occurrences", "sequence"}:
        return structured_records(engine, project, {sid: sources[sid] for sid in videos},
                                  execution, query, speech, focus, cancelled, budget,
                                  occurrence_requirements=command.get("occurrence_requirements", ()),
                                  occurrence_inspection=command.get("occurrence_inspection"),
                                  search_diagnostics=command.get("project_search_diagnostics"),
                                  ordinal_applied=ordinal_applied)
    if tool == "temporal":
        relation_query = (strip_recording_reference(query)
                          if ordinal_applied and RECORDING_ORDINAL.search(query) else query)
        relation = parse_relation(relation_query)
        diagnostics = command.get("relation_diagnostics")
        if relation is not None and relation.described and videos and command["part"] != "range":
            def update(**values):
                if diagnostics is not None:
                    diagnostics.update(kind=relation.kind, anchors=list(relation.anchors), **values)

            modality = relation_context_modality(query, relation)
            if modality == "speech" and not speech:
                update(state="speech_excluded",
                       message="Speech evidence is excluded from this request, so the requested "
                               "surrounding speech cannot be retrieved.")
                return [], []

            def retrieve(anchor_query, include_speech, selected):
                result = search_project(engine, project, "selected", selected, anchor_query, include_speech,
                                        cancelled, allow_visual_suggestions=False,
                                        deadline=getattr(budget, "until", None),
                                        ordinal_applied=ordinal_applied)
                search_diagnostics = command.get("project_search_diagnostics")
                if isinstance(search_diagnostics, dict):
                    record_search_coverage(search_diagnostics, result)
                return result

            active_sources = {sid: sources[sid] for sid in videos}
            resolution = resolve_relation(engine, project, active_sources, relation,
                                          speech=speech, retrieve=retrieve)
            if resolution["status"] == "resolved":
                anchors = resolution["anchors"]
                labels = [anchor_label(anchor, sources[anchor["video_id"]]) for anchor in anchors]
                context = surrounding_evidence(
                    engine.store, active_sources, relation, anchors, speech=speech, modality=modality,
                    playable=playable_rows, window=relation.window,
                )
                if context["status"] == "context":
                    if relation.kind == "between":
                        notice = (f"Anchor intervals located at {' and '.join(labels)}. Retrieved evidence only "
                                  "between them. Anchor boundaries and event causality remain approximate.")
                    else:
                        side = "before" if relation.kind == "before" else "after"
                        notice = (f"Anchor interval located at {labels[0]}. Retrieved evidence only {side} it "
                                  "within the indexed interval. Anchor boundaries and event causality remain approximate.")
                    update(state="context", anchor_rows=anchors, anchor_labels=labels,
                           phase=context["phase"], notice=notice, message="")
                    return context["rows"], context["ranges"]
                reason = context.get("reason")
                if reason == "recording_start":
                    message = (f"The anchor was located at {labels[0]}, but the recording starts there, "
                               "so no earlier interval is available to inspect.")
                elif reason == "recording_end":
                    message = (f"The anchor was located at {labels[0]}, but the recording ends there, "
                               "so no later interval is available to inspect.")
                elif reason == "overlap":
                    message = (f"The anchor intervals at {' and '.join(labels)} overlap or are adjacent, "
                               "so no interval lies between them.")
                elif reason == "different_recordings":
                    message = ("The two anchor events are in different recordings, so the index has no "
                               "single interval between them.")
                else:
                    side = {"before": "before", "after": "after", "between": "between"}[relation.kind]
                    message = (f"The anchor was located at {' and '.join(labels)}, but the index has no "
                               f"playable evidence in the requested {side} interval.")
                update(state="empty_context", anchor_rows=anchors, anchor_labels=labels,
                       message=message, context_reason=reason,
                       notice=f"Anchor interval located at {' and '.join(labels)}. No surrounding "
                              "evidence matched on the requested side.")
                return [], context.get("ranges", [])
            if resolution["status"] == "ambiguous":
                update(state="ambiguous", message=resolution["message"], count=resolution.get("count", 0),
                       incomplete_coverage=bool(resolution.get("incomplete_coverage")),
                       notice="Ambiguous anchor: multiple distinct evidence intervals matched. "
                              "No single anchor was selected.")
            elif resolution["status"] == "speech_only_mention":
                update(state="speech_only_mention", message=resolution["message"],
                       incomplete_coverage=bool(resolution.get("incomplete_coverage")),
                       notice="A spoken mention was not treated as proof of the described event. "
                              "No anchor timestamp was assumed.")
            elif resolution["status"] == "speech_excluded":
                update(state="speech_excluded", message=resolution["message"],
                       notice="Speech evidence is excluded from this request.")
            else:
                incomplete = bool(resolution.get("incomplete_coverage"))
                update(state=resolution["status"], message=resolution.get("message", ""),
                       incomplete_coverage=incomplete,
                       notice=("Some selected recordings were not searched, so no unique anchor interval "
                               "was established for the full scope." if incomplete else
                               "No supported anchor interval was found. No event timestamp was invented."))
            return [], []
        if not ordinal and focus and command["part"] in {"before", "after"}:
            videos = [focus["video_id"]] if focus["video_id"] in videos else []
        rows, ranges = [], []
        for sid in videos[:8]:
            budget.check()
            bounds = source_range(command, sources[sid], focus)
            if bounds and bounds[0] < bounds[1]:
                if (command["part"] == "range" and speech
                        and re.search(r"\b(?:around|about|approximately|roughly|near)\b", query, re.I)):
                    pad = 12 * US
                    bounds = (max(0, bounds[0] - pad), min(sources[sid]["duration"], bounds[1] + pad))
                ranges.append(dict(video_id=sid, start=bounds[0], end=bounds[1]))
                scoped_detail = (speech and not command.get("slice_words")
                                 and bool(temporal_topics(query, explicit_range=command["part"] == "range"))
                                 and (SPEECH.search(query) or command["part"] in {"range", "clock"}))
                nearby_speech = speech and command["part"] == "clock" and bool(clock_direction(query))
                bounded_region = command["part"] in {"range", "beginning", "middle", "ending"}
                all_speech = speech and bounded_region and bounds[1] - bounds[0] <= 150 * US
                if all_speech:
                    scoped_detail = False
                records = temporal_records(engine.store, sources[sid], bounds, speech,
                                           slice_words=bounded_region or bool(command.get("slice_words")),
                                           detail_query=query if scoped_detail else None,
                                           nearby_speech=nearby_speech, all_speech=all_speech,
                                           include_spanning=command["part"] == "clock" and not bounded_region)
                if _explicit_speech_only(query):
                    records = [row for row in records
                               if any(ref["kind"] == "transcript" for ref in row["evidence"])]
                rows.extend(row for row in records if not bounded_region
                            or bounds[0] <= row["start"] < row["end"] <= bounds[1])
        return rows, ranges
    if tool in {"clarify","acoustic_event"}:
        return [], []
    if tool == "cross_comparison":
        return cross_records(engine, project, sources, videos, command, speech, cancelled, budget, focus,
                             ordinal_applied=ordinal_applied), []
    if tool == "visual_comparison":
        rows = []
        targets = command["targets"]
        generic = (len(targets) == 1 and
                   targets[0].strip().rstrip("?.!").casefold() == query.strip().rstrip("?.!").casefold())
        if generic:
            # "What locations or structures appear in both recordings?" has no single
            # named target; rank visible candidates per source instead of searching
            # the whole question as if it were an object name.
            pool = playable_rows(engine.store,
                                 discovery_pool(engine.store, [sources[sid] for sid in videos], speech),
                                 sources, speech)
            qualifiers = location_qualifiers(query)
            for sid in videos[:8]:
                budget.check()
                visible = [row for row in pool
                           if row["video_id"] == sid and any(ref["kind"] == "frame" for ref in row["evidence"])
                           and all(cue.search(row["answer"]) for cue in qualifiers)]
                ranked, _ = rank_shortlist(visible, {sid: sources[sid]["duration"]}, 4, query)
                rows.extend(row | {"comparison_target": targets[0]} for row in ranked)
            return rows, []
        for target in targets:
            for sid in videos[:8]:
                budget.check()
                result = search_project(engine, project, "selected", [sid], "Find " + target, False, cancelled,
                                        allow_visual_suggestions=False, deadline=budget.until,
                                        ordinal_applied=ordinal_applied)
                search_diagnostics = command.get("project_search_diagnostics")
                if isinstance(search_diagnostics, dict):
                    record_search_coverage(search_diagnostics, result)
                rows.extend(row | {"comparison_target": target} for row in result["findings"][:3]
                            if any(ref["kind"] == "frame" for ref in row.get("evidence", [])))
        return rows, []
    if tool in {"stories", "reactions"}:
        rows = []
        for sid in videos:
            budget.check()
            if tool == "stories" and speech:
                rows.extend(story_records(engine.store, sources[sid], query))
            elif tool == "reactions":
                rows.extend(reaction_records(engine.store, sources[sid], query, speech))
        return rows, []
    if tool == "speech":
        rows = []
        if speech:
            for sid in videos:
                budget.check()
                rows.extend(conversation_records(engine.store, sources[sid], query,
                    semantic_quota=2 if command.get("semantic_speech") else 0))
            rows.sort(key=lambda row: (-(row.get("search_hits") or 0),
                                       -(row.get("search_strength") or 0),
                                       -(row.get("search_dense") or 0)))
        return rows, []
    if tool == "causal":
        rows = []
        for sid in videos:
            source = sources[sid]
            if source["duration"] <= 180*US:
                rows.extend(temporal_records(engine.store, source, (0, source["duration"]), speech))
            else:
                rows.extend(conversation_records(engine.store, source, query) if speech else [])
        return rows, []
    if tool == "discovery":
        durations = {sid: sources[sid]["duration"] for sid in videos}
        user_query = command.get("user_query", query)
        spec = command.get("clip_spec") if execution else parse_clip_duration(user_query)
        if spec is not None:
            # Explicit-length speech-backed requests use native continuous windows.
            # Do not quietly substitute short clips or invent visual-only highlights.
            if not speech or re.search(r"\b(?:visual(?:ly)?|visible|silent|without speech)\b", user_query, re.I):
                return [], []
            rows = window_rows(engine.store, {sid:sources[sid] for sid in videos}, spec, user_query, budget)
            if rows:
                rows[0]["ranking"] = dict(considered=len(rows), requested=spec.count,
                    pool_distribution=distribution(rows, durations), shortlist_distribution=distribution(rows, durations))
            return rows, []
        if CREATOR.search(user_query) and CLIP_ENDINGS.search(user_query):
            pool = terminal_records(engine.store, {sid: sources[sid] for sid in videos}, False)
            pool = playable_rows(engine.store, pool, sources, False)
            rows = [row | {"editorial": True} for row in pool]
            considered = len(pool)
        else:
            pool = playable_rows(engine.store, discovery_pool(engine.store, [sources[sid] for sid in videos], speech),
                                 sources, speech)
            contrast = re.search(r"\bcontrast\s+between\s+(.+?)\s+and\s+([^?.]+)", user_query, re.I)
            if contrast:
                if re.search(r"\bscenes?\b", user_query, re.I):
                    pool = [row for row in pool if any(ref["kind"] == "frame" for ref in row["evidence"])]
                with stage("candidate_ranking"):
                    left, left_count = rank_shortlist(pool, durations, 6, contrast[1])
                    right, right_count = rank_shortlist(pool, durations, 6, contrast[2])
                rows = [row for i in range(max(len(left), len(right))) for lane in (left, right) for row in lane[i:i+1]]
                considered = max(left_count, right_count)
            else:
                with stage("candidate_ranking"):
                    rows, considered = rank_shortlist(pool, durations, 12, user_query)
        single = re.search(r"^\s*(?:please\s+)?(?:suggest|pick|recommend|find|give|select|propose|choose)"
                           r"(?:\s+me)?\s+(?:a|one)\s+(?:[\w-]+\s+){0,4}(?:clip|highlight|moment)\b",
                           user_query, re.I)
        requested = (execution.count or execution.count_min or (min(3, execution.count_max) if execution.count_max else 0)
                     if execution else 0) or (1 if single else requested_count(user_query))
        if rows:
            rows[0]["ranking"] = dict(considered=considered, requested=requested,
                pool_distribution=distribution(pool, durations), shortlist_distribution=distribution(rows, durations))
        return rows, []
    if tool == "relationships":
        return objective_records(engine, project, sources, videos, query, speech, focus, budget), []
    if tool in {"overview", "progression"}:
        rows = []
        for sid in videos:
            budget.check()
            rows.extend(whole_records(engine.store, sources[sid], speech))
        return rows, []
    if ((tool == "search" and (explicit_mixed(command.get("user_query") or query)
                               or (execution and execution.tool == "search"
                                   and {"speech", "visual"} <= set(execution.required))))
            and speech):
        rows = mixed_component_rows(engine, project, {sid: sources[sid] for sid in videos},
                                    command.get("user_query") or query, speech, cancelled, budget,
                                    execution, semantic_speech=bool(command.get("semantic_speech")))
        if rows:
            return rows, []
    match = search_project(engine, project, "selected", videos, query, speech, cancelled,
                           allow_visual_suggestions=False, deadline=budget.until,
                           ordinal_applied=ordinal_applied)
    search_diagnostics = command.get("project_search_diagnostics")
    if isinstance(search_diagnostics, dict):
        record_search_coverage(search_diagnostics, match)
    return match["findings"], []


def passage_terms(text):
    terms = set()
    for word in salient_words(text):
        stem = re.sub(r"s$", "", word) if len(word) == 4 else word
        terms.add(stem[:-1] if len(stem) >= 4 and stem[-1] == stem[-2] else stem)
    return terms


def reciprocal_action(text, terms):
    """Find the same candidate action attributed to both sides of a spoken exchange."""
    first, second = set(), set()
    for match in re.finditer(r"\b(i|we|you)\s+(?:(?:will|can|would|should|then|now)\s+)?([a-z]+)\b",
                             text, re.I):
        (second if match[1].lower() == "you" else first).update(passage_terms(match[2]))
    return bool(first & second & terms)


def cross_records(engine, project, sources, videos, command, speech, cancelled, budget, focus=None,
                  ordinal_applied=False):
    from .audio_index import speech_findings
    from .source_units import utterance_units

    targets = command["targets"]
    region = project_comparison(command["query"])
    ending = region and region[0] == "ending"
    shared_speech = speech and any(SPEECH.search(text) for text in [command["query"],*targets])
    rows = []
    if focus and focus["video_id"] in videos and focus.get("prior_query") in targets:
        index=videos.index(focus["video_id"])
        if re.search(r"\bearlier recording",command["query"],re.I):
            videos=videos[:index]
        elif re.search(r"\blater recording",command["query"],re.I):
            videos=videos[index+1:]
        else:
            videos=[sid for sid in videos if sid!=focus["video_id"]]
        with engine.store.connect() as db:
            for evidence in focus.get("evidence",[]):
                ref=evidence_record(db,focus["video_id"],evidence["id"],kind=evidence["kind"])
                if ref and ref["kind"]=="transcript" and speech:
                    rows.append(dict(id=ref["id"],video_id=focus["video_id"],kind="transcript",
                                     start=ref["start"],end=ref["end"],answer=ref["text"],evidence=[ref],
                                     comparison_target=targets[0]))
    for sid in videos[:8]:
        budget.check()
        for target in targets:
            budget.check()
            lookup = command.get("lookup", target)
            spoken = shared_speech
            if region and region[0] == "causal":
                ordinal = RECORDING_ORDINAL.search(target)
                if ordinal and ORDINALS[ordinal[1].lower()] != list(sources).index(sid) + 1:
                    continue
                speech_cue = re.search(r"\b(?:mentioned|discussed|said|talked about)\b", target, re.I)
                spoken = speech and bool(speech_cue)
                if speech_cue and not command.get("lookup"):
                    lookup = target[:speech_cue.start()].strip()
            expanded_terms = set()
            reciprocal = False
            if ending:
                candidates = terminal_records(engine.store,{sid:sources[sid]},False)[:2]
            elif spoken:
                terms = question_topics(lookup, prefer_subjects=True)
                expanded_terms = passage_terms(lookup) if command.get("lookup") else set()
                reciprocal = bool(re.search(r"\b(?:alternat\w*|take turns|taking turns|each other|switch\w*)\b",
                                            target, re.I))
                with engine.store.connect() as db:
                    native = speech_findings(db, sid, lookup, limit=12)
                    candidates = [row | {"video_id": sid} for row in native]
                    if expanded_terms:
                        candidates += [
                            row for row in utterance_units(db, sid)
                            if expanded_terms & passage_terms(row["answer"])
                        ]
                        candidates.sort(key=lambda row: (
                            -int(reciprocal and reciprocal_action(row["answer"], expanded_terms)),
                            -len(expanded_terms & passage_terms(row["answer"])),
                            -sum(len(passage_terms(ref["text"]) & expanded_terms) for ref in row["evidence"]),
                            row["kind"] != "source_utterances"))
            else:
                relationship = region and region[0] in {"causal", "identity"}
                result = search_project(engine,project,"selected",[sid],lookup,False,cancelled,
                                        allow_visual_suggestions=relationship,deadline=budget.until,
                                        ordinal_applied=ordinal_applied)
                search_diagnostics = command.get("project_search_diagnostics")
                if isinstance(search_diagnostics, dict):
                    record_search_coverage(search_diagnostics, result)
                candidates = result["findings"][:5]
            terms = question_topics(lookup, prefer_subjects=True)
            candidates = [row for row in candidates if ending or relevant(row,terms,spoken=spoken) or
                          (spoken and command.get("lookup") and passage_terms(command["lookup"]) & passage_terms(row["answer"]))]
            if not candidates and not ending and not spoken and relationship:
                candidates = result["suggestions"][:2]
            if candidates:
                title = target
                rows.extend(row | {"comparison_target": title, "comparison_subject":target,
                                   "comparison_score":len(terms & salient_words(row["answer"])),
                                   "comparison_reciprocal": bool(reciprocal and expanded_terms and
                                       reciprocal_action(row["answer"], expanded_terms))}
                            for row in candidates[:2])
    return rows


def objective_records(engine, project, sources, videos, query, speech, focus, budget):
    from .project_knowledge import relationships, section

    engine.project_knowledge.refresh(project, include_speech=speech, seconds=min(1.5, budget.remaining()))
    terms = objective_terms(query, focus)
    requested = tuple("word:" + word for word in sorted(terms)[:12])
    records = []
    with engine.store.connect() as db:
        active_focus = {k: focus[k] for k in ("video_id", "start", "end")} if focus else None
        links = relationships(db, project, include_speech=speech, videos=videos, limit=6, focus=active_focus,
                              requested=requested if not focus else (), kinds=("fulfillment", "preparation"))
        for link in links:
            for item in (link["left"], link["right"]):
                records.append(dict(item, answer=item["text"], status=link["state"],
                                    uncertainty=link["uncertainty"]))
        goals = []
        for sid in videos:
            budget.check()
            source = sources[sid]
            bundle = engine.store.multimodal(sid, source["context_version"]) or {}
            candidates = list(episode_rows(db, source, bundle.get("episodes", []), speech))
            if not terms and not focus and candidates:
                goals.extend(row | {"status": "spoken_plan"} if row["kind"] == "episode_objectives" else row
                             for row in candidates)
                continue
            scoped_goals = [row for row in candidates if row["kind"] == "episode_objectives"
                            and (not terms or words(row["answer"]) & terms)]
            for goal in even(scoped_goals, 6):
                goals.append(goal | {"status": "unconfirmed"})
                anchor = salient_words(goal["answer"]) - {"want", "need", "plan", "intend", "obtain"}
                related = [row for row in candidates if row["kind"] in {"episode_activity", "episode_outcomes",
                            "episode_events"} and row["end"] > goal["start"]
                            and len(salient_words(row["answer"]) & anchor) >= min(2, len(anchor)) and anchor]
                if related:
                    candidate = max(related, key=lambda row: (
                        row["kind"] == "episode_outcomes", len(salient_words(row["answer"]) & anchor), -row["start"]))
                    status = ("in_progress" if candidate["kind"] in {"episode_activity", "episode_events"}
                              else "related_evidence")
                    goals.append(candidate | {"status": status})
        if not goals:
            intentions = section(db, project, ["objective", "requirement"], speech, limit=5,
                                 requested=requested, videos=videos)
            goals = [dict(item, answer=item["text"], kind="episode_objectives", status="unconfirmed")
                     for item in intentions]
        spoken = spoken_intentions(db, sources, videos, terms) if speech and not focus else []
    known = {normalized_claim(row["answer"]) for row in records + goals}
    spoken = [row for row in spoken if normalized_claim(row["answer"]) not in known]
    linked_text = {row["answer"].casefold() for row in records if row.get("status") == "supported"}
    if not terms and not focus:
        primary = [row for row in goals if row["kind"] == "episode_objectives" or row.get("status") == "unconfirmed"]
        rest = [row for row in goals if not (row["kind"] == "episode_objectives" or row.get("status") == "unconfirmed")]
        mixed = [row for pair in zip_longest(primary[:10], spoken[:8]) for row in pair if row is not None]
        return records[:6] + mixed + primary[10:] + rest
    return (records[:8] + [row for row in goals if row["answer"].casefold() not in linked_text][:10]
            + spoken[:8])


PLAN_SCAFFOLD = set("plan plans planned planning discuss discussed discussing discussion talk talked mention mentioned "
                    "player players speaker speakers people person participant participants host hosts team "
                    "include including relevant evidence those these available only short checklist based list "
                    "intend intended intention intentions intent idea ideas want wanted need needed did does "
                    "make made give provide show summary summarise summarize".split())
INTENT = re.compile(r"\b(?:let'?s|let us|we(?:'ll| will| need to| have to| should| gotta| got to| are going to| want to| "
                    r"must| can)|i(?:'ll| will| need to| have to| want to| am going to|'m going to| should| plan to)|"
                    r"you (?:need|have|should|want) to|(?:the|our|my) (?:plan|goal|idea|objective) (?:is|was)|"
                    r"first,? we|then we|next,? we|after that,? we)\b", re.I)


def objective_terms(query, focus=None):
    target = words(focus.get("text", "") if focus else query) - RELATION_FILLER - PLAN_SCAFFOLD
    return {word for word in target if len(word) > 2}


def spoken_intentions(db, sources, videos, terms, limit=10, buckets=10):
    rows = []
    for sid in videos:
        source = sources[sid]
        candidates = []
        for row in db.execute("SELECT id,start,end,text FROM transcript WHERE source=? ORDER BY start,id", (sid,)):
            text = row["text"].strip()
            if len(text) < 24 or not INTENT.search(text):
                continue
            overlap = len(words(text) & terms) if terms else 0
            if terms and not overlap:
                continue
            candidates.append((overlap * 3 + min(len(text), 240) / 240, row))
        if not candidates:
            continue
        span = max(1, source["duration"] // buckets)
        best = {}
        for score, row in candidates:
            slot = row["start"] // span
            if slot not in best or score > best[slot][0]:
                best[slot] = (score, row)
        chosen = sorted(best.values(), key=lambda item: -item[0])[:limit]
        seen = {item[1]["id"] for item in chosen}
        chosen += sorted((item for item in candidates if item[1]["id"] not in seen), key=lambda item: -item[0])[
            :max(0, limit - len(chosen))]
        for _, row in sorted(chosen, key=lambda item: item[1]["start"]):
            rows.append(dict(id=row["id"], video_id=sid, start=row["start"], end=row["end"], kind="transcript",
                             answer=row["text"], status="spoken_plan",
                             evidence=[dict(id=row["id"], kind="transcript")]))
    return rows


def compact_scope(store, project, sources, rows, speech, tool, query, max_bytes):
    from .project_knowledge import relationships

    with store.connect() as db:
        relationships_in_scope = relationships(db, project, include_speech=speech, videos=list(sources),
                                             limit=20, kinds=("fulfillment", "preparation", "continuation"))
    identities = {}
    for row in rows:
        identities.setdefault((row["video_id"], normalized_claim(row["answer"])), {})[row_identity(row)] = row
    rows = list(rows)
    links = []
    for link in relationships_in_scope:
        endpoints = []
        for side in ("left", "right"):
            item = link[side]
            identity = (item["video_id"], normalized_claim(item["text"]))
            history = identities.get(identity, {})
            matching = [k for k, row in history.items()
                        if row["start"] < item["end"] and row["end"] > item["start"]]
            if len(matching) == 1:
                endpoints.append(matching[0])
                continue
            projected = playable_rows(store, [item | {"answer": item["text"]}], sources, speech)
            if projected:
                row = with_phase(projected[0], sources[item["video_id"]])
                rows.append(row)
                key_value = row_identity(row)
                identities.setdefault(identity, {})[key_value] = row
                endpoints.append(key_value)
        if len(endpoints) == 2:
            links.append((*endpoints, link["kind"], link["state"]))
    return knowledge_context(store, sources, rows, speech, query, max_bytes,
                             editorial=tool == "discovery", links=links)


def co_timed_visuals(store, sources, rows, anchors=3, pad=15 * US):
    present = {row_identity(row) for row in rows}
    result = []
    used = 0
    for row in rows:
        result.append(row)
        if row["kind"] != "transcript" or used >= anchors or row["video_id"] not in sources:
            continue
        used += 1
        source = sources[row["video_id"]]
        bounds = max(0, row["start"] - pad), min(source["duration"], row["end"] + pad)
        visuals = [item for item in playable_rows(store, temporal_records(store, source, bounds, False), sources, False)
                   if row_identity(item) not in present
                   and any(ref["kind"] == "frame" for ref in item["evidence"])]
        for item in visuals[:2]:
            present.add(row_identity(item))
            result.append(item | {"co_timed": row["id"]})
    return result


_MIXED_SPEECH_SCAFFOLD_WORDS = frozenset(
    "say says said saying tell tells told telling speak speaks spoke spoken speaking mention mentions mentioned "
    "mentioning discuss discusses discussed discussing talk talks talked talking warn warns warned explain explains "
    "explained ask asks asked reply replied answer answered quote utterance statement list lists listed recount "
    "recounts recalled recall shout shouts shouted call calls called what which who whom whose where when why how "
    "is are was were be been being can could do does did the a an this that these those their they them it its "
    "she her hers he him his we us our you your i me my themselves ourselves yourself myself himself herself on in at "
    "of to for with and or as about there here while then but too not no also just right start end part video "
    "recording recordings moment moments second seconds minutes hours actually looking searching get got give take "
    "make happening happens happened going go come comes said shown showed".split()
)
_MIXED_VISUAL_SCAFFOLD_WORDS = frozenset(
    "visible visibly visually visual shown show shows showing appears appear appeared appearing look looks looked "
    "looking like scene scenes shot shots screen screens clip clips frame frames video videos footage place places "
    "room rooms setting settings environment environments location locations area areas kind types type what which "
    "who whom whose where when why how is are was were be been being can could do does did the a an this that these "
    "those their they them it its she her hers he him his we us our you your i me my on in at near of to for with "
    "and or as about there here moment moments second seconds while then actually see seen saw notice spot get got "
    "give take make happening happens happened going go come comes making doing said conversation part around "
    "minutes hours start right end explain explains explained".split()
)


def _mixed_terms(text, scaffold):
    from .retrieval import STOP_WORDS, tokens
    return [word for word in dict.fromkeys(tokens(text or ""))
            if (len(word) > 1 or word.isdigit()) and word not in STOP_WORDS and word not in scaffold]


def _mixed_interval_distance(a_start, a_end, b_start, b_end):
    return max(0, max(a_start, b_start) - min(a_end, b_end))


def _mixed_time_bounds(query, source):
    duration = source["duration"]
    try:
        interval = requested_interval(query)
    except ValueError:
        interval = None
    if interval:
        return max(0, interval[0]), min(duration, interval[1])
    clocks = requested_clocks(query)
    if len(clocks) == 1:
        at = clocks[0]
        return max(0, at - 90 * US), min(duration, at + 90 * US)
    minute = re.search(r"\b(?:around|near|at|about)\s+(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?)\b",
                       query, re.I)
    if minute and not clocks:
        scale = 3600 if minute[2].casefold().startswith("h") else 60 if minute[2].casefold().startswith("m") else 1
        at = round(float(minute[1]) * scale * US)
        return max(0, at - 90 * US), min(duration, at + 90 * US)
    if (re.search(r"\b(?:right\s+)?(?:at|near|towards?|by)\s+the\s+(?:very\s+)?end\b|"
                  r"\bend\s+of\s+(?:the\s+)?(?:video|recording|clip|program|session)\b|"
                  r"\bfinal\s+(?:seconds?|minutes?|moments?)\b", query, re.I)):
        return max(0, duration - 120 * US), duration
    if (re.search(r"\b(?:at\s+the\s+)?(?:start|beginning|opening)\b|\bfirst\s+(?:minute|minutes|seconds?)\b",
                  query, re.I)
            and not re.search(r"\bwhen\s+they\b", query, re.I)):
        return 0, min(duration, 120 * US)
    return None


def _mixed_speech_cluster(rows, visual_rows, threshold=35 * US):
    if not rows:
        return []
    best, best_score = [], -1.0
    for index, seed in enumerate(rows[:10]):
        center = (seed["start"] + seed["end"]) // 2
        members = [(i, row) for i, row in enumerate(rows[:10])
                   if abs((row["start"] + row["end"]) // 2 - center) <= threshold]
        score = sum((row.get("search_dense") or 0) + 0.12 * min(2, row.get("search_hits") or 0)
                    for _, row in members) + 0.001 / (index + 1)
        if members and visual_rows:
            lo = min(row["start"] for _, row in members)
            hi = max(row["end"] for _, row in members)
            aligned = [_mixed_interval_distance(lo, hi, row["start"], row["end"])
                       for row in visual_rows[:12]]
            if aligned:
                gap = min(aligned)
                if gap <= 20 * US:
                    score += 0.9 * (1.0 - gap / (20 * US))
        if score > best_score:
            best, best_score = [row for _, row in members], score
    return best[:6]


def _mixed_visual_cluster(rows, threshold=35 * US):
    if not rows:
        return []
    best, best_score = [], -1.0
    for index, seed in enumerate(rows[:12]):
        center = (seed["start"] + seed["end"]) // 2
        members = [(i, row) for i, row in enumerate(rows[:12])
                   if abs((row["start"] + row["end"]) // 2 - center) <= threshold]
        score = sum(1.0 / (i + 1) for i, _ in members) - 0.001 * index
        if score > best_score:
            best, best_score = [row for _, row in members], score
    return best[:4]


def _mixed_transcript_window(db, sid, bounds, terms, limit=4, focus_at=None):
    lo, hi = bounds
    rows = db.execute("""SELECT id,track,start,end,text FROM transcript WHERE source=?
                         AND start>=? AND end<=? AND length(trim(text))>0 ORDER BY start,end,id""",
                      (sid, lo, hi)).fetchall()
    terms = set(terms)
    seen, candidates = [], []
    for row in rows:
        text = row["text"].strip()
        if len(text.split()) < 2:
            continue
        norm = " ".join(re.findall(r"\w+", text.casefold()))
        if any(abs(row["start"] - prior_start) < 1_500_000 and norm == prior_norm
               for prior_start, prior_norm in seen):
            continue
        seen.append((row["start"], norm))
        evidence = dict(row) | {"kind": "transcript"}
        candidate = dict(row) | dict(video_id=sid, kind="transcript", answer=text,
                                     evidence=[evidence], match="direct", verdict="indexed",
                                     mixed_role="speech")
        score = len(terms & salient_words(text)) if terms else 0
        if focus_at is None:
            target = (lo + hi) // 2
        else:
            target = focus_at
        distance = abs((row["start"] + row["end"]) // 2 - target)
        candidates.append((score, -distance, row["start"], candidate))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    chosen = [item[3] for item in candidates[:limit]]
    return sorted(chosen, key=lambda row: (row["start"], row["end"], row["id"]))


def _mixed_visuals_for_anchor(store, source, anchor_bounds, padded_bounds, visual_terms, limit=3):
    candidates = {}
    rows = temporal_records(store, source, padded_bounds, False)
    for row in playable_rows(store, rows, {source["id"]: source}, False):
        if not any(ref["kind"] == "frame" for ref in row["evidence"]):
            continue
        if row["start"] >= padded_bounds[1] or row["end"] <= padded_bounds[0]:
            continue
        candidates[row_identity(row)] = row | {"video_id": source["id"], "mixed_role": "visual"}
    anchor_lo, anchor_hi = anchor_bounds
    terms = set(salient_words(" ".join(visual_terms)))
    ranked = []
    for row in candidates.values():
        support = row["answer"] + " " + row.get("support_text", "")
        relevance = len(terms & salient_words(support)) if terms else 0
        overlap = max(0, min(row["end"], anchor_hi) - max(row["start"], anchor_lo))
        distance = abs((row["start"] + row["end"]) // 2 - (anchor_lo + anchor_hi) // 2)
        ranked.append(((-relevance, -overlap, distance, row["start"], row["id"]), row))
    ranked.sort(key=lambda item: item[0])
    return [row for _, row in ranked[:limit]]


def _mixed_observations_in_bounds(store, source, bounds, visual_terms, limit=3):
    anchor_lo, anchor_hi = bounds
    rows = temporal_records(store, source, bounds, False)
    terms = set(salient_words(" ".join(visual_terms)))
    ranked = []
    for row in playable_rows(store, rows, {source["id"]: source}, False):
        if not any(ref["kind"] == "frame" for ref in row["evidence"]):
            continue
        support = row["answer"] + " " + row.get("support_text", "")
        relevance = len(terms & salient_words(support)) if terms else 0
        overlap = max(0, min(row["end"], anchor_hi) - max(row["start"], anchor_lo))
        distance = abs((row["start"] + row["end"]) // 2 - (anchor_lo + anchor_hi) // 2)
        ranked.append(((-relevance, -overlap, distance, row["start"], row["id"]),
                       row | {"video_id": source["id"], "mixed_role": "visual"}))
    ranked.sort(key=lambda item: item[0])
    return [row for _, row in ranked[:limit]]


def _mixed_speech_regions(rows, threshold=60 * US):
    """Group ranked speech candidates into distinct, time-separated moments."""
    regions = []
    for order, row in enumerate(rows):
        center = (row["start"] + row["end"]) // 2
        nearest = None
        for region in regions:
            gap = abs(center - region["seed"])
            if gap <= threshold and (nearest is None or gap < nearest[0]):
                nearest = (gap, region)
        if nearest is None:
            regions.append(dict(seed=center, order=order, members=[row]))
        else:
            nearest[1]["members"].append(row)
    return regions


def _mixed_balanced_limit(rows, limit):
    """Trim mixed evidence without dropping an entire speech or visual lane."""
    if len(rows) <= limit:
        return list(rows)
    def lane(row):
        evidence = row.get("evidence", [])
        if row.get("mixed_role") == "visual":
            return "visual"
        if any(ref.get("kind") == "frame" for ref in evidence) and not any(
                ref.get("kind") == "transcript" for ref in evidence):
            return "visual"
        if any(ref.get("kind") == "transcript" for ref in evidence):
            return "speech"
        return "other"
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(lane(row), []).append((index, row))
    chosen = []
    order = [name for name in ("speech", "visual", "other") if groups.get(name)]
    while len(chosen) < limit and order:
        progressed = False
        for name in list(order):
            queue = groups[name]
            if not queue:
                order.remove(name)
                continue
            index, row = queue.pop(0)
            chosen.append((index, row))
            progressed = True
            if len(chosen) >= limit:
                break
        if not progressed:
            break
    return [row for _, row in sorted(chosen)]


def mixed_original_frame_rows(engine, sources, rows, query, budget, cancelled, *, max_anchors=2):
    """Inspect bounded original frames only where a mixed question has no indexed visuals."""
    from .reaction_verification import describe_clock_frame
    from .setup_profile import read, verified

    work = []
    for sid, source in sources.items():
        source_rows = [row for row in rows if row["video_id"] == sid]
        if any(any(ref.get("kind") == "frame" for ref in row["evidence"]) for row in source_rows):
            continue
        speech_rows = [row for row in source_rows
                       if any(ref.get("kind") == "transcript" for ref in row["evidence"])]
        if speech_rows:
            work.append((sid, source, speech_rows))
    if not work:
        return [], []
    if not verified(read(engine.store), engine.settings):
        return [], [("unverified", None)]
    output, errors = [], []
    for sid, source, speech_rows in work:
        regions = _mixed_speech_regions(speech_rows)
        points = []
        for region in regions[:max_anchors]:
            # The longest transcript row in a group best represents the moment being discussed.
            anchor_row = max(region["members"], key=lambda row: (
                row["end"] - row["start"], -(row["start"])))
            at = (anchor_row["start"] + anchor_row["end"]) // 2
            if 0 <= at < source["duration"] and all(abs(at - point) >= 5 * US for point in points):
                points.append(at)
        for at in points:
            budget.check()
            if cancelled.is_set():
                break
            try:
                engine.reasoner.authorize(source, {"context", "frames"})
            except ConfigurationError:
                errors.append(("authorization", None))
                break
            progress("frames")
            try:
                sample = describe_clock_frame(engine.store, engine.reasoner, source, at, query, budget)
            except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                errors.append(("inference", error))
                break
            if sample:
                output.append(sample | {"mixed_role": "visual", "co_timed": True})
        if len(output) >= max_anchors * max(1, len(sources)):
            break
    return output, errors


def mixed_component_rows(engine, project, sources, query, speech, cancelled, budget, execution,
                          *, semantic_speech=False):
    """Retrieve independent spoken and visible lanes for a coordinated mixed request."""
    from .audio_index import speech_findings
    from .indexed_lookup import indexed_findings

    components = requested_components(query)
    if not components["mixed"] or not speech or not sources:
        return []
    speech_query = components["speech_query"]
    speech_topic = _mixed_terms(components["speech_clause"], _MIXED_SPEECH_SCAFFOLD_WORDS)
    context_terms = _mixed_terms(components["context_clause"] + " " + components["visual_clause"],
                                 _MIXED_VISUAL_SCAFFOLD_WORDS)
    visual_terms = _mixed_terms(components["visual_query"], _MIXED_VISUAL_SCAFFOLD_WORDS)
    speech_generic = not speech_topic
    source_rows = []
    per_source_limit = max(6, 18 // max(1, len(sources)))
    with engine.store.connect() as db:
        for sid, source in sources.items():
            budget.check()
            bounds = _mixed_time_bounds(query, source)
            speech_rows = []
            if speech_query:
                candidates = speech_findings(
                    db, sid, speech_query, limit=12, bounds=bounds, overlap=bool(bounds),
                    semantic_quota=2 if semantic_speech else 0,
                )
                speech_rows = [dict(row) | {"video_id": sid, "mixed_role": "speech"} for row in candidates]
                if bounds:
                    speech_rows = [row for row in speech_rows
                                   if row["end"] > bounds[0] and row["start"] < bounds[1]]
            visual_search = []
            if visual_terms:
                visual_search = [dict(row) | {"video_id": sid, "mixed_role": "visual"}
                                 for row in indexed_findings(db, source, " ".join(visual_terms),
                                                             False, limit=8)]
                if bounds:
                    visual_search = [row for row in visual_search
                                     if row["end"] > bounds[0] and row["start"] < bounds[1]]
            chosen_speech, chosen_visual = [], []
            if bounds:
                lo, hi = bounds
                for row in speech_rows:
                    if len(chosen_speech) >= 4:
                        break
                    if any(abs(row["start"] - prior["start"]) < 1_500_000
                           and normalized_claim(row["answer"]) == normalized_claim(prior["answer"])
                           for prior in chosen_speech):
                        continue
                    chosen_speech.append(row)
                if not chosen_speech and speech_query:
                    chosen_speech = _mixed_transcript_window(
                        db, sid, bounds, speech_topic or visual_terms, limit=5,
                        focus_at=hi if re.search(r"\bend\b|\bfinal\b", query, re.I)
                        else lo if re.search(r"\bstart\b|\bbeginning\b|\bopening\b", query, re.I)
                        else None)
                anchor_bounds = ((min(row["start"] for row in chosen_speech),
                                  max(row["end"] for row in chosen_speech))
                                 if chosen_speech else bounds)
                chosen_visual = _mixed_visuals_for_anchor(
                    engine.store, source, anchor_bounds, bounds, visual_terms, limit=4)
                if not chosen_visual and visual_search:
                    chosen_visual = sorted(visual_search, key=lambda row: row["start"])[:3]
                if not chosen_speech and chosen_visual and speech_query:
                    visual_lo = min(row["start"] for row in chosen_visual)
                    visual_hi = max(row["end"] for row in chosen_visual)
                    window = (max(lo, visual_lo - 15 * US), min(hi, visual_hi + 15 * US))
                    if window[0] < window[1]:
                        chosen_speech = _mixed_transcript_window(
                            db, sid, window, speech_topic or context_terms or visual_terms, limit=5,
                            focus_at=(visual_lo + visual_hi) // 2)
            elif speech_generic and visual_search:
                cluster = _mixed_visual_cluster(visual_search)
                chosen_visual = sorted(cluster[:3], key=lambda row: (
                    -(_mixed_interval_distance(row["start"], row["end"],
                                               cluster[0]["start"], cluster[0]["end"]) == 0),
                    row["start"]))[:3]
                anchor_lo = min(row["start"] for row in chosen_visual)
                anchor_hi = max(row["end"] for row in chosen_visual)
                padded = (max(0, anchor_lo - 20 * US), min(source["duration"], anchor_hi + 20 * US))
                chosen_speech = _mixed_transcript_window(
                    db, sid, padded, speech_topic or context_terms or visual_terms, limit=5,
                    focus_at=(anchor_lo + anchor_hi) // 2)
                present = {row_identity(row) for row in chosen_visual}
                for row in visual_search:
                    if len(chosen_visual) >= 6:
                        break
                    if row_identity(row) in present:
                        continue
                    if any(_mixed_interval_distance(row["start"], row["end"], item["start"], item["end"]) <= 15 * US
                           for item in chosen_visual):
                        chosen_visual.append(row)
                        present.add(row_identity(row))
            elif speech_rows:
                # Keep three time-separated candidate moments so ambiguous wording in a long
                # recording still reaches the packet, then attach visible evidence around each.
                regions = _mixed_speech_regions(speech_rows)
                speech_bounds = []
                for region in regions[:3]:
                    selected = []
                    for row in region["members"]:
                        if len(selected) >= 3:
                            break
                        if any(abs(row["start"] - prior["start"]) < 1_500_000
                               and normalized_claim(row["answer"]) == normalized_claim(prior["answer"])
                               for prior in selected):
                            continue
                        selected.append(row)
                    for row in selected:
                        if len(chosen_speech) >= 8:
                            break
                        if any(row_identity(row) == row_identity(prior) for prior in chosen_speech):
                            continue
                        chosen_speech.append(row)
                    if selected:
                        speech_bounds.append((min(row["start"] for row in selected),
                                              max(row["end"] for row in selected)))
                    if len(chosen_speech) >= 8:
                        break
                visual_cap = 6
                for anchor_lo, anchor_hi in speech_bounds:
                    if len(chosen_visual) >= visual_cap:
                        break
                    padded = (max(0, anchor_lo - 20 * US),
                              min(source["duration"], anchor_hi + 20 * US))
                    for row in _mixed_visuals_for_anchor(
                            engine.store, source, (anchor_lo, anchor_hi), padded, visual_terms,
                            limit=min(2, visual_cap - len(chosen_visual))):
                        if not any(row_identity(row) == row_identity(prior) for prior in chosen_visual):
                            chosen_visual.append(row)
                if visual_search and len(chosen_visual) < visual_cap:
                    present = {row_identity(row) for row in chosen_visual}
                    for row in visual_search:
                        if row_identity(row) in present:
                            continue
                        if any(_mixed_interval_distance(row["start"], row["end"], lo, hi) <= 15 * US
                               for lo, hi in speech_bounds):
                            chosen_visual.append(row)
                            present.add(row_identity(row))
                        if len(chosen_visual) >= visual_cap:
                            break
            elif visual_search:
                cluster = _mixed_visual_cluster(visual_search)
                chosen_visual = sorted(cluster[:3], key=lambda row: (
                    -(_mixed_interval_distance(row["start"], row["end"],
                                               cluster[0]["start"], cluster[0]["end"]) == 0),
                    row["start"]))[:3]
                anchor_lo = min(row["start"] for row in chosen_visual)
                anchor_hi = max(row["end"] for row in chosen_visual)
                padded = (max(0, anchor_lo - 20 * US), min(source["duration"], anchor_hi + 20 * US))
                chosen_speech = _mixed_transcript_window(
                    db, sid, padded, speech_topic or context_terms or visual_terms, limit=5,
                    focus_at=(anchor_lo + anchor_hi) // 2)
            chosen_speech.sort(key=lambda row: (row["start"], row["end"], row["id"]))
            chosen_visual.sort(key=lambda row: (row["start"], row["end"], row["kind"], row["id"]))
            lanes = ([row | {"mixed_role": "speech"} for row in chosen_speech]
                     + [row | {"mixed_role": "visual", "co_timed": True} for row in chosen_visual])
            source_rows.extend(_mixed_balanced_limit(lanes, per_source_limit))
    return _mixed_balanced_limit(source_rows, 18)


def targeted_neighbors(store, sources, rows, query, speech, budget):
    """Expand strong local matches into nearby indexed evidence with the same topic."""
    terms = salient_words(query)
    additions, seen = [], {row_identity(row) for row in rows}
    for anchor in rows[:3]:
        if not budget.remaining():
            break
        topic = terms & salient_words(anchor["answer"])
        if not topic:
            continue
        source = sources[anchor["video_id"]]
        bounds = (max(0, anchor["start"] - 30*US), min(source["duration"], anchor["end"] + 30*US))
        local = temporal_records(store, source, bounds, speech)
        matching = [row for row in playable_rows(store, local, sources, speech)
                    if len(topic & salient_words(row["answer"])) >= min(2, len(topic))]
        for row in matching:
            identity = row_identity(row)
            if identity not in seen:
                seen.add(identity)
                additions.append(row)
                if len(additions) >= 6:
                    return additions
    return additions


def context_omission_notice(metrics):
    if not isinstance(metrics, dict):
        return ""
    omitted_rows = metrics.get("omitted_rows", 0) or 0
    omitted_episodes = metrics.get("omitted_episodes", 0) or 0
    omitted_relationships = max(0, (metrics.get("available_relationships", 0) or 0)
                                - (metrics.get("included_relationships", 0) or 0))
    shortened = bool(metrics.get("summaries_shortened"))
    if not (omitted_rows or omitted_episodes or omitted_relationships or shortened):
        return ""
    parts = []
    if omitted_rows:
        parts.append(f"{omitted_rows} evidence rows omitted")
    if omitted_episodes:
        parts.append(f"{omitted_episodes} episodes omitted")
    if omitted_relationships:
        parts.append(f"{omitted_relationships} relationships omitted")
    if shortened:
        parts.append("overviews shortened")
    return "The context budget compacted the evidence for this model (" + ", ".join(parts) + ")."


def answer_limits(compact, editorial, query="", recordings=1):
    if compact and re.search(r"\b(?:short|brief|concise|quick)\s+(?:guide|overview|summary|recap)\b", query, re.I):
        return 4, 620
    if compact and recordings >= 2:
        return 10, 2000
    return (12, 2200) if editorial else (20, 4400) if compact else (12, 1550)


def progression_overview(query, sources, tool):
    return len(sources) > 1 and (tool == "progression" or bool(re.search(
        r"\b(?:progress(?:ion|ed|es)?|chang(?:e|es|ed|ing)|evolv\w*|develop\w*|transition\w*)\b",
        query, re.I) and re.search(
        r"\b(?:between|from .{1,40} to|across|the next|each|separately)\b", query, re.I)))


def comparison_overview_route(query, sources, tool):
    return (tool == "overview" and len(sources) >= 2
            and bool(WHOLE_SESSION_COMPARISON.search(query))
            and not TERMINAL_COMPARISON.search(query))


def overview_comparison_covered(claims, aliases, sources):
    groups = [{aliases[ref]["video_id"] for ref in claim["refs"]} for claim in claims]
    order = tuple(sources)
    return (all({sid} in groups for sid in order)
            and all(any({left, right} <= group for group in groups) for left, right in zip(order, order[1:])))


def progression_reply(sources, primary):
    tracks = {sid: [row for row in primary if row["video_id"] == sid] for sid in sources}
    paragraphs = [f"## {Path(source['path']).name}\n\n" +
                  " ".join(row["answer"].rstrip(".") + "." for row in tracks[sid])
                  for sid, source in sources.items() if tracks[sid]]
    transitions = []
    for left, right in zip(sources, list(sources)[1:]):
        ending = next((row for row in tracks[left] if row["phase"] == "Ending"), None)
        beginning = next((row for row in tracks[right] if row["phase"] == "Beginning"), None)
        if ending and beginning:
            transitions.append(f"Late in {Path(sources[left]['path']).name}: {ending['answer']}\n"
                               f"Early in {Path(sources[right]['path']).name}: {beginning['answer']}")
    paragraphs.append("## Progression between recordings\n\n" +
                      ("\n\n".join(transitions) + "\n\nThe indexed intervals establish order. Any direct continuation is uncertain."
                       if transitions else "The index does not establish the transition between recordings."))
    return "\n\n".join(paragraphs)


def format_claims(claims, aliases, *, story=False, objectives=False, group_by_source=None,
                  progression_sections=False, timeline=False, source_name=None):
    sections = {}
    ordered_claims = (sorted(claims, key=lambda claim: min(aliases[ref]["start"] for ref in claim["refs"]))
                      if timeline else claims)
    for claim in ordered_claims:
        kind = claim["type"]
        citations = "[" + ", ".join(ref[1:] for ref in claim["refs"]) + "]"
        marker = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
        if kind == "editorial":
            parts = [f"## {marker.sub('', claim['title']).strip()}",
                     marker.sub("", claim["text"]).strip() + " " + citations]
            if claim.get("hook"):
                parts.append("Suggested hook · " + marker.sub("", claim["hook"]).strip())
            parts.extend(("Why it works · " + marker.sub("", claim["why"]).strip(),
                          "Suggested angle · " + marker.sub("", claim["angle"]).strip()))
            sections.setdefault("", []).append("\n\n".join(parts))
            continue
        refs = [aliases[ref] for ref in claim["refs"]]
        heading = ""
        if group_by_source:
            sids = list(dict.fromkeys(row["video_id"] for row in refs))
            heading = ("Progression between recordings" if progression_sections and len(sids) > 1 else
                       " / ".join(Path(group_by_source[sid]["path"]).name for sid in sids))
        elif story:
            ordered = sorted(refs, key=lambda row: row["start"] + row["end"])
            heading = ordered[len(ordered) // 2].get("phase", "")
        elif objectives:
            kinds = {row["kind"] for row in refs}
            if any(row.get("status") == "spoken_plan" for row in refs) and not kinds & {"outcome", "episode_outcomes"}:
                heading = "Goals and requirements"
            elif kinds & {"outcome", "episode_outcomes"}:
                heading = "Outcomes and open questions"
            elif kinds & {"episode_objectives", "objective", "requirement"}:
                heading = "Goals and requirements"
            else:
                heading = "Progress"
        prefix = "Inference — " if kind == "inference" else ""
        stamp = f"**{overview_time(min(row['start'] for row in refs))}** " if timeline else ""
        text = marker.sub("", claim["text"]).strip()
        if source_name:
            opening = "In " + source_name + ", "
            if text.casefold().startswith(opening.casefold()) and len(text) > len(opening):
                text = text[len(opening):]
                text = text[:1].upper() + text[1:]
        sections.setdefault(heading, []).append(stamp + prefix + text + " " + citations)

    if progression_sections and group_by_source:
        headings = tuple(Path(source["path"]).name for source in group_by_source.values()) + (
            "Progression between recordings",)
    elif group_by_source:
        headings = tuple(sections)
    elif story:
        headings = ("Beginning", "Middle", "Ending", "")
    elif objectives:
        headings = ("Goals and requirements", "Progress", "Outcomes and open questions", "")
    else:
        headings = tuple(sections)
    blocks = []
    for heading in headings:
        sentences = sections.get(heading, [])
        if not sentences:
            continue
        if heading:
            blocks.append("## " + heading)
        if timeline and claims[0]["type"] != "editorial":
            blocks.append("\n".join("- " + sentence for sentence in sentences))
        elif claims[0]["type"] == "editorial":
            blocks.extend(sentences)
        else:
            blocks.extend(" ".join(sentences[i:i+3]) for i in range(0, len(sentences), 3))
    return "\n\n".join(blocks)


def select_activity_claims(claims, aliases, count):
    """Reserve available early, middle and late coverage before filling the count."""
    unique, seen, by_phase = [], set(), {}
    for claim in claims:
        if claim["type"] != "fact":
            continue
        key_text = normalized_claim(claim["text"])
        if key_text in seen:
            continue
        seen.add(key_text)
        unique.append(claim)
        row = min((aliases[ref] for ref in claim["refs"]), key=lambda item: item["start"])
        by_phase.setdefault((row["video_id"], row.get("phase")), claim)
    preferred = list(by_phase.values())
    return (preferred + [claim for claim in unique if claim not in preferred])[:count]


def supports_recording_boundary(claim, aliases, sources):
    text = claim["text"]
    beginning = re.search(r"\b(?:recording|video|footage|session)\s+(?:starts|begins|opens)\b|"
                          r"\bat the (?:very )?(?:beginning|start) of the (?:recording|video|session)\b", text, re.I)
    ending = re.search(r"\b(?:recording|video|footage|session)\s+(?:ends|finishes|closes|concludes)\b|"
                       r"\bat the (?:very )?end of the (?:recording|video|session)\b", text, re.I)
    if not (beginning or ending):
        return True
    refs = [aliases[ref] for ref in claim["refs"]]

    def distance(row, at_end):
        duration = sources[row["video_id"]]["duration"]
        return (duration - row["end"] if at_end else row["start"]) <= min(15*US, max(US, duration//50))
    return ((not beginning or any(distance(row, False) for row in refs))
            and (not ending or any(distance(row, True) for row in refs)))


def missing_closing_evidence(rows, cited):
    """Keep the indexed ending visible when generated claims miss the last episode."""
    groups = {}
    for row in rows:
        if row["kind"] in {"episode_activity", "episode_events", "episode_outcomes", "ai_observation"}:
            groups.setdefault(row["video_id"], []).append(row)
    missing = []
    for sid, candidates in groups.items():
        terminal = next((row for row in candidates if row.get("terminal")), None)
        if terminal is not None:
            if not any(ref["video_id"] == sid and ref["id"] == terminal["id"] for ref in cited):
                missing.append(terminal)
            continue
        episodes = [row for row in candidates if "episode_start" in row]
        if episodes:
            final_starts = sorted({row["episode_start"] for row in episodes})[-2:]
            endings = [max((row for row in episodes if row["episode_start"] == start),
                           key=lambda row: (row["kind"] == "episode_activity", row["end"])) for start in final_starts]
        else:
            endings = [max(candidates, key=lambda row: row["end"])]
        for ending in endings:
            if not any(ref["video_id"] == sid and (
                row_identity(ref) == row_identity(ending)
                or (ref.get("episode_start") == ending.get("episode_start") and ref["end"] >= ending["end"]
                    and ref["kind"] in {"episode_activity", "episode_events", "episode_outcomes", "ai_observation"})
            ) for ref in cited):
                missing.append(ending)
    return missing


def terminal_records(store, sources, include_speech):
    from .grounded_evidence import observation_answer

    result=[]
    with store.connect() as db:
        for sid,source in sources.items():
            row=db.execute("""SELECT id,start,end,body FROM observation WHERE source=? AND context_key=?
                AND end=? ORDER BY start DESC LIMIT 1""",
                (sid,source["context_version"] or "",source["duration"])).fetchone()
            if row is None:
                continue
            body=json.loads(row["body"])
            if not include_speech and body.get("used_transcript"):
                continue
            result.append(dict(id=row["id"], video_id=sid,start=row["start"],end=row["end"],
                kind="ai_observation",answer=observation_answer(body),terminal=True,phase="Ending",
                evidence=body.get("evidence",[])))
    return result


def broad_objective_reply(rows, sources):
    ordered = [row for row in rows if row["kind"] in {"objective", "requirement", "outcome",
               "episode_objectives", "episode_outcomes"} or row.get("status") == "spoken_plan"]
    groups = {}
    for row in ordered:
        phase = with_phase(row, sources[row["video_id"]])["phase"]
        group = groups.setdefault((row["video_id"], phase), {})
        group.setdefault("outcome" if row["kind"] in {"outcome", "episode_outcomes"} else "goal", row)
    lines, selected = [], []
    for (sid, phase), group in groups.items():
        label = f"{Path(sources[sid]['path']).name} · {phase}" if len(sources) > 1 else phase
        facts = []
        for kind, row in group.items():
            prefix = ("Spoken intention" if row.get("status") == "spoken_plan" else "Stated goal") if kind == "goal" \
                else "Recorded outcome"
            facts.append(f"{prefix} — {row['answer'].rstrip('.')}.")
            selected.append(row)
        lines.append(label + " · " + " ".join(facts))
    if not selected:
        return local_reply(rows, [], sources)
    return "\n".join(lines), selected


def relation_local_reply(rows, diagnostics, sources):
    ordered = sorted(rows, key=lambda row: (
        list(sources).index(row["video_id"]), row["start"], row["end"], row["kind"]))[:4]
    parts = []
    for row in ordered:
        value = row["answer"].strip().rstrip(".")
        if row["kind"] in {"transcript", "episode_discussion", "episode_objectives"}:
            value = f'The speech record says "{value}"'
        elif row.get("lexical_candidate"):
            value = "Related indexed observation - " + value
        if len(sources) > 1:
            value = Path(sources[row["video_id"]]["path"]).name + " records " + value
        parts.append(value + ".")
    prefix = {"before": "Before the anchor interval:",
              "after": "After the anchor interval:",
              "between": "Between the anchor intervals:"}.get(diagnostics.get("kind"),
                                                               "Near the anchor interval:")
    return prefix + " " + " ".join(parts), ordered


def local_reply(records, ranges, sources):
    if not records:
        return ("The selected interval has no playable indexed evidence." if ranges else
                "The available index does not establish an answer to this question."), []
    if records[0].get("editorial"):
        return "Short-form ideas drawn from the cited footage.", records
    selected = records[:4]
    if not ranges and any(item.get("mixed_role") or item.get("co_timed") for item in records):
        speech_rows = [item for item in records if any(ref.get("kind") == "transcript"
                                                       for ref in item.get("evidence", []))]
        visual_rows = [item for item in records if any(ref.get("kind") == "frame"
                                                       for ref in item.get("evidence", []))
                       and item not in speech_rows]
        if speech_rows or visual_rows:
            selected = speech_rows[:3] + visual_rows[:2]
    if ranges:
        groups = {}
        for row in records:
            if row.get("episode"):
                group = groups.setdefault((row["video_id"], row["episode_start"]), {})
                group.setdefault(row["kind"], row)
        if groups:
            paragraphs, selected = [], []
            for group in even(list(groups.values()), 4):
                activity = group.get("episode_activity") or group.get("episode_events") or group.get("episode_outcomes")
                speech = group.get("episode_discussion") or group.get("episode_objectives")
                pieces = []
                if activity:
                    pieces.append(activity["answer"].strip().rstrip(".") + ".")
                    selected.append(activity)
                if speech:
                    label = "Discussed plan" if speech["kind"] == "episode_objectives" else "Discussion"
                    pieces.append(label + " — " + speech["answer"].strip().rstrip(".") + ".")
                    selected.append(speech)
                if pieces:
                    title = next(iter(group.values()))["episode"].strip().rstrip(".")
                    paragraphs.append((title + ". " if title else "") + " ".join(pieces))
            if paragraphs:
                return chr(10).join(paragraphs), selected
        visual = [item for item in records if item["kind"] in {
            "episode_activity", "episode_events", "episode_outcomes", "ai_observation"}]
        talk = [item for item in records if item["kind"] in {"episode_discussion", "transcript"}]
        selected = even(visual, 4) + talk[:1] if len(visual) > 1 else (visual + talk)[:5] or selected
        selected.sort(key=lambda item: (list(sources).index(item["video_id"]), item["start"]))
    text = []
    multiple = len({item["video_id"] for item in selected}) > 1
    if any(item.get("status") == "supported" for item in records):
        text.append("The index links a stated plan to a later observed outcome.")
    if any(item.get("status") in {"candidate", "unresolved", "unconfirmed", "in_progress"} for item in records):
        text.append("Other stated goals have no confirmed outcome in the cited record."
                    if any(item.get("status") == "supported" for item in records)
                    else "The indexed evidence leaves completion unresolved.")
        if not ranges:
            confirmed = [item for item in records if item.get("status") == "supported"][:3]
            remaining = [item for item in records if item.get("status") in {"unconfirmed", "related_evidence",
                                                                           "candidate", "unresolved", "in_progress"}][:4]
            selected = confirmed + remaining
    for item in selected:
        value = item["answer"].strip().rstrip(".")[:600]
        if item.get("status") == "in_progress":
            value = "Work in progress — " + value
        elif item["kind"] in {"episode_discussion", "transcript"}:
            value = f"The speech record says “{value}”"
        elif item.get("co_timed"):
            value = f"Indexed visual observation near that speech — {value}"
        elif item.get("lexical_candidate"):
            value = f"Related indexed observation — {value}"
        if multiple:
            value = Path(sources[item["video_id"]]["path"]).name + " records " + value
        if value and value + "." not in text:
            text.append(value + ".")
    return " ".join(text), selected


def provider_failure(error, cancelled, phase):
    detail = str(error)
    if isinstance(error, ProviderAccountUnavailable):
        return dict(phase=phase, reason="http_402", status=402, detail=detail)
    if isinstance(error, ConfigurationError):
        code = "authorization"
    elif isinstance(error, RateLimited):
        code = "rate_limit"
    elif isinstance(error, BudgetExhausted):
        code = "budget_exhausted"
    elif isinstance(error, QueryStopped):
        code = "cancelled" if cancelled.is_set() else "deadline"
    elif "timed out" in detail:
        code = "provider_timeout"
    elif isinstance(error, InvalidModelOutput):
        if "token limit" in detail:
            code = "output_limit"
        elif ".refs" in detail or "every claim" in detail or "citation" in detail:
            code = "citation_validation"
        else:
            code = "malformed_output"
    elif match := re.search(r"\bHTTP (\d{3})\b", detail):
        code = "http_" + match[1]
    else:
        code = "provider_transport"
    failure = dict(phase=phase, reason=code, detail=detail)
    if isinstance(error, InvalidModelOutput):
        if detail.startswith("Model output failed the structured evidence contract"):
            failure["validation"] = "schema"
        elif detail == "Model returned an unreadable structured result.":
            failure["validation"] = "unreadable_result"
        elif detail == "DeepSeek returned an empty JSON response.":
            failure["validation"] = "empty_result"
    return failure


def navigation_context(store, sources, speech):
    navigation = []
    excerpt_length = min(3500, 6500 // max(1, len(sources)))
    for index, (sid, source) in enumerate(sources.items(), 1):
        summary = store.overview(sid, source["context_version"]) or {}
        if speech:
            bundle = store.multimodal(sid, source["context_version"]) or {}
            if bundle.get("overview"):
                summary = dict(overview=bundle["overview"])
        if text := summary.get("overview"):
            navigation.append(dict(video=index, summary=text[:excerpt_length]))
    return navigation


def answer_prompt(query, packet, navigation, ranking, correction="", *, broad=False):
    return (
        "Answer the user's actual question directly. Explain relationships supported by the evidence. "
        "Return JSON {\"claims\":[{\"type\":\"fact\",\"text\":\"...\",\"refs\":[\"E1\"]}],"
        "\"uncertainty\":\"\",\"more\":[]}. For reasonable inferences use type inference, qualified "
        "wording and at least two independent references. Keep uncertain motives separate from spoken aims. "
        "Link each paraphrase to supporting evidence, include each source and phase for whole-scope questions, "
        "and treat navigation summaries as uncitable context. Use transcript references for what was said. "
        "Use concrete visible details from both text and source_context (framing, setting, signs or labels, "
        "time of day, and objects) when relevant. Answer every part of a multi-part question, including both "
        "spoken and visible evidence when both are requested. When the question asks which recording, in either "
        "recording, or where in the series, name the recording using its supplied filename. For why questions "
        "give the explicit stated reason; for how questions give the complete requested method and object; for a "
        "joke or exchange give what the first speaker said, followed by the response; when asked what something helps with or why it matters, include the explicit "
        "outcome or benefit stated in the evidence rather than a different described function or process. "
        "For list questions include every listed item or requirement, using the standard intended name for any "
        "phonetically misheard item instead of omitting it. If the evidence does not mention or establish the "
        "requested subject or event, return no claims rather than substituting a loosely related match. "
        "Evidence rows may be fragments "
        "of an exchange or contain phonetic ASR/spelling errors; combine directly relevant adjacent rows and use "
        "the standard intended item, name or outcome when context makes it clear. For temporal relation questions "
        "synthesize all directly relevant surrounding details rather than only the nearest passage, and omit "
        "unrelated later remarks. For a focused question omit facts that do not answer it, even when those facts "
        "are true. "
        "Use more only if the packet cannot answer the question. Do not print timestamps in claim text. "
        "When source identity matters, use its supplied filename once or when switching recordings. "
        "For a single recording start with the substantive point. Avoid repeated filename introductions "
        "and repeated generic speaker openings. Refer to actual topics, visible details or supported actions. "
        "Times in the packet are seconds; never print microsecond integers. "
        + ("Explain meaningful narrative phases and relationships. For objectives distinguish spoken plans, "
           "requirements, observed progress, supported outcomes and unresolved goals. "
           "The support excerpts use S identifiers for context. Cite only E identifiers. " if broad else "")
        + (f"For up to {ranking['requested']} distinct shorts use type editorial with all necessary supporting references. "
           "Use separate title, factual text, hook, why, and angle fields. A hook may ask a question or "
           "quote speech. Every factual assertion in the hook requires evidence. Avoid unsupported superlatives. "
            "Prefer an idea that works as a single continuous cut. Additional citations can support the idea. "
           if ranking else "")
        + ("If you use quotation marks, reproduce contiguous wording from one cited record exactly; otherwise "
           "paraphrase without quotation marks. Correction: " + correction
           if correction else "")
        + " Question: " + encode(query)
        + " Navigation: " + encode(navigation)
        + " Evidence: " + encode(packet))


def normalize_draft(value):
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list):
        return value
    more = value.get("more")
    return dict(claims=value["claims"], uncertainty="",
                more=more if conforms(more, DRAFT["properties"]["more"]) else [])


def claim_groups(claim, aliases):
    mixed = any(row.get("mixed_role") for row in aliases.values())
    groups = set()
    for ref in claim["refs"]:
        row = aliases[ref]
        if not mixed:
            groups.add((row["video_id"], row.get("phase"), row.get("episode_start")))
            continue
        evidence = row.get("evidence", [])
        has_speech = any(item.get("kind") == "transcript" for item in evidence)
        has_visual = any(item.get("kind") == "frame" for item in evidence)
        role = ("both" if has_speech and has_visual else "speech" if has_speech
                else "visual" if has_visual else row.get("mixed_role"))
        groups.add((row["video_id"], row.get("phase"), row.get("episode_start"), role))
    return groups


def prioritize_claims(claims, aliases, limit, query):
    if len(claims) <= limit:
        return set(claims)
    remaining = dict(claims)
    covered, selected = set(), set()
    terms = salient_words(query)
    while remaining and len(selected) < limit:
        def score(index):
            claim = remaining[index]
            diversity = len(claim_groups(claim, aliases) - covered)
            relevance = len(terms & salient_words(claim["text"]))
            return diversity, relevance, -index
        index = max(remaining, key=score)
        covered.update(claim_groups(remaining.pop(index), aliases))
        selected.add(index)
    return selected


def editorial_support(claim, aliases):
    """Offer nearby evidence to the reviewer, which must justify a corrected reference set."""
    if claim["type"] != "editorial" or len(claim["refs"]) != 1:
        return []
    anchor = aliases[claim["refs"][0]]
    if "episode_start" not in anchor:
        return []
    needed = salient_words(claim["text"]) - salient_words(anchor["answer"])
    choices = []
    for alias, row in aliases.items():
        if alias in claim["refs"] or not row.get("editorial") or row["video_id"] != anchor["video_id"]:
            continue
        shared = needed & salient_words(row["answer"])
        if row.get("episode_start") == anchor["episode_start"] and shared:
            choices.append((alias, len(shared), row["start"]))
    return [ref for ref, _, _ in sorted(choices, key=lambda item: (-item[1], item[2], item[0]))[:3]]


def review_claims(draft, aliases, packet, invoke, step, ranking, *, claim_budget=24, query="",
                  max_review_bytes=135_000, allow_review=None, targeted_speech=False):
    allow_review = step == 0 if allow_review is None else allow_review
    accepted, pending, diagnostics = {}, {}, []
    for index, item in enumerate(draft["claims"], 1):
        claim, reason = inspect_claim(item, aliases, editorial=bool(ranking))
        if (targeted_speech and claim and reason != "supported_extract"
                and SPEECH_PACKET_GAP.search(claim["text"])):
            diagnostics.append(dict(claim=index, reason="non_answer"))
        elif reason == "supported_extract" and not (targeted_speech and any(
                aliases[ref].get("semantic_speech_candidate") for ref in claim["refs"])):
            accepted[index] = claim
        elif claim:
            pending[index] = claim
        else:
            diagnostics.append(dict(claim=index, reason=reason))
    presentable = prioritize_claims(accepted | pending, aliases, claim_budget, query)
    for index in (accepted.keys() | pending.keys()) - presentable:
        accepted.pop(index, None)
        pending.pop(index, None)
        diagnostics.append(dict(claim=index, reason="answer_budget_excluded"))
    failure = None
    if pending and allow_review:
        alternatives = {index: editorial_support(claim, aliases) for index, claim in pending.items()}
        ref_ids = {ref for index, claim in pending.items() for ref in claim["refs"] + alternatives[index]}
        evidence = {}
        numbers = {sid: index for index, sid in enumerate(dict.fromkeys(
            row["video_id"] for row in aliases.values()), 1)}
        for ref in sorted(ref_ids):
            row = aliases[ref]
            evidence[ref] = dict(text=row["answer"], source_context=packet_context(row), kind=row["kind"],
                                 video=packet.get(ref, {}).get("video", numbers[row["video_id"]]),
                                 start_us=row["start"], end_us=row["end"])
            if row.get("support_units"):
                evidence[ref].pop("source_context")
                evidence[ref]["support"] = [[part["kind"], part["start"], part["end"], part["text"]]
                                            for part in row["support_units"]]
        def review_data(indices):
            subset = {index: pending[index] | {"optional_refs": alternatives[index]} for index in sorted(indices)}
            cited = {ref for claim in subset.values() for ref in claim["refs"] + claim["optional_refs"]}
            return encode(subset), encode({ref: evidence[ref] for ref in sorted(cited)})
        reviewable = set(pending)
        draft_text, evidence_text = review_data(reviewable)
        while reviewable and len((draft_text + evidence_text).encode("utf-8")) > max_review_bytes - 2048:
            reviewable = prioritize_claims(pending, aliases, len(reviewable) - 1, query)
            draft_text, evidence_text = review_data(reviewable)
        for index in pending.keys() - reviewable:
            diagnostics.append(dict(claim=index, reason="review_budget_unreviewed"))
        pending = {index: claim for index, claim in pending.items() if index in reviewable}
    if pending and allow_review:
        try:
            review = invoke(
                "Independently check draft claims against their listed evidence. Return JSON "
                '{"verdicts":[{"claim":1,"status":"supported"}]}. Use each draft number exactly once. '
                "Accept faithful paraphrases and multi-record synthesis. Check the named people, speaker attribution, "
                "temporal order, modality, negation and whether outcomes follow. Visual descriptions are observations "
                "and transcripts are statements. Do not turn a criticism, reported habit, hypothetical, "
                "or negated suggestion into an instruction or agreed plan. "
                "An inference must be tentative and supported by several records. "
                "For editorial ideas check all factual statements, including factual assertions in title or reason. "
                "Every factual assertion in a hook requires evidence. If the hook alone is unsupported but the "
                "idea and its other fields are supported, return supported with omit_hook:true. "
                "Pure questions and editing directions are editorial. "
                "Reject claims unrelated to the user's question even if true. Use off_topic for that case. "
                "Use non_answer for a statement that the supplied excerpts do not answer the question, "
                "including when that statement adds a tangential fact. A cited speaker's own denial can answer a question. "
                "A claim that merely reports a nearby or later utterance without answering the relation question "
                "is off_topic. Faithful paraphrases that combine details from multiple cited records are supported. "
                "Question: " + encode(query) + ". "
                "If a claim is supported only with the listed optional alternatives, return supported with refs "
                "containing all original citations and only the necessary alternatives. Otherwise omit refs. "
                "Do not approve a shared topic without evidence of the facts. Allowed statuses: supported, "
                "unsupported, incorrect_attribution, incorrect_time, unqualified_inference, unsupported_editorial, off_topic, non_answer. "
                "Draft: " + draft_text + " Evidence: " + evidence_text,
                REVIEW, max(550, 36*len(pending) + 180), "conversation_claim_review")
            decisions = {}
            for entry in review["verdicts"]:
                if not isinstance(entry, dict) or type(entry.get("claim")) is not int:
                    continue
                index = entry["claim"]
                status = entry.get("status")
                if index in pending and isinstance(status, str) and status in VERDICTS:
                    decisions[index] = entry if index not in decisions else {"status": "duplicate_review"}
            for index, claim in pending.items():
                decision = decisions.get(index, {})
                reason = decision.get("status", "review_missing")
                if reason == "supported":
                    refs = decision.get("refs", claim["refs"])
                    if (not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs)
                            or not set(claim["refs"]) <= set(refs) <= set(claim["refs"] + alternatives[index])):
                        diagnostics.append(dict(claim=index, reason="invalid_repaired_refs"))
                        continue
                    edited = claim | {"refs": refs}
                    if ranking and decision.get("omit_hook") is True:
                        edited["hook"] = ""
                        diagnostics.append(dict(claim=index, reason="unsupported_hook_omitted", state="retained"))
                    updated, invalid = inspect_claim(edited, aliases, editorial=bool(ranking))
                    if not updated:
                        diagnostics.append(dict(claim=index, reason=invalid))
                        continue
                    accepted[index] = updated
                    if set(updated["refs"]) != set(claim["refs"]):
                        diagnostics.append(dict(claim=index, reason="reference_repaired", state="retained"))
                else:
                    diagnostics.append(dict(claim=index, reason=reason))
        except (ModelError, ConfigurationError, QueryStopped) as error:
            failure = error
    if pending and (not allow_review or failure):
        diagnostics.extend(dict(claim=index, reason="review_unavailable" if failure else "review_pass_used")
                           for index in pending)
    selected, seen = {}, set()
    for index, claim in sorted(accepted.items()):
        identity = (claim["type"], normalized_claim(claim["text"]), frozenset(claim["refs"]))
        if identity in seen:
            diagnostics.append(dict(claim=index, reason="duplicate_claim"))
            continue
        seen.add(identity)
        selected[index] = claim
    if ranking:
        kept = prioritize_claims(selected, aliases, ranking["requested"], query)
        for index in selected.keys() - kept:
            diagnostics.append(dict(claim=index, reason="editorial_selection_budget"))
        selected = {index: claim for index, claim in selected.items() if index in kept}
    return list(selected.values()), sorted(diagnostics, key=lambda item: item["claim"]), failure


def cloud_blocker(engine, sources, speech):
    if not engine.settings.cloud or not engine.settings.api_key:
        return "provider_configuration"
    if not engine.settings.cloud_enabled:
        return "local_mode"
    if not sources:
        return "scope_limit"
    try:
        for source in sources.values():
            engine.reasoner.authorize(source, {"context", "transcripts"} if speech else {"context"})
    except ConfigurationError:
        return "authorization"
    return None


def revisions(engine, project, ids):
    return [(row["source"], row["position"], row["recorded_on"], row["explicitly_ordered"],
             engine.store.source(row["source"])["revision"]) for row in engine.projects.members(project, ids)]


def initial_planning(query, focus, speech):
    plan = local_plan(query, focus)
    tool = plan[0]["tool"]
    visual_location = tool == "search" and bool(re.match(r"\s*(?:where|when|find|locate|show me)\b", query, re.I))
    if tool == "discovery" and re.search(r"\b(?:visually|visual clip)\b", query, re.I):
        speech = False
    return plan, tool, len(plan) == 2 and tool == "temporal", visual_location, speech


def needs_comparison_sources(query, tool, source_count):
    return source_count < 2 and (tool in {"cross_comparison", "visual_comparison"} or bool(
        re.search(r"\b(?:both|across two)\s+(?:of the\s+)?(?:recordings|videos|sessions|clips)\b", query, re.I)))


def apply_visual_only(query, speech):
    return speech and not (visual_only(query) or visual_clock_request(query) or visual_sighting_request(query))


def provider_plan(offline_plan, tool, visual_location, compare_regions, sources, make_plan,
                  query, focus, speech, use_cloud_speech, invoke):
    """Historical Phase 1 comparison arm. Production uses request_plan."""
    if (tool not in {"search", "temporal", "speech"} or visual_location or compare_regions
            or offline_plan[0]["part"] == "clock"):
        return offline_plan
    intent = invoke("Plan up to two local retrieval requests. Tools: temporal (part and source seconds), "
        "search (keywords), speech (transcript terms), overview (whole recording), relationships "
        "(plans and outcomes), discovery (editorial candidates). Video 0 means all, otherwise use "
        "1-based displayed recording order. Part none and zero numbers for unused fields. Question: "
        + encode(query) + " Recording durations in seconds: "
        + encode([s["duration"]//US for s in sources.values()])
        + " Prior cited interval and brief evidence, if relevant: "
        + encode(dict(start_us=focus["start"], end_us=focus["end"],
                      video=list(sources).index(focus["video_id"])+1,
                      evidence=focus.get("text", "")[:280])
                 if focus and focus["video_id"] in sources and
                 (use_cloud_speech or all(ref.get("kind") != "transcript" for ref in focus.get("evidence", [])))
                 else None),
        PLAN, 360, "conversation_plan")
    requests = [op.command() for op in make_plan(intent["requests"]).operations
                if op.tool in TOOLS and (speech or op.tool != "speech")
                and (not offline_plan[0]["video"] or op.video == offline_plan[0]["video"])]
    return requests if requests and tool == "search" else offline_plan


def converse(engine, project, ids, query, speech, cloud, cancelled, *, focus=None, persist=True, observe_packet=None,
             observe_validation=None, require_ready=False, observe_retrieval=None, longer_budget=False):
    cloud_requested = cloud
    evaluation_trace = None
    if os.getenv("VIDEO_ACCEPTANCE_TRACE") == "1":
        evaluation_trace = {"retrieval": [], "provider_prompts": []}
        previous_observer = observe_retrieval

        def observe_retrieval(stage, rows):
            evaluation_trace["retrieval"].append({"stage": stage, "rows": list(rows)})
            if previous_observer is not None:
                previous_observer(stage, rows)

    started = perf_counter()
    budget_seconds = min(int(HARD_CAP_SECONDS), max(3, int(engine.settings.query_seconds)))
    if longer_budget:
        budget_seconds = max(budget_seconds, LONGER_BUDGET_SECONDS)
    budget = Budget(started + budget_seconds, cancelled)
    context_budget_meta = context_budget(engine.store, engine.settings)
    effective_context_bytes = context_budget_meta["effective_bytes"]
    # Parse an explicit cut length, but do not let it choose the retrieval operation
    # before temporal, comparison and sequence intent has been resolved.
    parsed_clip = parse_clip_duration(query)
    clip_spec = None
    whole_requested = whole_recording_request(query)
    if (whole_requested or requested_clock(query) is not None or requested_interval(query)
            or visual_only(query) or standalone_visual_sighting(query)):
        focus = None
    speech_requested = apply_visual_only(query, speech)
    progress("planning")
    plan, tool, compare_regions, visual_location, speech = initial_planning(query, focus, speech_requested)
    names = []

    def named_support(rows):
        context = " ".join(normalized_claim(row["answer"] + " " + row.get("support_text", "")) for row in rows)
        return all(f" {name} " in f" {context} " for name in names)
    profile = Profile()
    ranges, attempts, failures = [], 0, []
    mode, notice = "local", ""
    provider_mode = engine.settings.provider
    provider_name = "DeepSeek" if provider_mode == "deepseek" else "Configured provider"
    reaction_trace = None
    editorial_review = None
    editorial_complete = False
    events_found = 0
    event_candidate_batches = []
    from .answer_snapshot import original_stats, scope_snapshot, validator

    with ExitStack() as stack, profile.use():
        snapshot = stack.enter_context(engine.store.connect())
        snapshot.execute("BEGIN")
        starting_scope = scope_snapshot(snapshot, project, ids)  # Pin the database read view.
        sources = {}
        for member in engine.projects.members(project, ids):
            sid = member["source"]
            stack.enter_context(engine.reading(sid))
            sources[sid] = engine.store.source(sid)
        if require_ready:
            from .conversations import TurnChanged
            from .readiness import require_conversation

            require_conversation(engine, sources)
            with engine.store.connect() as db:
                if scope_snapshot(db, project, ids) != starting_scope:
                    raise TurnChanged("The selected recording scope changed before answering.")
        members = [engine.store.source(member["source"]) for member in engine.projects.members(project)]
        references = resolve_source_references(query, sources, members)
        scope_clarification = references.clarification
        if scope_clarification:
            plan = [dict(tool="clarify", query=query, part="none", seconds=0, span_seconds=0, video=0)]
            tool = "clarify"
        elif references.explicit:
            sources = {sid: sources[sid] for sid in references.named}
            plan, tool, compare_regions, visual_location, speech = initial_planning(
                references.query, focus, speech_requested)
            for command in plan:
                command["video"] = 0
                command["recording_reference"] = list(references.named)
        selected_scope_count = len(sources)
        planning_query = references.query if references.explicit and references.query else query
        make_plan = lambda requests: QueryPlan.build(requests, sources, planning_query, names, focus, speech,
                                                       requested_count(query))
        version = revisions(engine, project, ids)
        assets = original_stats(snapshot, sources)

        def check_result(rows, whole_ids, used_cloud, focus_record=None):
            checked = list(rows) + [cite for row in rows for cite in row.get("citations", [])]
            if focus_record and focus_record.get("evidence"):
                checked.append(focus_record)
            sampled = [row for row in checked if row["kind"] in {"sampled_frame_observation", "reaction_candidate"}
                       or row.get("reaction_grounding")]

            def still_authorized():
                if cloud_blocker(engine, sources, use_cloud_speech) is not None:
                    return False
                if sampled:
                    try:
                        for sid in {row["video_id"] for row in sampled}:
                            types = {"context", "frames"}
                            if any(ref["kind"] == "transcript" for row in sampled if row["video_id"] == sid
                                   for ref in row["evidence"]):
                                types.add("transcripts")
                            engine.reasoner.authorize(sources[sid], types)
                    except ConfigurationError:
                        return False
                    return True
                return True

            auth = still_authorized if used_cloud else None
            validate = validator(snapshot, project, ids, checked, whole_ids, speech, auth, assets)
            with engine.store.connect() as db:
                db.execute("BEGIN")
                validate(db)
            if observe_validation is not None:
                observe_validation(validate)
            return validate
        with engine.store.connect() as db:
            has_speech_context = speech_requested and any(db.execute("""SELECT
                EXISTS(SELECT 1 FROM transcript WHERE source=?) OR
                EXISTS(SELECT 1 FROM multimodal WHERE source=? AND context_key=?) OR
                EXISTS(SELECT 1 FROM observation WHERE source=? AND context_key=?
                       AND json_extract(body,'$.used_transcript')=1)""",
                (sid, sid, source["context_version"], sid, source["context_version"] or "")).fetchone()[0]
                for sid, source in sources.items())
        speech = apply_visual_only(query, speech)
        use_cloud_speech = has_speech_context and speech
        blocker = cloud_blocker(engine, sources, use_cloud_speech) if cloud else None
        if cloud and blocker is None and engine.reasoner.account_blocked():
            blocker = "http_402"
            cloud = False
        available = cloud and blocker is None
        if blocker:
            notice = "Cloud reasoning is unavailable for this scope. The answer uses the local index."
            failures.append(dict(phase="preflight", reason=blocker, detail="Provider request was skipped before transmission."))
        analysis = (not focus and tool in {"overview", "progression"} and not SPEECH_ONLY_ANALYSIS.search(query)
                    and (recording_analysis(query) or whole_requested))
        activities = ACTIVITY_COUNT.search(query) if analysis else None
        activity_count = requested_count(activities[0]) if activities else None
        frame_sources = []
        if analysis and available:
            from .setup_profile import read, verified

            if verified(read(engine.store), engine.settings):
                for sid, source in sources.items():
                    try:
                        engine.reasoner.authorize(source, {"context", "frames"})
                    except ConfigurationError:
                        continue
                    frame_sources.append(sid)
        cache_key = key(KNOWLEDGE_VERSION, "workspace-answers-structured-retrieval-v9", query, focus, speech_requested, speech, ids, version,
                        effective_context_bytes,
                        [(sid, s["fingerprint"], s["context_version"]) for sid, s in sources.items()],
                        engine.settings.model_scope if available else "local", engine.settings.query_thinking,
                        *(("recording-analysis-v2", frame_sources) if analysis or whole_requested else ()),
                        *(("precise-visual-v2",) if visual_clock_request(query) or visual_sighting_request(query) else ()))
        if persist:
            with engine.store.connect() as db:
                cached = db.execute("SELECT body FROM conversational_cache WHERE project=? AND key=?",
                                    (project, cache_key)).fetchone()
            if cached and revisions(engine, project, ids) == version and not cancelled.is_set():
                value = json.loads(cached[0])
                current = playable_rows(engine.store, value["findings"], sources, speech)
                nested = [citation for row in current for citation in row.get("citations", [])]
                if (len(current) == len(value["findings"])
                        and len(playable_rows(engine.store, nested, sources, speech)) == len(nested)):
                    check_result(current, list(sources) if "overview" in value.get("tools", []) else [],
                                 value.get("mode") == provider_mode, focus)
                    return value | dict(findings=current, cached=True,
                                        notice=" ".join(dict.fromkeys(filter(None, (value.get("notice"), notice)))),
                                        attempts=0, failures=failures,
                                        execution=answer_execution(engine.settings, cloud_requested,
                                                                   value.get("mode"), [], failures,
                                                                   store=engine.store) | {"reused": True},
                                        elapsed_seconds=round(perf_counter()-started, 3), provider_usage=Profile().metrics())

        review_started = False
        review_state = {"attempted": False, "outcome": "not_needed", "skipped": None}
        answer_reserve_seconds = 0.0
        answer_remaining_seconds = None
        stage_state = {"budgets": None, "planning_deadline": None, "synthesis_deadline": None,
                       "review_deadline": None, "heavy": False, "planning_called": False,
                       "planning_used_seconds": 0.0}
        editorial_repair_started = False
        synthesis_packets = []

        def synthesis_budget_limit():
            budgets = stage_state.get("budgets") or {}
            limit = budgets.get("synthesis_seconds")
            if not limit:
                return None
            allocated = budgets.get("planning_seconds", 0.0) or 0.0
            used = stage_state.get("planning_used_seconds", 0.0) or 0.0
            return limit + max(0.0, allocated - used)

        def invoke(prompt, schema, tokens, kind):
            nonlocal attempts, review_started, answer_reserve_seconds, answer_remaining_seconds
            review_kind = (kind in {"conversation_claim_review", "event_context_review",
                                    "editorial_containment_review", "editorial_containment_repair"}
                           or any(part in kind for part in ("review", "verification")))
            plan_only = kind in {"conversation_plan", "predicate_requirements"}
            if review_kind:
                progress("review")
            elif kind == "conversation_answer":
                progress("heavy_synthesis" if stage_state.get("heavy") else "answer")
            elif kind in {"heavy_recording_summary", "heavy_merge"}:
                progress("heavy_synthesis")
            if evaluation_trace is not None:
                evaluation_trace["provider_prompts"].append({"kind": kind, "text": prompt})
            budgets = stage_state.get("budgets") or {}
            call_budget = budget
            if plan_only:
                stage_state["planning_called"] = True
                until = perf_counter() + min(5, budget.remaining()/2)
                planning_limit = budgets.get("planning_seconds")
                if planning_limit:
                    planning_until = stage_state.get("planning_deadline")
                    if planning_until is None:
                        planning_until = min(budget.until, perf_counter() + planning_limit)
                        stage_state["planning_deadline"] = planning_until
                    until = min(until, planning_until)
                call_budget = Budget(min(budget.until, until), cancelled)
            if kind == "conversation_claim_review" and not review_started:
                if answer_reserve_seconds and budget.remaining() < answer_reserve_seconds:
                    review_state["skipped"] = "answer_left_less_than_reserve"
                    review_state["outcome"] = "skipped_deadline"
                    raise QueryStopped(
                        f"Answer synthesis left {budget.remaining():.3f}s, below the reserved "
                        f"{answer_reserve_seconds:.3f}s needed for claim review.")
            if review_kind and not plan_only:
                review_limit = budgets.get("review_seconds")
                if review_limit:
                    review_until = stage_state.get("review_deadline")
                    if review_until is None:
                        review_until = min(budget.until, perf_counter() + review_limit)
                        stage_state["review_deadline"] = review_until
                    call_budget = Budget(min(call_budget.until, review_until), cancelled)
            if kind == "conversation_answer" and not review_started:
                reserve = min(budgets.get("review_seconds", 4.0), budget.remaining()/3)
                answer_reserve_seconds = reserve
                until = budget.until - reserve
                synthesis_limit = synthesis_budget_limit()
                if synthesis_limit:
                    synthesis_until = stage_state.get("synthesis_deadline")
                    if synthesis_until is None:
                        synthesis_until = min(budget.until, perf_counter() + synthesis_limit)
                        stage_state["synthesis_deadline"] = synthesis_until
                    until = min(until, synthesis_until)
                call_budget = Budget(until, cancelled)
            elif kind in {"heavy_recording_summary", "heavy_merge"}:
                synthesis_limit = synthesis_budget_limit()
                if synthesis_limit:
                    synthesis_until = stage_state.get("synthesis_deadline")
                    if synthesis_until is None:
                        synthesis_until = min(budget.until, perf_counter() + synthesis_limit)
                        stage_state["synthesis_deadline"] = synthesis_until
                    call_budget = Budget(min(budget.until, synthesis_until), cancelled)
            normalize = {"conversation_answer": normalize_draft, "conversation_plan": normalize_plan_scope}.get(kind)
            with call_budget.use():
                if kind == "conversation_claim_review":
                    review_started = True
                    review_state["attempted"] = True
                    review_state["outcome"] = "running"
                attempts += 1
                source, *rest = sources.values()
                call_started = perf_counter() if plan_only else None
                try:
                    value = engine.reasoner.infer(source, prompt, schema,
                                                  transcript=use_cloud_speech and not plan_only, limit=tokens,
                                                  kind=kind, additional_sources=rest,
                                                  normalize=normalize)
                finally:
                    if call_started is not None:
                        stage_state["planning_used_seconds"] = (
                            stage_state.get("planning_used_seconds", 0.0) + (perf_counter() - call_started))
                if kind == "conversation_answer" and not review_started:
                    answer_remaining_seconds = budget.remaining()
                if evaluation_trace is not None:
                    evaluation_trace["provider_prompts"][-1]["structured_output"] = value
                budget.check()
                if normalize is not None and not conforms(value, schema):
                    value = normalize(value)
                if not conforms(value, schema):
                    raise InvalidModelOutput(
                        "Model output failed the structured evidence contract at response.")
                return value

        def repair_editorial_review(prompt, schema, tokens):
            nonlocal editorial_repair_started
            if editorial_repair_started or cancelled.is_set() or budget.remaining() < 4:
                return None
            editorial_repair_started = True
            try:
                return invoke(prompt, schema, tokens, "editorial_containment_repair")
            except (ModelError, ConfigurationError, QueryStopped) as error:
                failures.append(provider_failure(error, cancelled, "editorial_containment_repair"))
                return None

        preliminary_route = ("heavy_synthesis" if tool in {"overview", "progression"} and len(sources) > 1
                             else tool)
        stage_state["budgets"] = stage_budgets(engine.store, engine.settings, preliminary_route, budget_seconds)
        clock_request = visual_clock_request(query)
        execution = None if clock_request else local_execution(planning_query, tool, sources, focus)
        if execution is None and tool == "episode_plan":
            execution = Execution("episode_plan", "episode_plan", tuple(sources), verification="episode")
        # Keep exact clock and paired-region routes. Structured planning can also improve
        # a visual lookup; it must not replace an explicit local source window.
        structured_candidate = (not whole_requested and not compare_regions and plan[0]["part"] not in {"clock", "range"}
                                and not (execution and execution.distinct and execution.tool == "occurrences")
                                and tool not in {"stories", "reactions", "acoustic_event"}
                                and (execution is not None or tool in {"cross_comparison",
                                    "visual_comparison", "progression", "search"}))
        if available and structured_candidate and sources and not cancelled.is_set() and budget.remaining():
            try:
                proposal = request_plan(planning_query, sources, focus, invoke)
                # A source reference already resolved against the real project scope
                # must not be reinterpreted as an out-of-scope provider ordinal.
                if references.explicit and (proposal.get("blocked_sources")
                                             or proposal.get("effective_disposition") == "scope_conflict"):
                    proposal = None
                projected = (project_execution(proposal, execution, sources, focus, plan[0]["video"],
                                               query=planning_query, speech_allowed=speech_requested)
                             if proposal else None)
                if projected:
                    execution = projected
            except (ModelError, ConfigurationError, QueryStopped, ValueError) as error:
                failures.append(provider_failure(error, cancelled, "planning"))
                notice = "Structured planning was unavailable. Using the local plan."
        if execution:
            original = plan[0]
            if execution.origin == "local" and original["video"]:
                chosen = tuple(sources)[original["video"]-1:original["video"]]
                execution = replace(execution, source_ids=chosen,
                                    disposition=execution.disposition if chosen else "scope_conflict")
            # Execution only sees the authorized selected subset. Ordinals are now relative to that subset.
            if execution.source_ids:
                sources = {sid: sources[sid] for sid in execution.source_ids}
            tool = execution.tool if execution.disposition == "plan" else "clarify"
            timing = execution.timing
            relative = timing.get("relative")
            speech = speech_requested
            if "speech" in execution.required and not speech and tool != "acoustic_event":
                tool = "clarify"
                notice = "This request needs speech evidence, which is excluded from the current request."
            visual_execution = "visual" in execution.required and "speech" not in execution.required
            if "speech" in execution.excluded or (
                    visual_execution and (tool in {"visual_comparison", "occurrences"}
                                          or execution.origin == "provider" and tool == "search")):
                speech = False
            use_cloud_speech = has_speech_context and speech
            if available and (effective_blocker := cloud_blocker(engine, sources, use_cloud_speech)):
                available = False
                failures.append(dict(phase="preflight", reason=effective_blocker,
                                     detail="Provider synthesis was skipped for the resolved source and evidence scope."))
            part, seconds, span = "none", 0, 0
            if (tool in {"search", "overview", "speech"} and ("at" in timing or relative)
                    and not explicit_mixed(query)):
                if "at" in timing:
                    tool, part, seconds = "temporal", "clock", timing["at"]
                elif relative[0] in {"beginning", "ending", "before", "after"}:
                    tool, part, span = "temporal", relative[0], relative[1] or 0
            targets = []
            if tool in {"cross_comparison", "visual_comparison"}:
                targets = (list(execution.targets)
                           or (original.get("targets") if original["tool"] == tool else None)
                           or [planning_query])
            plan = [dict(tool=tool, query=planning_query, part=part, seconds=seconds, span_seconds=span, video=0,
                         targets=targets)]
            visual_location = tool == "search" and "visual" in execution.required and "speech" not in execution.required
            clip_spec = None
            if tool == "discovery":
                if relative and (relative[0] in {"before", "after"} or relative[1] is None) or (
                        parsed_clip and (parsed_clip.region_part or parsed_clip.region_start_us is not None
                                         or parsed_clip.anchor_us is not None)):
                    # Keep explicit cut boundaries unless the structured path can enforce them.
                    clip_spec = parsed_clip
                else:
                    clip_spec = individual_window(execution) or parsed_clip
            elif tool == "episode_plan":
                clip_spec = None
        elif tool == "discovery":
            clip_spec = parsed_clip
        needs_more_sources = needs_comparison_sources(query, plan[0]["tool"], selected_scope_count)
        if needs_more_sources:
            plan = [dict(tool="clarify", query=query, part="none", seconds=0, span_seconds=0, video=0)]
        tool = plan[0]["tool"]
        compare_regions = len(plan) == 2 and tool == "temporal"
        topic_query = planning_query
        focus_terms = (temporal_topics(topic_query, explicit_range=plan[0]["part"] == "range") if tool == "temporal"
                       else question_topics(topic_query, prefer_subjects=tool in {"search", "occurrences"}))
        if tool in {"search", "occurrences"}:
            names = [normalized_claim(term) for term in re.findall(
                r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b", query)]
        used_tools, raw = [], []
        visual_description = bool(re.search(
            r"\b(?:describe|visible|visibly|see|setting|wearing|seated|appearance|look like|looks like|"
            r"around the base|surroundings)\b", query, re.I))
        thematic = THEMATIC_MOMENTS.search(query) if tool == "discovery" and not CREATOR.search(query) and clip_spec is None else None
        visual_first = None
        if (available and not focus and not (execution and execution.timing) and tool in {"search", "events"}
                and visual_discovery_request(query) and (tool == "search" or not semantic_layer(engine.store, sources))):
            execution = Execution("visual_discovery", "occurrences", tuple(sources), required=("visual",),
                                  distinct=True, count=(execution.count if execution and execution.count else 5))
            tool = "occurrences"
            plan = [plan[0] | {"tool": "occurrences"}]
            budget = Budget(max(budget.until, started + VISUAL_SECONDS), cancelled)
        elif available and not focus and tool in {"search", "speech"} and speech_requested:
            visual_first = visual_condition(query)
            if visual_first:
                budget = Budget(max(budget.until, started + VISUAL_SECONDS), cancelled)
        occurrence_requirements = ()
        occurrence_inspection = dict(shortlisted=None, reviewed=0, failures=failures)
        if available and tool == "occurrences" and "speech" not in execution.required:
            from .reaction_verification import predicate_requirements
            from .setup_profile import read, verified

            if execution.distinct and not verified(read(engine.store), engine.settings):
                failures.append(dict(phase="visual_verification", reason="vision_unverified"))
            else:
                try:
                    if execution.distinct:
                        for source in sources.values():
                            engine.reasoner.authorize(source, {"context", "frames"})
                    occurrence_requirements = predicate_requirements(occurrence_predicate(query), invoke)
                    if not occurrence_requirements:
                        raise InvalidModelOutput("The model did not specify any occurrence evidence requirements.")
                except ConfigurationError:
                    failures.append(dict(phase="visual_verification", reason="frame_authorization"))
                except (ModelError, QueryStopped) as error:
                    failures.append(provider_failure(error, cancelled, "predicate_requirements"))

        relation_diagnostics = {}
        relation_outcome = None
        relation_notice = ""
        project_search_diagnostics = {}
        ordinal_scope_applied = bool(execution and execution.disposition == "plan"
                                     and requested_recording_ordinal(query) is not None)
        scope_limited = execution and (execution.timing.get("range") or execution.timing.get("relative"))

        def collect(commands):
            nonlocal attempts
            for command in commands:
                operation = Operation.parse(command,len(sources))
                if operation is None:
                    query_text = command.get("query") if isinstance(command, dict) else None
                    if isinstance(query_text, str):
                        ordinal = requested_recording_ordinal(query_text)
                        if ordinal is not None and ordinal > len(sources):
                            progress("retrieval")
                            with stage("local_retrieval"):
                                result = search_project(
                                    engine, project, "selected", list(sources), query_text, speech,
                                    cancelled, allow_visual_suggestions=False, deadline=budget.until)
                                record_search_coverage(project_search_diagnostics, result)
                    continue
                before = len(profile.calls)
                progress("retrieval")
                with stage("local_retrieval"):
                    rows, chosen = tool_records(engine, project, operation.command() | {
                                                "slice_words": compare_regions, "user_query": query,
                                                "execution": execution, "clip_spec": clip_spec, "verify_occurrences": available,
                                                "semantic_speech": available and use_cloud_speech and not scope_limited,
                                                "occurrence_requirements": occurrence_requirements,
                                                "occurrence_inspection": occurrence_inspection,
                                                "relation_diagnostics": relation_diagnostics,
                                                "project_search_diagnostics": project_search_diagnostics,
                                                "ordinal_scope_applied": ordinal_scope_applied},
                                                sources, speech, focus, cancelled, budget)
                if operation.tool == "occurrences":
                    attempts += sum(call["kind"].startswith("visual_occurrence_") for call in profile.calls[before:])
                if execution and (execution.timing.get("range") or execution.timing.get("relative")):
                    def in_bounds(row):
                        lo, hi = execution_bounds(execution, sources[row["video_id"]], focus)
                        return lo <= row["start"] < row["end"] <= hi
                    rows = [row for row in rows if in_bounds(row)]
                    chosen = [interval for interval in chosen if in_bounds(interval)]
                raw.extend(rows)
                ranges.extend(interval for interval in chosen if interval not in ranges)
                used_tools.append(command["tool"])
        precise_clock = tool == "temporal" and plan[0]["part"] == "clock" and visual_clock_request(query)
        saved_clock_frames = False
        clock_incomplete = False
        try:
            if precise_clock:
                used_tools.extend(op["tool"] for op in plan)
            else:
                collect(plan[:2])
        except QueryStopped as error:
            notice = "The query deadline left some evidence unread."
            if tool == "occurrences":
                failures.append(provider_failure(error, cancelled, "visual_occurrence_retrieval"))
        if visual_first and budget.remaining() > 6 and not cancelled.is_set():
            from .reaction_verification import predicate_requirements

            verified = []
            try:
                for source in sources.values():
                    engine.reasoner.authorize(source, {"context", "frames"})
                requirements = predicate_requirements(visual_first, invoke)
                probe = Execution("visual_condition", "occurrences", tuple(sources), required=("visual",),
                                  distinct=True, count=2)
                verified, _ = visual_occurrence_rows(
                    engine, project, sources, visual_first, cancelled, Budget(budget.until - 12, cancelled),
                    execution=probe, focus=None,
                    required=requirements, inspection=dict(shortlisted=None, reviewed=0, failures=failures))
                verified = [row for row in verified if row.get("occurrence_verified")]
            except ConfigurationError:
                failures.append(dict(phase="visual_verification", reason="frame_authorization"))
            except (ModelError, QueryStopped) as error:
                failures.append(provider_failure(error, cancelled, "visual_condition"))
            if verified:
                aligned = []
                for row in verified:
                    source = sources[row["video_id"]]
                    bounds = (max(0, row["start"] - 10 * US), min(source["duration"], row["end"] + 10 * US))
                    aligned.extend(item | {"co_timed": row["id"]} for item in temporal_records(
                        engine.store, source, bounds, True, include_spanning=True) if item["kind"] == "transcript")
                raw = verified + aligned
                notice = " ".join(filter(None, (notice, "Speech is limited to intervals where the requested visible "
                                                        "state was verified in original frames.")))
            else:
                notice = " ".join(filter(None, (notice, "The requested visible state could not be verified in the "
                                                        "inspected frames, so the speech below is not shown to "
                                                        "co-occur with it.")))
        if thematic and available and use_cloud_speech and not (execution and execution.timing) and budget.remaining() > 5:
            try:
                variants = invoke(
                    "Suggest two short, distinct phrases for finding real examples of the requested theme "
                    "in native transcript text. Each should describe a behavior or point of view, not just "
                    "repeat the abstract topic. Do not invent quotes, events or timestamps. Theme: "
                    + encode(thematic[1]), LANE_TERMS, 100, "conversation_plan")
                for lookup in dict.fromkeys(variants["queries"]):
                    command = plan[0] | {"user_query": "Find excerpts about " + lookup}
                    with stage("local_retrieval"):
                        matches, _ = tool_records(engine, project, command, sources, speech, focus, cancelled, budget)
                    raw.extend(matches[:4])
            except (ModelError, ConfigurationError, QueryStopped) as error:
                failures.append(provider_failure(error, cancelled, "thematic_expansion"))
        rows = playable_rows(engine.store, list({(row["video_id"], row["id"], row["kind"], row.get("answer")): row
                                                for row in raw}.values()), sources, speech)
        followup_anchor_keys, followup_anchor_rows_added = set(), False
        if (focus and focus.get("video_id") in sources
                and tool in {"search", "visual_comparison", "cross_comparison"}
                and re.search(r"\b(?:else|nearby|around that|around then|that time|same part|visual insert|"
                              r"that (?:view|moment|scene|part|clip|area|spot|sequence)|"
                              r"this (?:view|moment|scene|part|clip|area|spot|sequence))\b",
                              query, re.I)):
            source = sources[focus["video_id"]]
            bounds = (max(0, focus["start"] - 30 * US), min(source["duration"], focus["end"] + 90 * US))
            if bounds[0] < bounds[1]:
                local = playable_rows(engine.store, temporal_records(
                    engine.store, source, bounds, speech), {source["id"]: source}, speech)
                if local:
                    local_keys = {row_identity(row) for row in local}
                    rows = local + [row for row in rows if row_identity(row) not in local_keys]
                    followup_anchor_keys = local_keys
                    followup_anchor_rows_added = True
        relation_active = bool(relation_diagnostics.get("kind"))
        if tool in {"overview", "progression"} and not scope_limited:
            ordinal = plan[0]["video"]
            overview_scope = list(sources.values())[ordinal-1:ordinal] if ordinal else sources.values()
            for source in overview_scope:
                sid = source["id"]
                current = [row for row in rows if row["video_id"] == sid]
                missing = set(PHASES) - {row.get("phase") for row in current}
                speech_gaps = (set(PHASES) - {row.get("phase") for row in current
                    if any(ref["kind"] == "transcript" and informative_passage(ref["text"]) for ref in row["evidence"])}
                    if analysis and speech else None)
                if not (missing or speech_gaps) or not budget.remaining():
                    continue
                with engine.store.connect() as db:
                    events = list(saved_event_rows(db, sid, speech))
                reviewed = [with_phase(row, source) for row in playable_rows(engine.store, events, sources, speech)]
                rows.extend(row for row in reviewed if row["phase"] in missing)
                missing.difference_update(row["phase"] for row in reviewed)
                if missing or speech_gaps:
                    rows.extend(playable_rows(engine.store, indexed_overview_rows(
                        engine.store, source, missing, speech, speech_gaps=speech_gaps, substantive=analysis),
                        sources, speech))
        sampled_overview = []
        if (available and frame_sources and tool in {"overview", "progression"} and not scope_limited
                and budget.remaining() > 4 and not cancelled.is_set()):
            ordinal = plan[0]["video"]
            selected_ids = list(sources)[ordinal - 1:ordinal] if ordinal else list(sources)
            progress("visual")
            try:
                budget.check()
                sampled = overview_frames(engine.store, sources, [sid for sid in selected_ids if sid in frame_sources], rows)
                images = {f"F{i}": (sid, phase, frame) for i, (sid, phase, frame) in enumerate(sampled, 1)}
                if images:
                    recipients = list(dict.fromkeys(sid for sid, _, _ in images.values()))
                    progress("review")
                    attempts += 1
                    visual_budget = Budget(perf_counter() + min(4, budget.remaining() / 2), cancelled)
                    with visual_budget.use():
                        observations = engine.reasoner.infer(
                            sources[recipients[0]],
                            "Describe each sampled still independently for a recording overview. "
                            "Use a brief concrete phrase for directly visible objects, settings or states. "
                            "Return an empty string if unclear or irrelevant. Do not infer actions between stills, "
                            "identify speakers, or describe speech. Question: " + encode(query),
                            object_schema({alias: short_text(150) for alias in images}),
                            ((alias, frame) for alias, (_, _, frame) in images.items()),
                            limit=450, pixels=320, kind="overview_frame_review",
                            additional_sources=[sources[sid] for sid in recipients[1:]],
                        )
                    for alias, (sid, phase, frame) in images.items():
                        if description := observations[alias].strip():
                            sampled_overview.append(dict(id=frame.id, video_id=sid, start=frame.at,
                                end=min(sources[sid]["duration"], frame.at + US), kind="sampled_frame_observation",
                                answer=description, evidence=[frame.reference() | {"kind": "frame"}], phase=phase))
                rows.extend(playable_rows(engine.store, sampled_overview, sources, speech))
            except (ModelError, ConfigurationError, QueryStopped) as error:
                failures.append(provider_failure(error, cancelled, "overview_frame_review"))
        typed_plan = make_plan(plan)
        overview_channels = {"transcript": "transcript_passages", "frame": "indexed_frames"}
        fallbacks = tuple(dict.fromkeys(overview_channels[row["overview_basis"]]
                                       for row in rows if row.get("overview_basis")))
        if fallbacks:
            typed_plan = replace(typed_plan, channels=typed_plan.channels + fallbacks)
        if sampled_overview:
            typed_plan = replace(typed_plan, channels=tuple(dict.fromkeys(typed_plan.channels + ("indexed_frames",))))
        if execution:
            typed_plan = replace(typed_plan, count=execution.count or typed_plan.count,
                                 verification=execution.verification or typed_plan.verification,
                                 clip_duration=clip_spec)
        if activity_count is not None:
            typed_plan = replace(typed_plan, count=activity_count)
        if observe_retrieval is not None:
            observe_retrieval("retrieved", rows)
        text_targets = [row for row in rows if row["kind"] == "screen_text" and row.get("requested_text")]
        visible_text = bool(re.search(r"\b(?:on.screen|place name|location title|label|caption|sign|subtitle)s?\b",
                                      query, re.I))
        clock_regions = tool == "temporal" and plan[0]["part"] == "clock"
        clock_description = bool(re.search(
            r"\b(?:visible|looks? like|on.screen|label|legible|tooltip|inscription|caption|expressions?|colou?r|shown|what is on|"
            r"what (?:(?:can|do) )?(?:i|we|you) see|what .{1,35} fills)\b", query, re.I))
        if compare_regions:
            pairs = []
            spoken_comparison = bool(re.search(r"\b(?:discuss\w*|conversation|speech|talk\w*)\b", query, re.I))
            for region in ranges:
                start, end, sid = region["start"], region["end"], region["video_id"]
                lane = [row for row in rows if row["video_id"] == sid and start <= row["start"] < row["end"] <= end
                        and (not spoken_comparison or any(ref["kind"] == "transcript" for ref in row["evidence"]))]
                themed = [row for row in lane if row["kind"] == "episode_discussion"]
                rest = [row for row in lane if row not in themed]
                if clock_regions and clock_description:
                    lane = [row for row in lane if any(ref["kind"] == "frame" for ref in row["evidence"])]
                    themed = []
                    rest = lane
                choices = even(themed, 6) + even(rest, 5)
                pairs.append([row | {"region": region} for row in choices])
            rows = [row for lane in pairs for row in lane]
        explicit_range = tool == "temporal" and plan[0]["part"] == "range"
        bounded_region_explicit = (tool == "temporal" and (
            explicit_range or (plan[0]["part"] == "ending" and 0 < plan[0]["span_seconds"] <= 150)))
        if not compare_regions and ranges and tool not in {"sequence", "occurrences"} and not relation_active and not bounded_region_explicit:
            episode_groups = {}
            for row in rows:
                if "episode_start" in row:
                    episode_groups.setdefault((row["video_id"], row["episode_start"]), []).append(row)
            episode_candidates = []
            priorities = {"episode_activity": 0, "episode_discussion": 1, "episode_outcomes": 2,
                          "episode_objectives": 3, "episode_events": 4}
            for group in even(list(episode_groups.values()), 5):
                episode_candidates.extend(sorted(group, key=lambda row: priorities.get(row["kind"], 9))[:3])
            primary = sorted((row for row in rows if "primary_rank" in row),key=lambda row:row["primary_rank"])
            supplement = [row for row in rows if "episode_start" not in row and "primary_rank" not in row]
            remaining = 18-len(primary[:6])
            episodes = episode_candidates[:min(14,remaining-4)]
            rows = primary[:6] + episodes + even(supplement, remaining-len(episodes))
        primary_dialogue = []
        retry_speech_anchors = []
        targeted_speech = tool == "speech" and (not SIGNIFICANT.search(query)
                            or bool(re.search(r"\b(?:about|regarding|concerning)\b", query, re.I)))
        if targeted_speech:
            native_anchors = [row for row in rows if row["kind"] == "transcript"]
            direct_anchors = [row for row in native_anchors if row.get("match") != "related"]
            semantic_anchors = [row for row in native_anchors if row.get("match") == "related"]
            rows = [row for row in rows if relevant(row, focus_terms, spoken=True)]
            if available and use_cloud_speech and native_anchors and not scope_limited:
                first = (direct_anchors[:1] + semantic_anchors[:1] if direct_anchors and semantic_anchors
                         else native_anchors[:2])
                retry_speech_anchors = [row for row in semantic_anchors + direct_anchors if row not in first]
                primary_dialogue = playable_rows(engine.store, original_dialogue(
                    engine.store, sources, first, query, per_passage=9 if semantic_anchors else None),
                    sources, speech)[:20]
            if rows and not scope_limited and re.search(r"\b(?:strategy|technique|advice|instructions?|method|(?:what|how) .*suggest)\b",
                                  query, re.I):
                expanded = original_dialogue(engine.store, sources, rows, query)
                if expanded:
                    expanded_ids = {row_identity(row) for row in expanded}
                    rows = expanded + [row for row in rows if row_identity(row) not in expanded_ids]
        clock_visual = clock_regions and (precise_clock or (clock_description and not speech_requested))
        if clock_visual:
            rows = [row for row in rows if any(ref["kind"] == "frame" for ref in row["evidence"])]
        if (tool == "temporal" and not compare_regions and not clock_visual and focus_terms and not focus
                and not relation_active):
            scoped_speech = [row for row in rows if row["kind"] == "transcript"]
            if bounded_region_explicit:
                if explicit_range and not polar_question(query) and not any(
                        focus_terms & salient_words(row.get("answer", "") + " " + row.get("support_text", ""))
                        for row in rows):
                    rows = []
            else:
                rows = [row for row in rows if relevant(row, focus_terms, spoken=row["kind"] == "transcript") or (
                    "primary_rank" in row and re.search(r"\bwarn\w*\b",query,re.I)
                    and re.search(r"\b(?:do not|don.t|never|watch out|be careful)\b",row["answer"],re.I)
                    and bool(focus_terms & salient_words(row["answer"])))]
            direct = [row for row in rows if "primary_rank" in row]
            if direct:
                rows = sorted(direct,key=lambda row:row["primary_rank"])
            if available and clock_regions and clock_direction(query) and scoped_speech:
                native_ids = {row_identity(row) for row in scoped_speech}
                rows = scoped_speech + [row for row in rows if row_identity(row) not in native_ids]
        full_scope = tool in {"overview", "progression"} and not scope_limited
        broad_objectives = tool == "relationships" and not scope_limited and not focus and not objective_terms(query)
        speech_focus = tool == "speech"
        ordinal = plan[0]["video"]
        overview_sources = sources if not ordinal else dict(list(sources.items())[ordinal-1:ordinal])
        compare_progression = full_scope and (
            progression_overview(query, overview_sources, tool)
            or comparison_overview_route(query, overview_sources, tool))
        route_name = ("comparison_progression" if compare_progression else
                      "broad_overview" if full_scope and tool == "overview" else
                      "broad_progression" if full_scope else tool)
        heavy_route = (available and full_scope and len(overview_sources) >= 2
                       and tool in {"overview", "progression"})
        route_budget_name = "heavy_synthesis" if heavy_route else route_name
        stage_state["budgets"] = stage_budgets(
            engine.store, engine.settings, route_budget_name, budget_seconds,
            planning_used=bool(stage_state.get("planning_called")))
        heavy_meta = None
        progression_complete = False
        if full_scope:
            terminal = playable_rows(engine.store,terminal_records(engine.store,overview_sources,speech),sources,speech)
            rows = terminal + [row for row in rows if all(row_identity(row)!=row_identity(last) for last in terminal)]
        else:
            terminal = []
        # A mixed clock question still needs one original-frame reading at the
        # requested timestamp; speech-only clock extraction must not hide it.
        if (clock_regions and not precise_clock and not clock_visual and mixed_clock_visual_request(query)
                and len(overview_sources) == 1 and available and budget.remaining() > 5 and not cancelled.is_set()):
            from .reaction_verification import describe_clock_frame
            from .setup_profile import read, verified

            source = next(iter(overview_sources.values()))
            can_inspect = verified(read(engine.store), engine.settings)
            if can_inspect:
                try:
                    engine.reasoner.authorize(source, {"context", "frames"})
                except ConfigurationError:
                    failures.append(dict(phase="visual_verification", reason="frame_authorization",
                                         detail="Sharing permissions do not allow sending frames for this request."))
                    can_inspect = False
            if can_inspect:
                try:
                    sample = describe_clock_frame(engine.store, engine.reasoner, source,
                                                   plan[0]["seconds"] * US, query, budget)
                except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error, cancelled, "visual_verification"))
                    sample = None
                if sample:
                    attempts += 1
                    rows = [sample] + [row for row in rows if not (
                        row["kind"] == "sampled_frame_observation"
                        and row["video_id"] == sample["video_id"]
                        and row["start"] < sample["end"] and sample["start"] < row["end"])]
                    notice = " ".join(filter(None, (notice,
                        "AI reading of one original frame near the requested time.")))
        if (tool == "search" and used_tools == ["search"] and rows and not (execution and execution.timing)
                and not explicit_mixed(topic_query)):
            rows += targeted_neighbors(engine.store, sources, rows, query, speech, budget)
        if (available and tool == "search" and "speech" in used_tools and speech and not visual_location
                and not (execution and execution.timing) and not explicit_mixed(topic_query)):
            anchors = [row for row in rows if row["kind"] == "transcript"]
            if anchors:
                native = original_dialogue(engine.store, sources, anchors[:1], query)[:12]
                native_keys = {row_identity(row) for row in native}
                rows = native + [row for row in rows if row_identity(row) not in native_keys]
        if tool == "search" and speech and rows and explicit_mixed(topic_query) and not (execution and execution.timing):
            def missing_visual():
                return any(
                    any(row["video_id"] == sid and any(ref["kind"] == "transcript" for ref in row["evidence"])
                        for row in rows)
                    and not any(row["video_id"] == sid and any(ref["kind"] == "frame" for ref in row["evidence"])
                                for row in rows)
                    for sid in sources)
            if missing_visual():
                rows = co_timed_visuals(engine.store, sources, rows)
            if available and missing_visual() and budget.remaining() > 5 and not cancelled.is_set():
                before_calls = len(profile.calls)
                sampled, frame_errors = mixed_original_frame_rows(engine, sources, rows, query, budget,
                                                                   cancelled)
                attempts += len(profile.calls) - before_calls
                for kind, error in frame_errors:
                    if kind == "inference" and error is not None:
                        failures.append(provider_failure(error, cancelled, "visual_verification"))
                if sampled:
                    rows.extend(sampled)
                    notice = " ".join(filter(None, (notice, "AI reading of an original frame near the matched speech.")))
            if missing_visual():
                notice = " ".join(filter(None, (notice, "No visual evidence was available near the matched speech, "
                                                        "so the visual part of the question cannot be answered from the "
                                                        "current evidence.")))
        # A subject-only search query with no indexed row matching that subject is
        # a negative result; do not send unrelated keyword matches to synthesis.
        if (tool == "search" and focus_terms and rows and not explicit_mixed(topic_query) and not any(
                relevant(row, focus_terms) or row_identity(row) in followup_anchor_keys for row in rows)):
            rows = []
        if speech and rows and not relation_active:
            rows = attach_transcript_context(engine.store, sources, rows)
        full_rows = rows
        if analysis and speech and not any(
                row.get("overview_basis") != "frame" and any(ref["kind"] == "frame" for ref in row["evidence"])
                for row in rows):
            notice = " ".join(filter(None, (notice, "No descriptive visual evidence was available for this analysis.")))
        required_coverage = set()
        visual_investigation = visual_location or (tool == "reactions" and not AUDIO_ONLY.search(query)
                                                   and len(overview_sources) == 1)
        if tool == "acoustic_event":
            answer, selected = "The current index cannot verify this sound event from the audio.", []
            notice = "Acoustic-event verification is unavailable. Transcript mentions do not establish audible events."
            rows = []
        elif tool == "clarify":
            answer = (scope_clarification if scope_clarification else
                      "Choose up to three timestamps to inspect together." if clock_request and len(requested_clocks(query)) > 3 else
                      "The requested source is outside the selected scope." if execution and execution.disposition == "scope_conflict" else
                      "The requested count, durations or time bounds conflict." if execution and execution.disposition == "infeasible" else
                      notice if execution and "excluded from the current request" in notice else
                      "Select at least two recordings for this request." if needs_more_sources else
                      "Which options should I compare, and what would make one better for you?"
                      if re.search(r"\b(?:better|best|worse|prefer)\b", query, re.I) else
                      "Who do you mean, and what were they trying to do?" if UNRESOLVED_SUBJECT.search(query) else
                      "Which activity or goal are you asking about?")
            selected = []
        elif relation_active:
            state = relation_diagnostics.get("state")
            relation_notice = relation_diagnostics.get("notice", "")
            if state == "context":
                answer, selected = relation_local_reply(rows, relation_diagnostics, sources)
            else:
                answer = (relation_diagnostics.get("message")
                          or "The anchor relation could not be resolved from the indexed evidence.")
                selected = []
                rows = []
                relation_outcome = ("clarification_required" if state == "ambiguous"
                                    else "partial" if relation_diagnostics.get("incomplete_coverage")
                                    else "insufficient_evidence")
                if state == "ambiguous":
                    typed_plan = replace(typed_plan, clarification=True)
            notice = " ".join(filter(None, (notice, relation_notice)))
        elif tool == "sequence":
            selected = rows
            answer = "\n\n".join(
                "## " + phase + "\n\n" + "\n".join(row["answer"] for row in selected
                                                    if row["sequence_phase"] == phase)
                for phase in ("Before", "During", "After") if any(row["sequence_phase"] == phase for row in selected))
            if not selected:
                answer = "I could not anchor the requested sequence to indexed evidence. Specify a moment or time range."
            notice = "The headings describe the order of indexed intervals. Exact event boundaries and causation remain unverified."
            rows = []
        elif tool == "occurrences":
            spoken = execution.required == ("speech",)
            matching = [row for row in rows if row.get("occurrence_verified") or row.get("occurrence_indexed_speech")]
            distinct = {}
            for item in matching:
                interval = item["video_id"], item["start"], item["end"]
                distinct.setdefault(interval, item)
            selected = sorted(distinct.values(), key=lambda row: (list(sources).index(row["video_id"]), row["start"]))
            if execution.count:
                selected = selected[:execution.count]
            occurrences_found = len(selected)
            if selected:
                if not spoken:
                    mode = provider_mode
                lines = []
                for index, row in enumerate(selected, 1):
                    source = sources[row["video_id"]]
                    seconds = row["start"] / US
                    stamp = (f"{int(seconds // 60)}:{seconds % 60:04.1f}"
                             if seconds >= 60 else f"{seconds:.1f}s")
                    row["label"] = str(index)
                    lines.append(f"**{Path(source['path']).name} · {stamp}** · {row['answer']} [{index}]")
                answer = ("Indexed speech matches:" if spoken else "Confirmed visual occurrences in the bounded search:")
                answer += "\n\n" + "\n\n".join(lines)
            else:
                answer = ("No matching speech excerpt was found." if spoken else
                          "No matching visual occurrence was confirmed in the bounded candidate search.")
                if occurrence_inspection["reviewed"] and all(
                        failure["reason"] == "deadline" and failure["phase"] == "visual_occurrence_verification"
                        for failure in failures):
                    mode = provider_mode
                elif occurrence_inspection["shortlisted"] and not failures:
                    failures.append(dict(phase="visual_occurrence_verification", reason="visual_frames_unavailable"))
            has_shortfall = not execution.count or occurrences_found < execution.count
            partial = [row for row in rows if row.get("occurrence_verified") is False][:2] if has_shortfall else []
            if partial:
                mode = provider_mode
                answer += "\n\nPartial visual observations:\n" + "\n".join(
                    row["answer"] + " Outstanding requirements: "
                    + ", ".join(f"{name} ({state})" for name, state in row["predicate_requirements"].items()
                                if state != "supported")
                    + "." for row in partial)
                selected.extend(partial)
            if spoken:
                notice = "Transcript search is bounded and may miss additional occurrences."
            elif "speech" in execution.required:
                notice = "Joint speech and visual occurrence verification is unavailable."
            else:
                notice = (f"Original-frame verification completed for {occurrence_inspection['reviewed']} intervals. "
                          "Other intervals may contain additional occurrences."
                          if available else "Original-frame verification is unavailable in the selected scope.")
                if any(failure["reason"] == "deadline" for failure in failures):
                    notice += " The time limit prevented checking the rest of the shortlist."
            if execution.count and occurrences_found < execution.count:
                answer = f"Verified {occurrences_found} of {execution.count} requested distinct moments.\n\n" + answer
            rows = []
        elif tool == "events":
            desired = min(20, execution.count or execution.count_min or min(5, execution.count_max or 5))
            if "visual" in execution.required:
                rows = [row for row in rows if any(ref["kind"] == "frame" for ref in row["evidence"])]
            if "speech" in execution.required and ("visual" not in execution.required or not execution.temporal_context):
                rows = [row for row in rows if any(ref["kind"] == "transcript" for ref in row["evidence"])]
            selected = []
            if available and rows:
                before = len(profile.calls)
                try:
                    selected, events_found = review_events(engine, sources, rows[:10], query, speech,
                        execution.temporal_context, desired, invoke, budget, focus, execution,
                        batches=event_candidate_batches)
                    if (execution.temporal_context and (execution.count or execution.count_min)
                            and events_found < desired and len(rows) > 10 and budget.remaining() >= 5):
                        more, count = review_events(engine, sources, rows[10:18], query, speech,
                            True, desired-events_found, invoke, budget, focus, execution,
                            previous=selected, visual_limit=0, batches=event_candidate_batches)
                        selected.extend(row | {"event_index": row["event_index"]+events_found} for row in more)
                        events_found += count
                    if selected:
                        mode = provider_mode
                except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error, cancelled, "event_context_review"))
                    if selected:
                        mode = provider_mode
                attempts += sum(call["kind"].startswith("visual_occurrence_") for call in profile.calls[before:])
            elif not available:
                selected = [row | {"kind": "indexed_event_candidate"} for row in rows
                            if row["kind"] == "verified_event" and focus_terms and relevant(row, focus_terms)][:desired]
            if mode == provider_mode:
                if execution.temporal_context:
                    anchors = sorted((row for row in selected if row["sequence_phase"] == "During"),
                                     key=lambda row: (list(sources).index(row["video_id"]), row["start"]))
                    numbering = {row["event_index"]: i for i, row in enumerate(anchors, 1)}
                    selected = [row | {"event_index": numbering[row["event_index"]]} for row in selected]
                answer = (event_context_reply(selected) if execution.temporal_context else
                          "\n\n".join(row["answer"] for row in selected if row["sequence_phase"] == "During"))
                notice = f"The reviewed shortlist supports {events_found} of {desired} requested events."
                if execution.temporal_context:
                    notice += " Indexed phase boundaries are approximate."
            elif selected:
                answer = "Related indexed candidates:\n\n" + "\n\n".join(row["answer"] for row in selected)
                notice = "Matching the requested event and surrounding context still requires review."
            else:
                answer = "The available evidence did not establish an event satisfying this request."
            rows = []
        elif tool == "episode_plan":
            from .editorial_concepts import concept_rows, duration_batches, final_clips, review_counts

            selected = []
            prepared, concepts, rejected = [], [], []
            episode_diagnostics = dict(generated=len(raw), playable=len(rows), feasible=0,
                                       prepared=0, admitted=0, shortfall=None)
            answer = "No episode meeting the requested count and runtime was established from the available evidence."
            count = execution.count
            if not count or not 1 <= count <= 20:
                answer = "Specify a supported episode count of 1–20 cuts."
                episode_diagnostics["shortfall"] = "unsupported_count"
            elif not any(k.startswith("total_") for k in execution.timing):
                answer = "Specify the combined runtime as a number or range."
                episode_diagnostics["shortfall"] = "combined_runtime_unspecified"
            elif not rows:
                episode_diagnostics["shortfall"] = ("speech_evidence_excluded" if not speech else
                    "no_playable_candidates" if raw else "no_native_candidates")
            elif rows:
                try:
                    candidates = episode_selection(rows, execution, sources, budget)
                    episode_diagnostics["feasible"] = len(candidates)
                    if candidates:
                        prepared = editorial_selection(candidates, count, engine.store)
                    episode_diagnostics["prepared"] = len(prepared)
                    if available and prepared:
                        for batch, packet in duration_batches(engine.store, prepared, use_cloud_speech,
                                                              effective_context_bytes, max_batch=5):
                            budget.check()
                            episode_diagnostics["admitted"] += len(batch)
                            ideas, skipped = concept_rows(engine.store, batch, query, len(batch), use_cloud_speech,
                                                          invoke, packet=packet, episode=True,
                                                          repair_review=repair_editorial_review)
                            concepts.extend(ideas)
                            rejected.extend(item["cut"] for item in skipped if item.get("state") != "unreviewed")
                except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error, cancelled, "episode_review"))
                    episode_diagnostics["shortfall"] = failures[-1]["reason"]
                selected, total, editorial_complete = final_clips(
                    concepts, sources, count, rejected=rejected,
                    execution=execution, spec=individual_window(execution),
                    bounds=lambda source: execution_bounds(execution, source, focus))
                editorial_review = review_counts(prepared, concepts, rejected, selected)
                if not editorial_complete and not episode_diagnostics["shortfall"]:
                    episode_diagnostics["shortfall"] = (
                        "no_feasible_sequence" if not candidates else "no_reviewable_cuts" if not prepared else
                        "provider_unavailable" if not available else
                        "review_packet_did_not_fit" if not episode_diagnostics["admitted"] else
                        "reviewed_sequence_incomplete")
                if selected:
                    status = f"{'Episode' if editorial_complete else 'Partial episode'} outline ({len(selected)}/{count} reviewed cuts)"
                    mode = provider_mode
                    answer = f"{status} · {total/US/60:.2f} minutes.\n\n" + "\n\n".join(
                        f"**{i}. {row['title']}** · {row['answer']}"
                        + (f"\n\nSuggested hook · {row['hook']}\n\nWhy it works · {row['why']}"
                           if row.get("hook") or row.get("why") else "")
                        for i, row in enumerate(selected, 1))
                notice = ("The bounded search uses continuous speech-backed cuts. Check audiovisual continuity in playback."
                          if editorial_complete else "The reviewed cuts do not establish a complete episode meeting all constraints.")
            if episode_diagnostics["shortfall"]:
                notice = " ".join(filter(None, (notice, "Episode shortfall: " +
                    episode_diagnostics["shortfall"].replace("_", " ") + ".")))
            editorial_review = (editorial_review or review_counts(prepared, concepts, rejected, selected)) | {
                "sequence": episode_diagnostics}
            rows = []
        elif precise_clock and len(overview_sources) != 1:
            answer, selected, rows = "Choose one recording for these timestamped views.", [], []
            tool = "clarify"
        elif precise_clock:
            from .media import assert_original
            from .reaction_verification import inspect_clock_points
            from .setup_profile import read, verified
            from .store import save_frames

            typed_plan = replace(typed_plan, channels=("original_frames",), verification="original_frame")
            source = next(iter(overview_sources.values()))
            points = [op["seconds"] * US for op in plan]
            can_inspect = available
            visual_limit = ("Visual reasoning is off for this request." if not cloud_requested
                            else "The configured provider or sharing settings are unavailable for this scope.")
            if can_inspect and not verified(read(engine.store), engine.settings):
                failures.append(dict(phase="visual_verification", reason="vision_unverified"))
                can_inspect = False
                visual_limit = "The configured model's image capability has not been verified."
            if can_inspect:
                try:
                    engine.reasoner.authorize(source, {"context", "frames"})
                except ConfigurationError:
                    failures.append(dict(phase="visual_verification", reason="frame_authorization"))
                    can_inspect = False
                    visual_limit = "Sharing permissions do not allow sending these frames."
            progress("frames")
            before = len(profile.calls)
            selected, originals, comparison, error = inspect_clock_points(
                engine.store, engine.reasoner, source, points, query, budget, infer=can_inspect)
            if cancelled.is_set():
                from .conversations import TurnChanged
                raise TurnChanged("The request was cancelled before saving the turn.")
            attempts += len(profile.calls) - before
            if error:
                failures.append(provider_failure(error, cancelled, "visual_verification"))
            if persist and originals:
                with engine.store.connect() as db:
                    assert_original(source)
                    save_frames(db, source, originals)
                saved_clock_frames = True
            lines = []
            for index, row in enumerate(selected, 1):
                target, actual = row["requested_at"], row["start"]
                stamp = overview_time(actual) + f".{actual % US // 1000:03}"
                requested = (f" (requested {overview_time(target)})" if target != actual else "")
                if row["indexed_substitute"] and row["kind"] == "sampled_frame_observation":
                    requested += " (nearby indexed frame)"
                row["label"] = str(index)
                lines.append(f"**{stamp}**{requested} · {row['answer']} [{index}]")
            missing = [overview_time(point) for point in points
                       if not any(row["requested_at"] == point for row in selected)]
            if missing:
                lines.append("No nearby frame was recoverable for " + ", ".join(missing) + ".")
            if not can_inspect:
                lines.append(visual_limit + " Any cited images are previews.")
            elif error:
                lines.append("The visual analysis could not be completed. Any cited images are previews.")
            elif len(points) > 1 and not comparison:
                lines.append("The available views do not establish a complete comparison.")
            if any(row["kind"] == "sampled_frame_observation" for row in selected):
                mode = provider_mode
            answer = "\n\n".join(([comparison] if comparison else []) + lines)
            ranges = [dict(video_id=source["id"], start=row["start"], end=row["end"]) for row in selected]
            clock_incomplete = bool(missing or len(points) > 1 and not comparison
                                    or any(row["kind"] == "frame_candidate" for row in selected))
            rows = []
        elif compare_regions and clock_visual and available and len(overview_sources) == 1:
            from .reaction_verification import describe_clock_frame

            source = next(iter(overview_sources.values()))
            selected = []
            for point in plan:
                try:
                    sample = describe_clock_frame(engine.store, engine.reasoner, source, point["seconds"]*US,
                                                  query, budget, single_slot=True)
                except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error, cancelled, "visual_verification"))
                    sample = None
                if sample:
                    attempts += 1
                    selected.append(sample)
            answer = "\n\n".join(f"{row['start']/US:.1f}s · {row['answer']}" for row in selected)
            if selected:
                mode, rows = provider_mode, []
                notice = "AI readings of the cited original frames."
            else:
                selected = local_clock_frames(engine.store, source, plan)
                answer = ("The cited frames are available for review." if selected else
                          "No indexed frame was found at the requested time.")
        elif clock_visual and not available and len(overview_sources) == 1:
            selected = local_clock_frames(engine.store, next(iter(overview_sources.values())), plan)
            answer = ("The cited frames are available for review." if selected else
                      "No indexed frame was found at the requested time.")
            rows = []
        elif compare_regions:
            selected = [row for lane in pairs for row in lane[:2]]
            answer = ("\n\n".join(f"**{row['region']['start']/US:.0f}–{row['region']['end']/US:.0f}s** · {row['answer']}"
                                  for row in selected) if selected else
                      "There is no usable evidence in the requested time ranges.")
        elif (available and (visual_location or (visual_description and ranges))
              and not text_targets and budget.remaining() > 5
              and (not ranges or visual_description)
              and not followup_anchor_rows_added
              and (not rows or (len(overview_sources) > 1 and not any(
                  any(ref["kind"] == "frame" for ref in row["evidence"])
                  and (relevant(row, focus_terms) or row_identity(row) in followup_anchor_keys)
                  for row in rows)))
              and (not (execution and execution.timing) or bool(ranges)
                   or bool(focus and execution.timing.get("range")))):
            # Reuse source-level visual investigation; no mutation of the project snapshot.
            typed_plan = replace(typed_plan, verification="original_frame")
            selected = []
            answer = "The available index does not establish an answer to this question."
            calls_before = len(profile.calls)
            try:
                inspected = 0
                lanes = sorted(overview_sources.items(), key=lambda pair: not any(
                    row["video_id"] == pair[0] for row in rows))
                for sid, source in lanes[:3]:
                    if budget.remaining() < 4:
                        break
                    try:
                        engine.reasoner.authorize(source, {"context", "frames"})
                        window = budget.remaining()/max(1, min(3, len(lanes))-inspected)
                        with stage("visual_investigation_recovery"), Budget(perf_counter()+window, cancelled).use():
                            bound = next((item for item in ranges if item["video_id"] == sid), None)
                            control = ((focus["start"], focus["end"])
                                       if focus and sid == focus["video_id"]
                                       else (bound["start"], bound["end"]) if bound else None)
                            response = engine.ask(sid, query, control=control, persist=False, transcripts=False,
                                                  cancelled=cancelled, investigate_visual=True, reason_over_text=False,
                                                  expected_fingerprint=source["fingerprint"])
                    except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                        failures.append(provider_failure(error, cancelled, "visual_investigation_recovery"))
                        continue
                    finally:
                        inspected += 1
                    candidates = investigation_rows(response, sid)
                    selected.extend(row for row in playable_rows(engine.store, candidates, overview_sources, False)
                                    if len(row["evidence"]) == next(len(c["evidence"]) for c in candidates if c["id"] == row["id"]))
                    if observe_retrieval is not None:
                        observe_retrieval("visual_investigation_recovery", candidates)
                if selected:
                    # Name the recording and source time. A visual locator that omits
                    # provenance is not a usable answer even when the frame reading is correct.
                    unique = {}
                    for row in selected:
                        unique.setdefault((row["video_id"], row["start"], row["end"]), row)
                    selected = list(unique.values())[:8]
                    lines = []
                    for row in selected:
                        source = sources.get(row["video_id"]) or engine.store.source(row["video_id"])
                        seconds = row["start"] / US
                        stamp = (f"{int(seconds // 60)}:{seconds % 60:04.1f}"
                                 if seconds >= 60 else f"{seconds:.1f}s")
                        doubt = (row.get("uncertainty") or "").strip()
                        reading = (f"Possible match, not confirmed: {row['answer'].strip()} ({doubt.rstrip('.')})"
                                   if doubt else row["answer"])
                        lines.append(f"**{Path(source['path']).name} · {stamp}** · {reading}")
                    named = {row["video_id"] for row in selected}
                    prefix = (f"Found in {len(named)} recordings:\n\n" if len(named) > 1 else "")
                    answer = prefix + "\n\n".join(lines)
                    mode = provider_mode
                    notice = "AI inspection of cited sampled frames. Event boundaries and uninspected intervals remain open."
                    notice += " " + " ".join(dict.fromkeys(row["uncertainty"] for row in selected if row.get("uncertainty")))
                else:
                    indexed = [row for row in rows if relevant(row, focus_terms) and named_support([row])
                               and any(ref["kind"] == "frame" for ref in row["evidence"])]
                    answer, selected = local_reply(indexed, [], sources)
                    notice = "Original-frame checks did not establish the subject. Any returned findings are indexed candidates."
                if len(overview_sources) > 1:
                    notice += " Original-frame inspection was bounded within the selected recordings."
            except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                failures.append(provider_failure(error, cancelled, "visual_investigation_recovery"))
            finally:
                attempts += len(profile.calls) - calls_before
            rows = []
        elif text_targets and visible_text and tool == "search":
            from .reaction_verification import check_comparison_landmark

            label = text_targets[0]["requested_text"]
            selected = [row for row in text_targets if row["requested_text"] == label][:2]
            match = None
            if available:
                try:
                    match = check_comparison_landmark(engine.store, engine.reasoner, sources,
                        [row | {"comparison_target": query} for row in selected], query, label, budget, label_only=True)
                except (ConfigurationError, ModelError, QueryStopped) as error:
                    failures.append(provider_failure(error, cancelled, "visual_verification"))
            if match:
                attempts += 1
                reading = match["reading"]
                concise = f"The cited frame shows “{reading}”."
                match = match | {"answer": concise}
                answer, selected, mode = concise, [match], provider_mode
                notice = "AI reading of the cited original frame."
            else:
                answer = selected[0]["answer"] + " Confirm the label in the cited frame."
            rows = []
        elif clock_visual and available and len(overview_sources)==1:
            from .reaction_verification import describe_clock_frame

            try:
                match = describe_clock_frame(engine.store,engine.reasoner,next(iter(overview_sources.values())),
                                             plan[0]["seconds"]*US,query,budget)
            except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                match = None
                failures.append(dict(phase="visual_verification",reason="inspection_unavailable",detail=str(error)))
            if match:
                attempts += 1
                answer, selected, mode = match["answer"], [match], provider_mode
                notice = "AI reading of one original frame near the requested time."
                rows = []
            else:
                selected = local_clock_frames(engine.store, next(iter(overview_sources.values())), plan)
                answer = ("The cited frame is available for review." if selected else
                          "No indexed frame was found at the requested time.")
                rows = []
        elif tool == "visual_comparison" and available and len(plan[0]["targets"]) == 1 and re.search(
            r"\b(?:angle|framing|framed|perspective|camera|same|shared|both recordings|visits?)\b", query, re.I):
            from .reaction_verification import compare_original_frames

            identity = bool(re.search(r"\b(?:same|shared|both recordings|visits?)\b", query, re.I)
                            and not re.search(r"\b(?:camera angles?|framing|perspective)\b", query, re.I))
            try:
                result = compare_original_frames(engine.store,engine.reasoner,sources,rows,query,budget,
                                                 identity=identity)
            except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                result = None
                failures.append(dict(phase="visual_verification",reason="inspection_unavailable",detail=str(error)))
            if result:
                attempts += 1
                answer, selected = result
                mode, rows = provider_mode, []
                notice = "AI comparison of one sampled original frame per cited recording."
            elif identity and location_qualifiers(query):
                answer, selected, rows = (
                    "The sampled evidence did not establish a comparable view of the requested location in both recordings.",
                    [], [])
            else:
                answer, selected = local_reply(rows, ranges, sources)
        elif tool == "visual_comparison" and available and len(plan[0]["targets"])==2:
            from .reaction_verification import check_comparison_landmark

            for target in plan[0]["targets"]:
                named = re.search(r"\b(?:at|near|called|named)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){1,3})\b", target)
                already_evidenced = any(row["comparison_target"] == target for row in rows)
                reserve = []
                if not named and not already_evidenced and not scope_limited:
                    named = re.search(r"\b([A-Z][\w'-]+(?:\s+(?:(?:of|the|and)\s+)?[A-Z][\w'-]+){1,3})\b", target)
                    if named and budget.remaining() > 12:
                        head = named[1].split()[0]
                        candidates = search_project(engine, project, "selected", list(sources),
                            f"Find a visible {head}", False, cancelled, allow_visual_suggestions=False,
                            deadline=budget.until)
                        record_search_coverage(project_search_diagnostics, candidates)
                        reserve = [item | {"comparison_target": target} for item in candidates["findings"][:4]]
                        if observe_retrieval is not None:
                            observe_retrieval("named_visual_reserve", reserve)
                if not named:
                    continue
                try:
                    match=check_comparison_landmark(engine.store,engine.reasoner,sources,rows+reserve,
                                                    target,named[1],budget, localized=bool(reserve))
                except (ConfigurationError, ModelError, QueryStopped) as error:
                    match=None
                    failures.append(dict(phase="visual_verification",reason="inspection_unavailable",detail=str(error)))
                if match:
                    attempts+=1
                    rows=[match]+[row for row in rows if row.get("comparison_target")!=target]
                    companion = next((item for item in rows if item.get("comparison_target") != target
                                      and item["video_id"] != match["video_id"]), None)
                    if companion and companion["kind"] == "ai_observation" and budget.remaining() > 9:
                        try:
                            side = check_comparison_landmark(engine.store, engine.reasoner, sources,
                                [companion], companion["comparison_target"], None, budget, localized=True)
                            if side:
                                attempts += 1
                                rows = [match, side]
                        except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                            failures.append(provider_failure(error, cancelled, "visual_verification"))
            answer, selected = local_reply(rows, ranges, sources)
        elif tool == "visual_comparison":
            selected = []
            for sid in overview_sources:
                selected.extend([row for row in rows if row["video_id"] == sid][:2])
            answer = ("Indexed visual descriptions by recording:\n\n" + "\n\n".join(
                f"Recording {list(overview_sources).index(row['video_id'])+1} · {row['answer']}" for row in selected)
                if selected else "The available index did not establish the requested visual subjects.")
            notice = "Resemblance alone does not establish a shared location or identity."
        elif tool == "cross_comparison":
            targets = plan[0]["targets"]
            region = project_comparison(query)
            if region and region[0] in {"causal", "identity"}:
                from .reaction_verification import check_comparison_landmark

                reserved = [row for row in rows if row["kind"] == "visual_suggestion"]
                rows = [row for row in rows if row["kind"] != "visual_suggestion"]
                if available:
                    lanes = {}
                    for row in reserved:
                        lane = (row["video_id"], row["comparison_target"])
                        if region[0] == "causal" and any(item["comparison_target"] == lane[1] for item in rows):
                            continue
                        lanes.setdefault(lane, []).append(row)
                    for (sid, target), candidates in list(lanes.items())[:2]:
                        if budget.remaining() < 5:
                            break
                        try:
                            match = check_comparison_landmark(engine.store, engine.reasoner, {sid: sources[sid]},
                                                              candidates, target, None, budget, localized=True)
                        except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                            failures.append(provider_failure(error, cancelled, "visual_verification"))
                            continue
                        if match:
                            rows.append(match)
                            attempts += 1
            missing = [target for target in targets if not any(row["comparison_target"] == target for row in rows)]
            if (available and speech and not scope_limited and len(targets) > 1 and len(missing) == 1
                    and SPEECH.search(query) and budget.remaining() >= 5):
                target = missing[0]
                try:
                    variants = invoke(
                        "Write up to two short search phrases for finding speech about this target. "
                        "Use everyday spoken wording. One phrase should be a transcript-style utterance someone "
                        "might actually say while coordinating the action. Include concrete verbs. Use the other "
                        "phrase for synonymous content words. Preserve the requested action and its relationship. "
                        "A phrase about only one part of the target is too broad. Do not provide an answer, recording, "
                        "or timestamp. "
                        "Target: " + encode(target), LANE_TERMS, 100, "conversation_plan")
                    expanded = []
                    for lookup in dict.fromkeys(variants["queries"]):
                        budget.check()
                        expanded.extend(cross_records(engine, project, sources, list(sources),
                            plan[0] | {"targets": [target], "lookup": lookup,
                                       "project_search_diagnostics": project_search_diagnostics},
                            speech, cancelled, budget))
                    if observe_retrieval is not None:
                        observe_retrieval("lane_expansion", expanded)
                    rows += playable_rows(engine.store, expanded, sources, speech)
                except (ModelError, ConfigurationError, QueryStopped) as error:
                    failures.append(provider_failure(error, cancelled, "lane_expansion"))
            slots = {}
            for row in rows:
                slots.setdefault((row["video_id"],row["comparison_target"]),[]).append(row)
            rows = []
            for group in slots.values():
                ranked = sorted(group, key=lambda row: not row.get("comparison_reciprocal", False))
                unique = {}
                for row in ranked:
                    unique.setdefault(row_identity(row), row)
                rows.extend(list(unique.values())[:2])
            if len(plan[0]["targets"])>1:
                picked={}
                for row in rows:
                    lane=row["comparison_target"]
                    if lane not in picked or row.get("comparison_score",0)>picked[lane].get("comparison_score",0):
                        picked[lane]=row
                answer,selected=local_reply(list(picked.values()),ranges,sources)
            else:
                answer, selected = local_reply([group[0] for group in slots.values()], ranges, sources)
            region = project_comparison(query)
            if available and region and region[0]=="ending" and len({row["video_id"] for row in rows})>=2:
                from .reaction_verification import compare_original_frames

                try:
                    compared = compare_original_frames(engine.store,engine.reasoner,sources,rows,query,budget)
                except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error,cancelled,"visual_verification"))
                    compared = None
                if compared:
                    answer, selected = compared
                    attempts += 1
                    mode, rows = provider_mode, []
        elif clip_spec is not None and not rows:
            selected = []
            answer = (clip_spec.error or
                      "No continuous speech-backed candidate satisfying the requested duration and scope was found. "
                      "Explicit-length visual-only discovery is not supported by this path yet.")
        elif thematic:
            native = [row for row in rows if row["kind"] in {"source_utterances", "transcript"}]
            rows = [row | {"editorial": False, "ranking": None} for row in native[:18]]
            selected = []
            answer = "The available excerpts do not establish examples that address this theme."
        elif tool == "stories":
            rows = select_stories(rows, sources, max(12, 3 * requested_count(query)))
            selected = rows[:requested_count(query)]
            answer = ("Potential stories from the indexed discussion:\n\n" +
                      "\n\n".join(row["answer"] for row in selected) if selected
                      else "The indexed discussion does not establish a distinct personal story.")
        elif tool == "reactions":
            distinct = []
            for row in sorted(rows, key=lambda item: (item["kind"] != "verified_event",
                                                       item["end"] - item["start"], item["start"])):
                if not any(row["video_id"] == other["video_id"] and
                           row["start"] < other["end"] and other["start"] < row["end"] for other in distinct):
                    distinct.append(row)
            rows = selected = distinct[:6]
            if selected:
                answer = "\n\n".join(("Verified visual evidence: " if row["kind"] == "verified_event"
                                       else "Indexed visual suggestion: ") + row["answer"] for row in selected)
                if any(row["kind"] != "verified_event" for row in selected):
                    notice = "Review the cited footage to confirm the reaction and its timing."
            else:
                answer = "The available index does not establish this reaction."
            reaction_trace = dict(provider=engine.settings.provider, model=engine.settings.reasoner_model,
                                  indexed_candidates=len(distinct), explored_intervals=0, model_calls=0,
                                  configuration=blocker or ("enabled" if available else "local_only"))
            if available and len(overview_sources) == 1 and not AUDIO_ONLY.search(query):
                from .reaction_verification import verify_reactions

                try:
                    found, errors, count = verify_reactions(engine.store, engine.reasoner,
                        next(iter(overview_sources.values())), distinct, query, budget, include_speech=speech)
                except ConfigurationError as error:
                    found, errors, count = [], [str(error)], 0
                for detail in errors:
                    failures.append(dict(phase="visual_verification", reason="inspection_unavailable", detail=detail))
                calls = sum(call["kind"] == "visible_reaction" for call in profile.calls)
                attempts += calls
                reaction_trace.update(explored_intervals=count, model_calls=calls, findings=len(found))
                if found:
                    selected, mode = found, provider_mode
                    answer = "\n\n".join(
                        {"contextual_reaction":"Visible change during speech: ",
                         "expression":"Visible expression: ","possible_reaction":"Possible reaction: "}
                        [row["reaction_grounding"]]+row["answer"] for row in found)
                    notice = "The result distinguishes visible behavior from synchronized speech context. Cause is unverified."
                elif count:
                    notice = f"Automatic original-frame inspection checked {count} indexed candidate intervals."
        elif full_scope:
            primary, extra = coverage_rows(rows, overview_sources)
            required_coverage = {(row["video_id"], row["phase"]) for row in primary
                                 if row.get("overview_basis") != "frame"}
            if compare_progression:
                answer, selected = progression_reply(overview_sources, primary), primary
            else:
                answer, selected = coverage_reply(engine.store, overview_sources, rows, speech, tool == "progression",
                                                  keep_passages=analysis)
            rows = (primary + extra)[:24]
        elif speech_focus:
            answer, selected = conversation_reply(rows, bool(SIGNIFICANT.search(query)))
            if primary_dialogue:
                native_ids = {row_identity(row) for row in primary_dialogue}
                extras, extra_ids = [], set()

                def add_extra(row):
                    identity = row_identity(row)
                    if identity in native_ids or identity in extra_ids:
                        return
                    extra_ids.add(identity)
                    extras.append(row)

                # Keep the other top-ranked direct speech matches visible even
                # when the highest-ranked anchor has a large dialogue window.
                for row in native_anchors or rows:
                    add_extra(row)
                for row in rows:
                    add_extra(row)
                rows = primary_dialogue + extras[:6]
            else:
                rows = selected + [row for row in rows if row not in selected][:12]
        elif broad_objectives:
            answer, selected = broad_objective_reply(rows, sources)
            rows = rows[:18]
        else:
            if bounded_region_explicit:
                order = {sid: index for index, sid in enumerate(sources)}
                rows = sorted(rows, key=lambda row: (order.get(row["video_id"], 0), row["start"],
                                                      row["end"], row["kind"]))[:60]
            elif explicit_mixed(topic_query):
                rows = _mixed_balanced_limit(rows, 18)
            else:
                rows = rows[:18]
            fallback = [row for row in rows if (relevant(row, focus_terms) or row.get("co_timed")
                        or row.get("mixed_role") in {"speech", "visual"}
                        or row_identity(row) in followup_anchor_keys) and named_support([row])] if tool == "search" else rows
            if names and not named_support(rows):
                rows = []
            answer, selected = local_reply(fallback, ranges, sources)
        if speech and rows and not relation_active:
            # Re-apply after dialogue/primary-row assembly so every candidate
            # carries contiguous ASR context into the provider packet.
            rows = attach_transcript_context(engine.store, sources, rows)
        if observe_retrieval is not None:
            observe_retrieval("shortlist", rows)
        ranking = next((row["ranking"] for row in rows if row.get("ranking")), None) if tool == "discovery" else None
        if clip_spec is not None and rows and not ranking:
            ranking = dict(considered=len(rows), requested=clip_spec.count)
        compact = full_scope or broad_objectives
        brief_guide = full_scope and len(overview_sources) == 1 and answer_limits(compact, ranking, query)[0] <= 6
        compact_packet, knowledge_metrics = None, None
        digests, combined_digest_bytes = None, 0
        heavy_two_stage = False
        digest_limit = min(effective_context_bytes, 12_000 + 3500*len(overview_sources))
        if heavy_route and not cancelled.is_set():
            progress("heavy_synthesis")
            digests, combined_digest_bytes = build_recording_digests(
                engine.store, overview_sources, use_cloud_speech, query,
                max_bytes_per_recording=min(12_000, max(1024, effective_context_bytes)))
            heavy_meta = {"route": "heavy_synthesis", "mode": "combined", "two_stage": False,
                          "combined_digest_bytes": combined_digest_bytes,
                          "effective_context_bytes": effective_context_bytes, "recordings": []}
            heavy_two_stage = combined_digest_bytes > effective_context_bytes
        if heavy_route and heavy_two_stage and not cancelled.is_set():
            heavy_meta["mode"] = "two_stage"
            heavy_meta["two_stage"] = True
            stage_state["heavy"] = True
            progress("heavy_synthesis")
            merged_rows = []
            if available and not cancelled.is_set() and budget.remaining() > 1:
                for digest in digests:
                    entry = {"source_id": digest["source_id"], "filename": digest["filename"],
                             "digest_bytes": digest["bytes"]}
                    try:
                        prompt, aliases = sub_synthesis_prompt(
                            digest, max_bytes=max(1024, effective_context_bytes - 1024))
                        result = invoke(prompt, SUB_SCHEMA, 1400, "heavy_recording_summary")
                        summary_rows = rows_from_sub_synthesis(digest, result, aliases)
                        if summary_rows:
                            merged_rows.extend(summary_rows)
                            entry["synthesis"] = "provider"
                            entry["rows"] = len(summary_rows)
                        else:
                            fallback_rows = deterministic_rows([digest])
                            merged_rows.extend(fallback_rows)
                            entry["synthesis"] = "deterministic"
                            entry["rows"] = len(fallback_rows)
                    except (ModelError, ConfigurationError, QueryStopped, InvalidModelOutput) as error:
                        fallback_rows = deterministic_rows([digest])
                        merged_rows.extend(fallback_rows)
                        entry["synthesis"] = "deterministic"
                        entry["rows"] = len(fallback_rows)
                        entry["fallback_reason"] = provider_failure(error, cancelled,
                                                                    "heavy_recording_summary")["reason"]
                    heavy_meta["recordings"].append(entry)
            else:
                for digest in digests:
                    fallback_rows = deterministic_rows([digest])
                    merged_rows.extend(fallback_rows)
                    heavy_meta["recordings"].append({
                        "source_id": digest["source_id"], "filename": digest["filename"],
                        "digest_bytes": digest["bytes"], "synthesis": "deterministic",
                        "rows": len(fallback_rows)})
            if not merged_rows:
                merged_rows = deterministic_rows(digests)
            with stage("compact_context_construction"):
                compact_packet = knowledge_context(engine.store, overview_sources, merged_rows,
                                                   use_cloud_speech, query, effective_context_bytes,
                                                   overview_digest=True)
            knowledge_metrics = compact_packet[3]
            route_name = "heavy_synthesis"
            heavy_meta["merged_rows"] = len(merged_rows)
            heavy_meta["included_rows"] = knowledge_metrics.get("included_rows", 0)
            heavy_meta["omitted_rows"] = knowledge_metrics.get("omitted_rows", 0)
            heavy_meta["omitted_episodes"] = knowledge_metrics.get("omitted_episodes", 0)
            omission = context_omission_notice(knowledge_metrics)
            if omission:
                notice = " ".join(filter(None, (notice, omission)))
            if available and (not compact_packet[0] or knowledge_metrics["over_budget"]):
                available = False
                notice = " ".join(filter(None, (notice, "No playable compact evidence fit the context budget.")))
        elif compare_progression and not cancelled.is_set():
            compact_packet = knowledge_context(engine.store, overview_sources, primary + extra, use_cloud_speech,
                                               query, digest_limit, overview_digest=True)
            knowledge_metrics = compact_packet[3]
            omission = context_omission_notice(knowledge_metrics)
            if omission:
                notice = " ".join(filter(None, (notice, omission)))
        elif compact and overview_sources and not cancelled.is_set():
            candidates = full_rows
            if ranking:
                candidates = [row | {"ranking_candidate": True} for row in rows] + playable_rows(
                    engine.store, [row for source in overview_sources.values()
                                   for row in whole_records(engine.store, source, speech)
                                   if "episode_start" in row], sources, speech)
            elif full_scope:
                structured = {row["video_id"] for row in full_rows if "episode_start" in row}
                candidates = [row for row in full_rows if row.get("terminal") or row["kind"] != "ai_observation"
                              or row["video_id"] not in structured]
                candidates = [row for row in candidates if row.get("overview_basis") != "frame"]
            with engine.store.connect() as db:
                events = [row for sid in overview_sources for row in saved_event_rows(db, sid, speech)]
            candidates = candidates + playable_rows(engine.store, events, sources, speech)
            candidates = [with_phase(row, sources[row["video_id"]]) for row in candidates]
            with stage("compact_context_construction"):
                compact_packet = compact_scope(engine.store, project, overview_sources, candidates, speech, tool, query,
                                               effective_context_bytes)
            knowledge_metrics = compact_packet[3]
            omission = context_omission_notice(knowledge_metrics)
            if omission:
                notice = " ".join(filter(None, (notice, omission)))
            if available and (not compact_packet[0] or knowledge_metrics["over_budget"]):
                available = False
                notice = " ".join(filter(None, (notice, "No playable compact evidence fit the context budget.")))
        uncertainty, claims, claim_diagnostics = "", [], []
        claim_budget, output_tokens, prompt_bytes = None, None, None
        provider_abstained = False
        if available and not ranking and tool != "reactions" and rows and budget.remaining() and not cancelled.is_set():
            correction = ""
            navigation = navigation_context(engine.store, overview_sources, use_cloud_speech) if full_scope and not compact_packet else []
            claim_budget, output_tokens = answer_limits(compact, ranking, query, len(overview_sources))
            if compare_progression:
                claim_budget = min(24, 3*len(overview_sources)+1)
                output_tokens = min(2800, 500+350*len(overview_sources))
            for step in range(2):
                try:
                    aliases = {f"E{i}": row for i, row in enumerate(rows, 1)}
                    packet = {alias: dict(video=list(sources).index(row["video_id"])+1,
                                          source=Path(sources[row["video_id"]]["path"]).name,
                                          start_s=round(row["start"]/US, 1), end_s=round(row["end"]/US, 1),
                                          kind=row["kind"], status=row.get("status"),
                                          phase=row.get("phase"), requested_region=row.get("region"),
                                          comparison_target=row.get("comparison_target"),
                                          text=row["answer"][:500],
                                          uncertainty=row.get("uncertainty", "")[:280],
                                          source_context=packet_context(row)[:680],
                                          provenance=[ref["kind"] for ref in row["evidence"]],
                                          speech_tracks=sorted({ref.get("track") for ref in row["evidence"]
                                                                if ref.get("kind") == "transcript"
                                                                and ref.get("track") is not None}),
                                          editorial=bool(row.get("editorial")), why=row.get("why", ""),
                                          angle=row.get("angle", "")) for alias, row in aliases.items()}
                    if compact_packet:
                        aliases, packet, navigation, _ = compact_packet
                    instruction = query
                    has_transcript = any(any(ref["kind"] == "transcript" for ref in row["evidence"]) for row in rows)
                    has_visual = any(any(ref["kind"] == "frame" for ref in row["evidence"]) for row in rows)
                    if has_transcript and has_visual and asks_both(query):
                        instruction += (" The packet contains both spoken and visual evidence. Answer every part of "
                                        "the question: give separate cited claims for what was said and for what is "
                                        "visible or shown, using both kinds of evidence where requested.")
                    if has_visual and not has_transcript:
                        instruction += (" Include every requested visible element stated in the evidence, using "
                                        "concrete details from both text and source_context such as framing, "
                                        "signs or labels, setting, time of day and named objects.")
                    if focus and (followup_anchor_rows_added or tool in {"search", "speech", "visual_comparison"}):
                        if focus.get("video_id") in sources:
                            anchor_label_text = (f"{focus.get('start', 0) // US}-{focus.get('end', 0) // US} "
                                                 f"seconds in {Path(sources[focus['video_id']]['path']).name}")
                            instruction += (f" This is a follow-up around the cited interval {anchor_label_text}. "
                                            "Prefer evidence in or adjacent to that interval; for 'what else', "
                                            "'nearby' or 'visual insert' questions report the additional nearby "
                                            "evidence rather than repeating the anchor description.")
                    if tool in {"speech", "search", "temporal"} and re.match(r"\s*how\b", query, re.I):
                        instruction += (" Give the complete direct method from the evidence, including the object "
                                        "being prepared or used and any named container or tool; omit "
                                        "unrelated later steps.")
                    if TIMESTAMP_REQUEST.search(query):
                        instruction += (" Timestamps are added automatically from the cited evidence. Do not write "
                                        "clock times, seconds, minutes or durations in claim text unless the evidence "
                                        "text itself states them.")
                    if plan[0].get("anchor_window"):
                        low, high = plan[0]["anchor_window"]
                        side = "after" if plan[0].get("anchor_direction") == "after" else "before"
                        instruction += (f" The stated time ({low}-{high} seconds) identifies the earlier anchor, not the "
                                        f"answer window. The evidence covers the footage {side} that anchor. Answer the "
                                        "requested outcome from that footage, distinguishing it from the anchor. If the "
                                        "outcome is not established by the evidence, say it is not established in the "
                                        "examined footage instead of claiming it never happened.")
                    if tool == "temporal" and plan[0]["part"] in {"ending", "range"}:
                        instruction += (" Within this bounded region, include every directly relevant stated detail "
                                        "needed to answer the question, such as preparations, reasons, outcomes or "
                                        "planned actions, not only the final utterance.")
                    if tool == "temporal" and len(sources) > 1 and COMPARISON.search(query):
                        instruction += (" This compares multiple recordings. Answer for each recording separately, "
                                        "name each supplied filename when its role matters, and cite evidence from "
                                        "each recording.")
                    if targeted_speech:
                        instruction += (" Answer with what speakers actually said that addresses the question. "
                                        "If no passage answers it, return no claims. Do not cite a shared topic "
                                        "to support a statement about gaps in the supplied evidence.")
                        if re.search(r"\b(?:what|which).{0,40}\bhelps?\b|\bhelps? (?:with|to)\b", query, re.I):
                            instruction += (" State the explicit benefit, outcome or purpose clause stated in the "
                                            "evidence, not only how the object "
                                            "is obtained or operated.")
                    if brief_guide:
                        instruction += (" Give a concise guide of at most 100 words. Cover the major topic range "
                                        "without listing incidental details. Prefer topic groups and short claims.")
                    elif compact and not compare_progression:
                        instruction += (" Keep each claim concise, group related details and finish the JSON envelope "
                                        "within the response limit.")
                    if analysis:
                        instruction += (" Give distinct findings in chronological order. Use separate claims for "
                                        "separate activities. Use visual descriptions when relevant, distinguish "
                                        "what can be seen from what was said, and explain gaps in visual coverage. "
                                        "Sampled stills alone cannot establish activity between frames.")
                    if activity_count:
                        instruction += (f" Give up to {activity_count} distinct supported activities, one per claim, "
                                        "and explain the observable or stated progression in each where supported. "
                                        "Spread findings across available phases. Do not count filler acknowledgments, "
                                        "speech fragments or static details as activities. Omit unsupported activities.")
                    if tool in {"speech", "search", "causal"} and re.match(r"\s*why\b",query,re.I):
                        instruction += (" Give the direct stated reason, using the original source wording where useful. "
                                        "The reason may appear in a later 'because', 'so' or 'just in case' clause; "
                                        "include it rather than only the preceding exchange. Exclude downstream "
                                        "steps, logistics, and other motivations outside the question.")
                    if relation_active and relation_diagnostics.get("state") == "context":
                        direction = {"before": "before", "after": "after",
                                     "between": "between"}.get(relation_diagnostics.get("kind"), "near")
                        labels = relation_diagnostics.get("anchor_labels") or []
                        anchor_note = (f" The located anchor interval is {'; '.join(labels)}." if labels else "")
                        instruction += (anchor_note +
                                        " Answer using only the supplied surrounding evidence located " + direction +
                                        " the anchor interval. Prefer the evidence immediately adjacent to the anchor "
                                        "boundary that directly answers the question; also include other directly "
                                        "relevant details in the surrounding evidence as needed, and omit unrelated "
                                        "remarks. Do not state a more precise event boundary than the evidence interval "
                                        "supports, do not claim causation, and do not treat a spoken mention as proof "
                                        "of a visible action.")
                    if compare_regions:
                        instruction += (" Compare the evidence from each requested region independently. "
                                        "Use citations from both regions for a comparison. State the time ranges "
                                        "and distinguish the actual subjects discussed in each.")
                    if tool in {"visual_comparison","cross_comparison"}:
                        instruction += (" Report which requested subject is evidenced in which recording."
                                        " Distinguish indexed descriptions from verified original-frame observations."
                                        " Cite a match only if it establishes the requested actions, objects or relationship "
                                        "together in that recording. Avoid listing loosely related excerpts."
                                        " If one target or one recording lacks support, say which could not be established.")
                    if tool == "visual_comparison":
                        instruction += (" Compare observations for each recording separately. Similar appearance "
                                        "does not establish the same place, person or object.")
                    if tool == "progression":
                        instruction += (" Explain changes from each recording to the next, comparing a cited late or "
                                        "overall state with a cited earlier state in the next recording. Use supplied "
                                        "recording order. Mark continuations and causal links unconfirmed unless the "
                                        "evidence establishes them. Do not just list activities.")
                    if compare_progression:
                        instruction += (" Provide a concise independently cited recap claim for each recording. "
                                        "Then add explicit comparison claims with citations from both sides of each "
                                        "transition. Distinguish changes in activity from an unproved continuation.")
                    if tool == "events":
                        instruction += (" Select distinct notable events, changes or decisions across the scope. "
                                        "Explain what happened and why it matters to the request. A static backdrop "
                                        "or coincident speech does not establish an event or explain an action.")
                        if execution and execution.temporal_context:
                            instruction += (" Organize each selected event into what happened immediately before, "
                                            "during and after it. Use only the supplied indexed intervals and do not "
                                            "claim causation or exact boundaries.")
                    if (full_scope and len(overview_sources) > 1 and
                            re.search(r"\b(?:separately|each recording|both recordings|per recording)\b", query, re.I)):
                        instruction += (" Use one clearly labeled section per recording, then a short progression "
                                        "that distinguishes what was observed from inference.")
                    comparison = project_comparison(query) if tool == "cross_comparison" else None
                    if comparison and comparison[0] in {"causal", "identity"}:
                        instruction += (" Describe each supported subject separately. Distinguish evidence of the "
                                        "subjects from evidence linking them. Shared appearance and temporal order "
                                        "alone do not establish identity or causation. Explicitly state what remains unresolved.")
                    if terminal:
                        instruction += (" Distinguish late events from the absolute ending of a recording. "
                                        "Only state how a recording ends when the citation reaches its final observation.")
                    if tool == "stories":
                        instruction += (f" Select at most {requested_count(query)} distinct anecdotes from across "
                                        "the supplied timeline. Choose one claim per story. Prefer a specific "
                                        "experience with a subject and what happened. Omit generic observations.")
                    if thematic:
                        instruction += (" Select up to three distinct examples by how directly they demonstrate "
                                        "the requested theme. Explain how each relates. Cite the native utterances "
                                        "that establish the behavior or point of view. Skip examples that stop "
                                        "before the relevant point and do not write hooks or clip recommendations.")
                    with stage("prompt_serialization"):
                        prompt = answer_prompt(instruction, packet, navigation, ranking, correction, broad=compact)
                    limit = effective_context_bytes
                    if not compact_packet and len(prompt.encode("utf-8")) > limit:
                        aliases, packet, navigation, knowledge_metrics = knowledge_context(
                            engine.store, sources, [with_phase(row, sources[row["video_id"]]) for row in rows],
                            speech, query, limit, include_summaries=False)
                        omission = context_omission_notice(knowledge_metrics)
                        notice = " ".join(filter(None, (
                            notice, "The context budget limited the targeted evidence.", omission)))
                        prompt = answer_prompt(instruction, packet, navigation, ranking, correction)
                    if not aliases or len(prompt.encode("utf-8")) > limit:
                        notice = " ".join(filter(None, (notice, "No provider packet fit the context budget.")))
                        break
                    prompt_bytes = len(prompt.encode("utf-8"))
                    if observe_retrieval is not None:
                        observe_retrieval("packet", list(aliases.values()))
                    if observe_packet is not None:
                        observe_packet(prompt, packet, aliases, navigation, ranking, answer, selected)
                    candidates = [dict(alias=alias, source_id=row["video_id"], candidate_id=row["id"],
                                       evidence_ids=list(dict.fromkeys(ref["id"] for ref in row["evidence"])))
                                  for alias, row in aliases.items()]
                    previous = {(row["source_id"], row["candidate_id"]): row["evidence_ids"] for row in
                                (synthesis_packets[-1]["candidates"] if synthesis_packets else [])}
                    current = {(row["source_id"], row["candidate_id"]): row["evidence_ids"] for row in candidates}
                    synthesis_packets.append(dict(attempt=step+1, candidates=candidates,
                        response_received=False,
                        added=sorted(current.keys()-previous.keys()), removed=sorted(previous.keys()-current.keys()),
                        evidence_changed=sorted(key for key in current.keys() & previous.keys()
                                                if set(current[key]) != set(previous[key]))))
                    reply = invoke(prompt, DRAFT, output_tokens, "conversation_answer")
                    synthesis_packets[-1]["response_received"] = True
                    if (answer_reserve_seconds and not review_started
                            and budget.remaining() < answer_reserve_seconds):
                        review_state["skipped"] = "answer_left_less_than_reserve"
                        review_state["outcome"] = "skipped_deadline"
                        raise QueryStopped(
                            f"Answer synthesis left {budget.remaining():.3f}s, below the reserved "
                            f"{answer_reserve_seconds:.3f}s needed for claim review.")
                    proposed = (Operation.parse(reply["more"][0], len(sources))
                                if not reply["claims"] and reply["more"] and step == 0 and tool == "search" else None)
                    if (proposed and proposed.tool == "search"
                            and proposed.video in {0, plan[0]["video"]}
                            and normalized_claim(proposed.query) != normalized_claim(plan[0]["query"])):
                        # Expansion can vary search terms only. It inherits the resolved route and scope.
                        collect([plan[0] | {"query": proposed.query}])
                        fresh = playable_rows(engine.store, raw, sources, speech)
                        rows = list({(item["video_id"], item["id"], item["kind"], item["answer"]): item
                                     for item in fresh[-8:] + rows}.values())[:18]
                        answer, selected = local_reply(
                            [row for row in rows if relevant(row, focus_terms) and named_support([row])], ranges, sources)
                        continue
                    with stage("claim_review"):
                        claims, rejected, review_error = review_claims(reply, aliases, packet, invoke, step, ranking,
                                                                       claim_budget=claim_budget, query=query,
                                                                       max_review_bytes=effective_context_bytes,
                                                                       targeted_speech=targeted_speech,
                                                                       allow_review=not review_started)
                    if review_error:
                        review_state["outcome"] = provider_failure(review_error, cancelled, "claim_review")["reason"]
                    elif review_state["attempted"]:
                        review_state["outcome"] = "completed"
                    claim_diagnostics.extend(item | {"draft_attempt": step+1} for item in rejected)
                    if not reply["claims"] and not (full_scope and selected):
                        # An empty draft is an abstention when the model declines to make a claim
                        # from the supplied packet. Give one corrective retry first, then publish
                        # the grounded abstention through the hybrid path rather than treating it
                        # as a citation-validation failure or surfacing an unavailable error.
                        # Full-scope coverage already has grounded local findings; keep its
                        # existing local-fallback behavior when the provider drafts no claims.
                        if not review_error and step == 0 and attempts < 3 and budget.remaining() >= 1:
                            correction = "Return only facts with a valid ID and exact text from that record."
                            if targeted_speech and not scope_limited and use_cloud_speech:
                                anchors = retry_speech_anchors or native_anchors or rows[:4]
                                expanded = playable_rows(engine.store, original_dialogue(
                                    engine.store, sources, anchors, query,
                                    per_passage=5 if semantic_anchors else None), sources, speech)
                                known = {row_identity(row) for row in rows}
                                additions = [row for row in expanded if row_identity(row) not in known]
                                rows = additions[:10] + rows[:14]
                                correction = ("Use actual native passages to answer the question. Omit incomplete "
                                              "clauses and lines that only mention the topic. Cite packet IDs.")
                            continue
                        answer = "The available evidence does not establish an answer to this question."
                        uncertainty, claims, selected = "", [], []
                        mode, provider_abstained = provider_mode, True
                        break
                    if terminal:
                        endings = re.compile(r"\b(?:recording|video|session|clip)\s+(?:then\s+)?"
                                             r"(?:ends?|finishes?|concludes?)\b|\b(?:last|final)\s+(?:frame|shot|screen)\b",re.I)
                        terminal_ids={row["id"] for row in terminal}
                        claims=[claim for claim in claims if not endings.search(claim["text"])
                                or any(aliases[ref]["id"] in terminal_ids for ref in claim["refs"])]
                    if review_error:
                        failures.append(provider_failure(review_error, cancelled, "claim_review"))
                    if tool == "cross_comparison":
                        claims = [claim for claim in claims if claim["type"]!="inference" or
                                  len({aliases[ref]["video_id"] for ref in claim["refs"]})>=2]
                    if tool == "search" and focus_terms:
                        mixed_query = explicit_mixed(topic_query)
                        components = requested_components(topic_query) if mixed_query else None
                        speech_filter_terms = (set(_mixed_terms(components["speech_clause"],
                                                               _MIXED_SPEECH_SCAFFOLD_WORDS))
                                               or set(focus_terms)) if mixed_query else set()
                        visual_filter_terms = (set(_mixed_terms(components["visual_query"],
                                                                _MIXED_VISUAL_SCAFFOLD_WORDS))
                                               if mixed_query else set())
                        supported = []
                        for claim in claims:
                            cited_rows = [aliases[ref] for ref in claim["refs"]]
                            if mixed_query:
                                relevant_row = False
                                for row in cited_rows:
                                    evidence = row.get("evidence", [])
                                    has_speech = any(ref["kind"] == "transcript" for ref in evidence)
                                    has_visual = any(ref["kind"] == "frame" for ref in evidence)
                                    if has_visual and not has_speech:
                                        if (row.get("mixed_role") == "visual" or row.get("co_timed")
                                                or (visual_filter_terms and relevant(row, visual_filter_terms))):
                                            relevant_row = True
                                            break
                                    elif has_speech:
                                        if (row.get("mixed_role") == "speech" or row.get("co_timed")
                                                or relevant(row, speech_filter_terms)
                                                or relevant(row, focus_terms)
                                                or row_identity(row) in followup_anchor_keys):
                                            relevant_row = True
                                            break
                                    elif relevant(row, focus_terms) or row_identity(row) in followup_anchor_keys:
                                        relevant_row = True
                                        break
                                if ((not visual_location or claim["type"] == "fact") and named_support(cited_rows)
                                        and relevant_row):
                                    supported.append(claim)
                                else:
                                    claim_diagnostics.append(dict(reason="off_topic_claim"))
                                continue
                            if (not visual_location or claim["type"] == "fact") and named_support(cited_rows) and any(
                                    relevant(row, focus_terms) or row_identity(row) in followup_anchor_keys
                                    or row.get("co_timed") or row.get("occurrence_verified")
                                    for row in cited_rows):
                                supported.append(claim)
                            else:
                                claim_diagnostics.append(dict(reason="off_topic_claim"))
                        claims = supported
                    if explicit_mixed(topic_query) and claims and rows:
                        def claim_modalities(claim):
                            cited = [aliases[ref] for ref in claim["refs"]]
                            return (any(any(item["kind"] == "transcript" for item in row["evidence"])
                                        for row in cited),
                                    any(any(item["kind"] == "frame" for item in row["evidence"])
                                        for row in cited))
                        covered_speech = any(claim_modalities(claim)[0] for claim in claims)
                        covered_visual = any(claim_modalities(claim)[1] for claim in claims)
                        if not covered_speech or not covered_visual:
                            cited_rows = [aliases[ref] for claim in claims for ref in claim["refs"]]
                            def choose_missing(want_visual):
                                candidates = []
                                for alias, row in aliases.items():
                                    evidence = row.get("evidence", [])
                                    has_speech = any(item["kind"] == "transcript" for item in evidence)
                                    has_visual = any(item["kind"] == "frame" for item in evidence)
                                    if want_visual and not (has_visual and not has_speech):
                                        continue
                                    if not want_visual and not (has_speech and not has_visual):
                                        continue
                                    distances = [max(0, max(row["start"], target["start"])
                                                     - min(row["end"], target["end"]))
                                                 for target in cited_rows]
                                    distance = min(distances) if distances else 0
                                    role = "visual" if want_visual else "speech"
                                    priority = 0 if (row.get("co_timed") or row.get("mixed_role") == role) else 1
                                    candidates.append((priority, distance, row["start"], alias, row))
                                return min(candidates, key=lambda item: item[:4]) if candidates else None
                            if not covered_speech:
                                choice = choose_missing(False)
                                if choice:
                                    _, _, _, alias, row = choice
                                    text = row["answer"].strip()
                                    if text:
                                        claims.append(dict(type="fact", text=text[:800], refs=[alias]))
                                        claim_diagnostics.append(dict(reason="mixed_speech_supplement",
                                                                      state="retained"))
                            if not covered_visual:
                                choice = choose_missing(True)
                                if choice:
                                    _, _, _, alias, row = choice
                                    answer_text = row["answer"].strip()
                                    support = row.get("support_text", "").strip()
                                    if answer_text:
                                        support = re.sub(re.escape(answer_text), " ", support, flags=re.I)
                                    support = " ".join(support.split()).strip(" .;,")
                                    text = " ".join(filter(None, (answer_text, support))).strip()
                                    if text:
                                        claims.append(dict(type="fact", text=text[:800], refs=[alias]))
                                        claim_diagnostics.append(dict(reason="mixed_visual_supplement",
                                                                      state="retained"))
                    if tool in {"speech","search","causal"} and focus_terms and re.match(r"\s*why\b",query,re.I):
                        focus_claims=[claim for claim in claims if focus_terms & salient_words(claim["text"])
                                      and re.search(r"\b(?:because|reasons?|caus\w*|so that|need\w*|require\w*|"
                                                    r"wrong|different|instead|therefore|to (?:avoid|prevent))\b",
                                                    claim["text"],re.I)]
                        if focus_claims:
                            claims = [max(focus_claims, key=lambda claim: len(focus_terms &
                                          salient_words(claim["text"].split(";")[0])))]
                    indexed_stories = []
                    if tool == "stories" and claims:
                        story_claims = {}
                        for claim in claims:
                            anchor = aliases[claim["refs"][0]]
                            identity = row_identity(anchor)
                            story_claims.setdefault(identity, (anchor, claim))
                        # Prefer validated anecdotes, with separately labeled saved candidates when needed.
                        selected_stories = select_stories([
                            row | {"story_score": row["story_score"] + 10}
                            if row_identity(row) in story_claims else row for row in rows],
                            sources, requested_count(query))
                        claims = [story_claims[row_identity(row)][1] for row in selected_stories
                                  if row_identity(row) in story_claims]
                        indexed_stories = [row for row in selected_stories if row_identity(row) not in story_claims]
                    if analysis:
                        supported = [claim for claim in claims if supports_recording_boundary(claim, aliases, sources)]
                        if len(supported) < len(claims):
                            notice = " ".join(filter(None, (notice, "Some recording-boundary claims lacked supporting timestamps.")))
                        claims = supported
                    if activity_count:
                        claims = select_activity_claims(claims, aliases, activity_count)
                    if claims:
                        labels = list(dict.fromkeys(ref for claim in claims for ref in claim["refs"]))
                        grouped = (sources if full_scope and len(sources) > 1 and (analysis or re.search(
                            r"\b(?:separately|each recording|per recording)\b", query, re.I)) else None)
                        if compare_progression:
                            grouped = overview_sources
                        shown = format_claims(claims, aliases, story=full_scope and not brief_guide,
                                              objectives=tool == "relationships",
                                              group_by_source=grouped, progression_sections=compare_progression,
                                              timeline=(analysis or bool(TIMESTAMP_REQUEST.search(query)))
                                              and not compare_progression,
                                              source_name=Path(next(iter(sources.values()))["path"]).name
                                              if len(sources) == 1 else None)
                        refs = [aliases[ref] | {"label": ref[1:]} for ref in labels]
                        covered = {(row["video_id"], row.get("phase")) for row in refs}
                        if compare_progression:
                            progression_complete = overview_comparison_covered(claims, aliases, overview_sources)
                            if progression_complete:
                                answer, selected = shown, refs
                            else:
                                answer += "\n\n## Additional grounded findings\n\n" + shown
                                used = {row_identity(row) for row in refs}
                                selected = refs + [row for row in selected if row_identity(row) not in used]
                        elif full_scope and not brief_guide and not required_coverage <= covered:
                            answer += "\n\n## Additional grounded findings\n\n" + shown
                            existing = {(row["video_id"], row["id"], row["start"]) for row in refs}
                            selected = refs + [row for row in selected
                                               if (row["video_id"], row["id"], row["start"]) not in existing]
                            notice = " ".join(filter(None, (notice, "Saved timeline evidence supplements the generated findings.")))
                        else:
                            answer, selected = shown, refs
                        if indexed_stories:
                            answer += "\n\n## Other indexed story candidates\n\n" + "\n\n".join(
                                row["answer"] for row in indexed_stories)
                            selected += indexed_stories
                        if full_scope and not brief_guide and not compare_progression:
                            closing = missing_closing_evidence(full_rows, refs)
                            if closing:
                                closing_text = []
                                for row in closing:
                                    prefix = Path(sources[row["video_id"]]["path"]).name + " · " if len(sources) > 1 else ""
                                    closing_text.append(prefix + row["answer"])
                                answer += "\n\n## Saved closing evidence\n\n" + "\n\n".join(closing_text)
                                existing = {row_identity(row) for row in selected}
                                selected = selected + [row for row in closing if row_identity(row) not in existing]
                                notice = " ".join(filter(None, (notice, "Saved closing evidence fills a gap in the generated answer.")))
                        # Provider uncertainty is free prose, so it cannot introduce an unreviewed claim.
                        uncertainty, mode = "", provider_mode
                        if any(item["reason"] in {"review_missing", "review_unavailable", "review_pass_used", "duplicate_review",
                                                 "review_budget_unreviewed"}
                               for item in rejected):
                            notice = " ".join(filter(None, (notice, "Some generated claims could not be verified.")))
                        elif any(item.get("state") != "retained" for item in rejected) and not notice:
                            notice = "Some generated claims were excluded. See claim diagnostics for the reasons."
                        break
                    failure = dict(phase="synthesis", reason="citation_validation",
                                   detail=("The draft returned no claims." if not reply["claims"]
                                           else "No generated claim satisfied evidence and review requirements."),
                                   draft_attempt=step+1)
                    failures.append(failure)
                    # A second draft may use the one review pass if the first did not need it.
                    if not review_error and step == 0 and attempts < 3 and budget.remaining() >= 1:
                        correction = "Return only facts with a valid ID and exact text from that record."
                        if targeted_speech and not scope_limited and use_cloud_speech:
                            anchors = retry_speech_anchors or native_anchors or rows[:4]
                            expanded = playable_rows(engine.store, original_dialogue(
                                engine.store, sources, anchors, query,
                                per_passage=5 if semantic_anchors else None), sources, speech)
                            known = {row_identity(row) for row in rows}
                            additions = [row for row in expanded if row_identity(row) not in known]
                            rows = additions[:10] + rows[:14]
                            correction = ("Use actual native passages to answer the question. Omit incomplete "
                                          "clauses and lines that only mention the topic. Cite packet IDs.")
                        continue
                    notice = f"{provider_name} fallback (citation_validation)."
                    break
                except (ModelError, ConfigurationError, QueryStopped) as error:
                    failure = provider_failure(error, cancelled, "synthesis")
                    failures.append(failure)
                    if (step == 0 and failure["reason"] in {"malformed_output", "output_limit"}
                            and budget.remaining() >= 1):
                        if failure["reason"] == "output_limit" and compare_progression:
                            compact_packet = knowledge_context(engine.store, overview_sources, primary, use_cloud_speech,
                                query, digest_limit, include_summaries=False, overview_digest=True)
                            knowledge_metrics = compact_packet[3]
                            omission = context_omission_notice(knowledge_metrics)
                            if omission:
                                notice = " ".join(filter(None, (notice, omission)))
                            claim_budget = min(claim_budget, 2*len(overview_sources))
                            output_tokens = min(3200, output_tokens+500)
                            correction = ("Use one short recap per recording and one short cited comparison per "
                                          "transition. Keep all requested sections and finish the JSON envelope.")
                        else:
                            correction = "Return exact, cited extracts in the requested JSON envelope."
                        continue
                    notice = f"{provider_name} fallback (" + failure["reason"] + ")."
                    break
        if ranking:
            from .editorial_concepts import (concept_rows, cut_identity, distinct_editorial, duration_batches,
                                             editorial_count_notice, final_clips, review_counts)

            requested = ranking["requested"]
            from .project_discovery import diversify_discovery_rows
            if clip_spec is None:
                rows = diversify_discovery_rows(rows, {sid: source["duration"] for sid, source in sources.items()}, query)
            preparation_limit = min(12, 3*requested + 2) if clip_spec is None else min(8, 2*requested + 2)
            prepared = editorial_selection(rows, preparation_limit, engine.store)
            if clip_spec is not None:
                prepared = [row for row in prepared if (cut := row.get("recommended_clip"))
                            and cut["video_id"] in sources and clip_spec.accepts(
                                cut["start"],cut["end"],sources[cut["video_id"]]["duration"])]
            # Duration windows are already non-overlapping. Do not discard whole
            # discussions based on similarity of just their three anchor excerpts.
            # Compare the reviewed concepts instead.
            eligible = []
            for row in prepared:
                if clip_spec is not None or distinct_editorial(row, eligible):
                    eligible.append(row)
            visual_editorial = clip_spec is None and (CLIP_ENDINGS.search(query) or
                            re.search(r"\b(?:visual(?:ly)?|visible|scenes?)\b", query, re.I))
            concepts, rejected = [], []
            frame_rejections = set()
            if available and eligible and budget.remaining() and not cancelled.is_set():
                try:
                    if visual_editorial:
                        from .reaction_verification import verify_editorial_frames

                        # Continue into a second bounded wave if earlier cuts were rejected.
                        for offset in range(0, min(len(eligible), 8), 4):
                            if len(concepts) >= requested or budget.remaining() < 8:
                                break
                            before = len(profile.calls)
                            try:
                                verified = verify_editorial_frames(
                                    engine.store, engine.reasoner, sources, eligible[offset:offset+4], query, budget,
                                    observe_rejected=lambda row: frame_rejections.add(cut_identity(row)))
                            finally:
                                attempts += sum(call["kind"] == "editorial_visual_verification"
                                                for call in profile.calls[before:])
                            ideas, skipped = concept_rows(engine.store, verified, query,
                                                         requested-len(concepts), False, invoke,
                                                         repair_review=repair_editorial_review)
                            rejected.extend(skipped)
                            concepts.extend(ideas)
                    elif clip_spec is not None:
                        # Review several full packets in two model calls where they fit.
                        # Never truncate a cut or mix references between cut IDs.
                        for batch, packet in duration_batches(engine.store, eligible[:8], use_cloud_speech,
                                                              effective_context_bytes):
                            if len(concepts) >= requested or budget.remaining() <= 1:
                                break
                            ideas, skipped = concept_rows(engine.store, batch, query, requested-len(concepts),
                                use_cloud_speech, invoke, context_bytes=effective_context_bytes,
                                packet=packet, repair_review=repair_editorial_review)
                            rejected.extend(skipped)
                            concepts.extend(ideas)
                    else:
                        for offset in range(0, min(len(eligible), 12), 6):
                            if len(concepts) >= requested or budget.remaining() < 4:
                                break
                            ideas, skipped = concept_rows(engine.store, eligible[offset:offset+6], query,
                                                          requested-len(concepts), use_cloud_speech, invoke,
                                                          repair_review=repair_editorial_review)
                            rejected.extend(skipped)
                            concepts.extend(ideas)
                except (ModelError, ConfigurationError, QueryStopped, OSError, ValueError) as error:
                    failures.append(provider_failure(error,cancelled,"editorial_review"))
            claim_diagnostics.extend(rejected)
            denied = frame_rejections | {item["cut"] for item in rejected if item.get("state") != "unreviewed"}
            selected, _, editorial_complete = final_clips(
                concepts, sources, requested, rejected=denied,
                execution=execution, spec=clip_spec,
                bounds=(lambda source: execution_bounds(execution, source, focus)) if execution else None)
            editorial_review = review_counts(eligible, concepts, denied, selected)
            if selected:
                mode = provider_mode
                if clip_spec is not None:
                    notice = "Duration and scope checked; editorial concepts reviewed against indexed speech. Audiovisual continuity still requires playback review."
            else:
                answer = "The available evidence does not establish a reviewed cut that meets this request."
            if selected:
                parts = []
                for row in selected:
                    text = "## " + (row.get("title") or "Indexed moment") + "\n\n" + row["answer"]
                    if row.get("hook"):
                        label = "Suggested hook (written)" if row.get("hook_kind") == "editorial_copy" else "Indexed excerpt"
                        text += "\n\n" + label + " · " + row["hook"]
                    if row.get("why"):
                        text += "\n\nWhy it works · " + row["why"]
                    if row.get("payoff"):
                        text += "\n\nPayoff · " + row["payoff"]
                    if row.get("angle"):
                        text += "\n\nSuggested angle · " + row["angle"]
                    parts.append(text)
                answer = "\n\n".join(parts)
            count_notice = editorial_count_notice(requested, len(selected), reviewed=True)
            if count_notice:
                notice = " ".join(filter(None, (notice, count_notice)))
                answer = count_notice + "\n\n" + answer
            ranking = ranking | {"returned": len(selected)}
        cited = selected + ([aliases[ref] for claim in claims for ref in claim["refs"]] if claims else [])
        progress("validation")
        if saved_clock_frames:
            # Query frames were committed without index flags after the initial read snapshot.
            snapshot = stack.enter_context(engine.store.connect())
            snapshot.execute("BEGIN")
            if scope_snapshot(snapshot, project, ids) != starting_scope:
                from .conversations import TurnChanged
                raise TurnChanged("The selected recording scope changed while inspecting the timestamp.")
        validate = check_result(cited, list(overview_sources) if full_scope else [],
                                attempts > 0 or mode == provider_mode, focus)
        if ranking:
            ranking = ranking | {"selected_distribution": distribution(
                selected, {sid: source["duration"] for sid, source in sources.items()})}
        outcome = "clarification_required" if tool == "clarify" else None
        if provider_abstained:
            outcome = "insufficient_evidence"
        if relation_outcome is not None:
            outcome = relation_outcome
        if relation_notice and relation_notice not in (notice or ""):
            notice = " ".join(filter(None, (notice, relation_notice)))
        if project_search_diagnostics.get("incomplete"):
            coverage_notice = project_search_diagnostics.get("notice")
            if coverage_notice and coverage_notice not in (notice or ""):
                notice = " ".join(filter(None, (notice, coverage_notice)))
            if outcome is None:
                outcome = "partial"
        cited_sources = {row["video_id"] for row in selected or []}
        if (len(sources) > 1 and cited_sources and tool in {"speech", "search", "occurrences", "relationships"}
                and re.search(r"\b(?:both|each|all|every|across|either)\b", query, re.I)):
            uncited = [Path(source["path"]).name for sid, source in sources.items() if sid not in cited_sources]
            if uncited:
                notice = " ".join(filter(None, (notice, "No matching evidence was found in " + ", ".join(uncited) + ".")))
        unindexed_speech = [Path(source["path"]).name for source in sources.values()
                            if source.get("audio_status") == "disabled"]
        if speech_requested and unindexed_speech:
            speech_notice = ("Speech was not indexed for " + ", ".join(unindexed_speech) + " because no local speech "
                             "model is configured, so spoken content there was not searched.")
            notice = " ".join(filter(None, (notice, speech_notice)))
        scope_coverage = None
        if full_scope and mode == "local" and any(row.get("overview_basis") for row in selected):
            outcome = "partial"
        if full_scope and (whole_requested or activity_count):
            grounded = [aliases[ref] for claim in claims for ref in claim["refs"]] if claims else selected
            missing_phases = []
            coverage = {}
            for sid, source in overview_sources.items():
                present = {row.get("phase") for row in grounded
                           if row["video_id"] == sid and row.get("overview_basis") != "frame"}
                offered = {row.get("phase") for row in full_rows
                           if row["video_id"] == sid and row.get("overview_basis") != "frame"}
                coverage[sid] = {"retrieved_phases": [phase for phase in PHASES if phase in offered],
                                 "cited_phases": [phase for phase in PHASES if phase in present]}
                if gaps := [phase.lower() for phase in PHASES if phase not in present]:
                    prefix = Path(source["path"]).name + " " if len(overview_sources) > 1 else ""
                    missing_phases.append(prefix + ", ".join(gaps))
            scope_coverage = {"reach": "whole_scope", "sources": coverage, "requested_activity_count": activity_count,
                              "supported_activity_count": len(claims) if activity_count else None}
            limitations = []
            if activity_count and len(claims) < activity_count:
                limitations.append(f"The evidence supports {len(claims)} of the {activity_count} requested activity findings."
                                   if claims else f"The indexed context does not establish {activity_count} distinct activities.")
            if missing_phases:
                limitations.append("Substantive citations are missing for the " + " and ".join(missing_phases) + ".")
            if limitations:
                notice = " ".join(filter(None, (notice, *limitations)))
                outcome = "partial" if selected else "insufficient_evidence"
                answer = " ".join(limitations) + "\n\n" + answer
        if compare_progression and selected and not progression_complete:
            outcome = "partial"
        if selected and (tool == "occurrences" and (not execution.count or occurrences_found < execution.count) or
                         tool == "sequence" and {row["sequence_phase"] for row in selected} != {"Before", "During", "After"}
                         or tool == "episode_plan" and not editorial_complete
                         or tool == "events" and (mode != provider_mode or events_found < desired
                            or execution.temporal_context and any(
                                {row["sequence_phase"] for row in selected if row["event_index"] == index}
                                != {"Before", "During", "After"} for index in range(1, events_found+1)))):
            outcome = "partial"
        if targeted_speech and mode == "local" and any(item["phase"] == "synthesis" for item in failures):
            if any(item["reason"] == "non_answer" for item in claim_diagnostics):
                selected = []
                answer = "The retrieved passages did not establish an answer to this question."
                outcome = "insufficient_evidence"
            elif selected:
                answer = "Partial indexed context. The available excerpts did not establish a complete answer.\n\n" + answer
                outcome = "partial"
        elif targeted_speech and mode == provider_mode and selected and synthesis_packets:
            published_attempt = synthesis_packets[-1]["attempt"]
            if any(item["reason"] == "non_answer" and item.get("draft_attempt") == published_attempt
                   for item in claim_diagnostics):
                outcome = "partial"
        if ranking and selected and not editorial_complete:
            outcome = "partial"
        if clock_visual and selected and all(row["kind"] != "sampled_frame_observation" for row in selected):
            outcome = "partial"
        if tool == "occurrences" and not selected:
            outcome = "insufficient_evidence"
        if precise_clock and tool != "clarify" and clock_incomplete:
            outcome = "partial" if selected else "insufficient_evidence"
        if selected and (all(row["kind"] == "screen_text" for row in selected) or
                         tool == "visual_comparison" and any(row["kind"] == "screen_text" for row in selected)):
            outcome = "partial"
        if tool == "reactions" and selected and all(row["kind"] != "verified_event" for row in selected):
            outcome = "partial"
        if compare_regions and selected:
            if not all(any(row["video_id"] == bounds["video_id"] and
                           bounds["start"] <= row["start"] < row["end"] <= bounds["end"]
                           for row in selected) for bounds in ranges):
                outcome = "partial"
                notice = " ".join(filter(None, (notice, "The cited evidence covers only part of the requested comparison.")))
        compared_targets = {item.get("comparison_target") for item in selected}
        missing_targets = tool == "visual_comparison" and selected and any(
            target not in compared_targets for target in plan[0]["targets"])
        selection_state = typed_plan.sufficiency(selected, limited=not budget.remaining())
        if ranking and len(selected) < ranking["requested"]:
            selection_state = "budget_exhausted" if not budget.remaining() else "insufficient"
        if missing_targets or comparison_missing(query, sources, selected) or (
                tool=="cross_comparison" and selected and selection_state=="insufficient"):

            outcome = "partial"
            limitation = "The available evidence does not cover all sides of the comparison."
            notice = " ".join(filter(None, (notice, limitation)))
            answer = limitation + "\n\n" + answer
        payment_failures = [failure for failure in failures if failure["reason"] == "http_402"
                            or "HTTP 402" in failure.get("detail", "")]
        for failure in payment_failures:
            failure.update(reason="http_402", status=402)
        if payment_failures:
            if not selected and outcome is None:
                answer = f"{provider_name} is unavailable because the provider reports insufficient account balance. The local index did not resolve this question."
                outcome = "temporarily_unavailable"
            notice = " ".join(filter(None, (notice, f"{provider_name} account balance is unavailable for inference.")))
        if full_scope and whole_requested:
            ranges = [dict(video_id=sid, start=0, end=source["duration"]) for sid, source in overview_sources.items()]
        if tool == "search" and selected and explicit_mixed(topic_query):
            selected_has_visual = any(any(ref.get("kind") == "frame" for ref in row.get("evidence", []))
                                      for row in selected)
            if not selected_has_visual:
                if "visual part" not in (notice or ""):
                    notice = " ".join(filter(None, (notice, "No visual evidence was cited near the matched speech, "
                                                            "so the visual part of the question cannot be answered from "
                                                            "the cited evidence.")))
                if outcome is None:
                    outcome = "partial"
        if outcome is None and not selected and not claims:
            outcome = "insufficient_evidence"
        synthesis_failure_reason = next(
            (item.get("reason") for item in failures
             if item.get("phase") == "synthesis" and item.get("reason") in {"deadline", "citation_validation"}),
            None)
        if synthesis_failure_reason and mode == "local":
            if selected:
                outcome = "partial"
                notice = " ".join(filter(None, (notice,
                    f"Local fallback ({synthesis_failure_reason}): showing the grounded local answer as a partial result.")))
            else:
                outcome = "insufficient_evidence"
                answer = (f"Hybrid synthesis did not complete ({synthesis_failure_reason}) and no grounded local "
                          "answer was available for this question.")
                notice = " ".join(filter(None, (notice,
                    f"Local fallback ({synthesis_failure_reason}): no grounded local answer was available.")))
        call_diagnostics = []
        for call in profile.calls:
            usage = call.get("usage") if isinstance(call.get("usage"), dict) else {}
            output_tokens_value = usage.get("completion_tokens")
            input_tokens_value = usage.get("prompt_tokens")
            call_diagnostics.append({
                "kind": call.get("kind"),
                "elapsed_ms": call.get("wall_ms"),
                "output_tokens": output_tokens_value if type(output_tokens_value) is int else None,
                "input_tokens": input_tokens_value if type(input_tokens_value) is int else None,
                "finish_reason": call.get("finish"),
            })
        failure_last = failures[-1] if failures else None
        metrics = profile.metrics()
        stage_diagnostics = dict(stage_state.get("budgets") or {})
        diagnostics = {
            "route": route_name,
            "route_family": "heavy_synthesis" if heavy_route else route_name,
            "tool": tool,
            "packet_bytes": (knowledge_metrics or {}).get("bytes") if isinstance(knowledge_metrics, dict) else None,
            "context_bytes": (knowledge_metrics or {}).get("bytes") if isinstance(knowledge_metrics, dict) else None,
            "prompt_bytes": prompt_bytes,
            "claim_limit": claim_budget,
            "token_limit": output_tokens,
            "model_calls": call_diagnostics,
            "review": dict(review_state),
            "failure_phase": failure_last.get("phase") if failure_last else None,
            "failure_reason": failure_last.get("reason") if failure_last else None,
            "stages_ms": metrics.get("stages_ms", {}),
            "heavy_synthesis": heavy_meta,
            "context_budget": context_budget_meta,
            "budget": {
                "query_seconds": budget_seconds,
                "longer_budget": bool(longer_budget),
                "reserve_seconds": round(answer_reserve_seconds, 3) if answer_reserve_seconds else None,
                "answer_remaining_seconds": (round(answer_remaining_seconds, 3)
                                             if answer_remaining_seconds is not None else None),
                "remaining_seconds": round(budget.remaining(), 3),
                "review_skipped": review_state.get("skipped"),
                "stages": stage_diagnostics,
                "phases_ms": metrics.get("stages_ms", {}),
            },
        }
        result = dict(query=query, answer=answer, findings=selected, ranges=ranges, uncertainty=uncertainty,
                      mode=mode, notice=notice, cached=False, tools=used_tools, attempts=attempts,
                      failures=failures, claim_diagnostics=claim_diagnostics, claims=[] if ranking else claims, ranking=ranking,
                      knowledge_context=knowledge_metrics, visual_investigation=visual_investigation, outcome=outcome,
                      editorial_review=editorial_review, diagnostics=diagnostics,
                      heavy_synthesis=heavy_meta,
                      evidence_plan=dict(tasks=[op.tool for op in typed_plan.operations],channels=typed_plan.channels,
                                         modalities=typed_plan.modalities,verification=typed_plan.verification,
                                         sufficiency=selection_state,
                                         **({"scope_coverage": scope_coverage} if scope_coverage else {}),
                                         **({"execution": dict(objective=execution.objective, tool=tool, origin=execution.origin,
                                                               source_ids=list(execution.source_ids), reach=execution.reach,
                                                               required=list(execution.required), excluded=list(execution.excluded),
                                                               channels=list(execution.channels), count=execution.count,
                                                               count_min=execution.count_min, count_max=execution.count_max,
                                                               timing=execution.timing, distinct=execution.distinct,
                                                               chronological=execution.chronological,
                                                               non_overlap=execution.non_overlap,
                                                               disposition=execution.disposition)} if execution else {}),
                                         **({"clip_duration":clip_spec.public()} if clip_spec else {})),
                      execution=answer_execution(engine.settings, cloud_requested, mode, profile.calls, failures, store=engine.store),
                      reaction_verification=reaction_trace, synthesis_packets=synthesis_packets,
                      event_candidate_batches=event_candidate_batches,
                      provider_usage=metrics, elapsed_seconds=round(perf_counter()-started, 3))
        if tool == "occurrences" and outcome == "insufficient_evidence" and occurrence_inspection["shortlisted"] == 0 and not failures:
            result["completed_empty_visual_search"] = True
        if (persist and selected and outcome is None and not failures and not cancelled.is_set()
                and budget.remaining() and (not available or mode == provider_mode)):
            with engine.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                validate(db)
                db.execute("INSERT OR REPLACE INTO conversational_cache(project,key,body) VALUES (?,?,?)",
                           (project, cache_key, encode(result)))
                db.execute("""DELETE FROM conversational_cache WHERE project=? AND key NOT IN
                              (SELECT key FROM conversational_cache WHERE project=? ORDER BY rowid DESC LIMIT 128)""",
                           (project, project))
        if evaluation_trace is not None:
            result["evaluation_trace"] = evaluation_trace
        return result
