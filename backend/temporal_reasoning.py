"""Anchor-based temporal event reasoning over the shared saved index.

The module locates a described anchor event through shared retrieval, keeps only
evidence that matches the described event in the allowed modality, and then
reads surrounding evidence through ``temporal_records``. It does not invent an
event timestamp and it never treats a spoken mention as proof of a visible
event.
"""
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import re

from .config import US
from .conversation_context import SPEECH_ONLY_ANALYSIS, overview_time
from .conversation_relevance import COUNT_WORDS, FILLER
from .evidence import evidence_record
from .intent import visual_only
from .retrieval import STOP_WORDS, tokens


DEFAULT_WINDOW = 30 * US
SPEECH_WINDOW = 60 * US
CLUSTER_GAP = 2 * US
DURATION_NUMBERS = dict(COUNT_WORDS) | {"a": 1, "an": 1, "few": 3, "couple": 2, "thirty": 30}
# Require a real separator before spelled-out units: otherwise phrases such as
# "as needed" satisfy a bare "a" + "s" and become a one-second window.
WINDOW_DURATION = re.compile(
    r"\b(?P<count>\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|fifteen|twenty|thirty|few|couple)"
    r"(?:\s*-\s*|\s+)(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?)\b"
    r"|\b(?P<compact>\d+(?:\.\d+)?)\s*(?P<short>[smh])\b",
    re.I,
)

REQUEST_CUE = re.compile(
    r"\b(?:what|which|who|whom|whose|how|where|when|did|do|does|was|were|is|are|can|could|would|should|"
    r"will|show|tell|describe|list|find|locate|explain|summari[sz]e|give)\b",
    re.I,
)
CONTEXT_CUE = re.compile(
    r"^\s*(?:what|which|how|where|who|show|tell|describe|list|find|locate|explain|summari[sz]e|give)\b"
    r"|\b(?:what|which)\b.{0,80}\b(?:happen\w*|occur\w*|come\w*|go(?:es|ing)?\s+on|did|do|does|was|were|"
    r"is|are|can|could|would|should|will|had|have|has)\b",
    re.I,
)
COMPARISON_CUE = re.compile(
    r"\b(?:difference|differences|compare|contrast|relationship|relation|link|connection|"
    r"similarit\w*|distinction|versus|vs)\b",
    re.I,
)
RELATION_MARKER = re.compile(
    r"\b(?:(?:right|just|immediately|directly|shortly|soon)\s+)?"
    r"(?P<relation>before|after|prior\s+to|following)\b",
    re.I,
)
BETWEEN_MARKER = re.compile(r"\bbetween\b", re.I)
TIME_ANCHOR = re.compile(
    r"\b\d{1,2}:\d{2}(?::\d{2})?\b|"
    r"\b\d+(?:\.\d+)?\s*(?:s|secs?|seconds?|mins?|minutes?|hrs?|hours?)\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|"
    r"few|couple)\s+(?:seconds?|minutes?|hours?)\b",
    re.I,
)
REFERENCE_PHRASES = frozenset({
    "that", "this", "it", "them", "those", "these", "that moment", "this moment",
    "that event", "this event", "that part", "this part", "that scene", "this scene",
    "that passage", "this passage", "the previous moment", "the earlier moment",
    "the cited moment", "the previous event", "the earlier event", "the prior moment",
})

SPEECH_ANCHOR = re.compile(
    r"\b(?:say|says|said|saying|tell|tells|told|telling|speak|speaks|spoke|spoken|speaking|"
    r"mention|mentions|mentioned|mentioning|discuss|discusses|discussed|discussing|"
    r"talk|talks|talked|talking|ask|asks|asked|asking|warn|warns|warned|warning|"
    r"announce|announces|announced|announcing|announcement|explain|explains|explained|explaining|"
    r"propose|proposes|proposed|proposing|suggest|suggests|suggested|suggesting|"
    r"describe|describes|described|describing|"
    r"call|calls|called|calling|shout|shouts|shouted|shouting|"
    r"state|states|stated|stating|claim|claims|claimed|claiming|"
    r"reply|replied|replies|replying|answer|answers|answered|answering|"
    r"question|statement|phrase|quote|words?|conversation|discussion|exchange|"
    r"comments?|commented|commenting|remarks?|remarked|jokes?|joked|joking|naming|named|"
    r"stor(?:y|ies)|advice|complain\w*|admit\w*|admission|argu\w*|"
    r"(?:came|comes|come|coming)\s+up|(?:brought|brings?|bringing)\s+up)\b",
    re.I,
)
SPEECH_REQUEST = re.compile(
    r"\b(?:say|says|said|saying|tell|tells|told|telling|speak|speaks|spoke|spoken|speaking|"
    r"mention|mentions|mentioned|mentioning|discuss|discusses|discussed|discussing|"
    r"talk|talks|talked|talking|warn|warns|warned|explain|explains|explained|"
    r"ask|asks|asked|reply|replied|answer|answered|quote|utterance|statement)\b",
    re.I,
)
VISUAL_REQUEST = re.compile(
    r"\b(?:visible|visibly|on.screen|see|saw|seen|appearance|looks?\s+like|"
    r"looked\s+like|shown|appears?|appeared|frames?|scenes?|visual(?:ly)?|setting|surroundings|"
    r"what\s+place|where\s+(?:are|were|is|was)\s+(?:they|we|he|she|it|the\s+\w+)|"
    r"what\s+(?:is|was)\s+(?:happening\s+)?on.screen)\b",
    re.I,
)
INSTRUCTION_CUE = re.compile(
    r"\b(?:(?:use|using)\s+(?:only\s+)?(?:the\s+)?(?:visual|video|transcript|speech|audio)\b|"
    r"(?:do not|don't)\s+(?:use|include|rely on)\b|"
    r"without\s+(?:the\s+)?(?:audio|speech|transcripts?)\b|"
    r"(?:visual|audio|speech|transcript)\s+evidence\s+only\b)",
    re.I,
)

PRONOUNS_AND_AUX = set(
    "i me my mine myself we us our ours ourselves you your yours yourself yourselves "
    "he him his himself she her hers herself it its itself they them their theirs "
    "themselves who whom whose what which this that these those there here "
    "am is are was were be been being has have had having do does did doing "
    "can could may might must shall should will would "
    "and or but if then than so also too very more most much many some any all each every "
    "other another such own same just right immediately directly shortly soon later earlier "
    "before after between prior following during about around over under into onto from to "
    "of in on at by for with without within across through up down out off back again still yet "
    "ever never one ones thing things someone somebody anyone anybody everyone "
    "happening happened happens happen occurring occurred occurs occur event events "
    "moment moments time times part parts way ways".split()
)
SPEECH_ACT_TERMS = set(
    "say says said saying tell tells told telling speak speaks spoke spoken speaking "
    "mention mentions mentioned mentioning discuss discusses discussed discussing talk talks talked talking "
    "ask asks asked asking warn warns warned warning announce announces announced announcing announcement "
    "explain explains explained explaining propose proposes proposed proposing suggest suggests suggested suggesting "
    "describe describes described describing call calls called calling shout shouts shouted shouting "
    "state states stated stating claim claims claimed claiming reply replied replies replying answer answers answered "
    "answering question questions statement statements phrase phrases quote quotes word words conversation "
    "conversations discussion discussions exchange exchanges comment comments commented commenting remark "
    "remarks remarked joke jokes joked joking naming named topic story stories advice".split()
)
ACTOR_TERMS = {"someone", "somebody", "anyone", "anybody", "everyone", "player", "players", "speaker",
               "speakers", "person", "people", "actor", "actors", "participant", "participants"}
NEGATION_TERMS = {"not", "no", "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won", "couldn",
                  "shouldn", "wouldn"}
STOP_TERMS = STOP_WORDS | FILLER | PRONOUNS_AND_AUX | SPEECH_ACT_TERMS | ACTOR_TERMS | NEGATION_TERMS


@dataclass(frozen=True)
class AnchorRelation:
    kind: str
    anchors: tuple[str, ...]
    described: bool
    main: str = ""
    window: int | None = None


def explicit_window(query):
    """Read an explicit span such as 'two minutes' from relation text."""
    match = WINDOW_DURATION.search(query or "")
    if match is None:
        return None
    raw = (match["count"] or match["compact"]).casefold()
    count = float(raw) if raw.replace(".", "", 1).isdigit() else DURATION_NUMBERS.get(raw)
    if not count or count <= 0:
        return None
    unit = (match["unit"] or match["short"]).casefold()
    scale = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
    duration = round(count * scale * US)
    return duration if duration > 0 else None


IRREGULAR = {"came": "come", "got": "get", "went": "go", "saw": "see", "seen": "see", "found": "find",
             "made": "make", "took": "take", "taken": "take", "said": "say", "gave": "give", "given": "give",
             "ran": "run", "built": "build", "bought": "buy", "brought": "bring", "caught": "catch", "fell": "fall",
             "left": "leave", "lost": "lose", "won": "win", "began": "begin", "begun": "begin", "broke": "break",
             "ate": "eat", "drove": "drive", "flew": "fly", "threw": "throw", "wore": "wear", "worn": "wear"}
TOPIC_RAISED = re.compile(r"\b(?:came|comes|come|coming|brought|brings?|bringing)\s+up\b", re.I)
NEGATION = re.compile(r"\b(?:not|never|no|nothing|nobody|none|cannot|\w+n't|without)\b", re.I)


def stem_token(word):
    """Small conservative stemmer for matching anchor descriptions."""
    word = IRREGULAR.get(word.casefold(), word.casefold())
    suffix = ""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("ied"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("ing"):
        word, suffix = word[:-3], "ing"
    elif len(word) > 4 and word.endswith("ed"):
        word, suffix = word[:-2], "ed"
    elif len(word) > 4 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if suffix and len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def content_terms(text):
    """Return normalized content stems without question and relation filler."""
    terms = set()
    text = TOPIC_RAISED.sub(" ", text or "")
    for token in [part for raw in tokens(text) for part in re.findall(r"[a-z]+|\d+", raw)]:
        if token.isdigit() or token in STOP_TERMS:
            continue
        stemmed = stem_token(token)
        if not stemmed or stemmed in STOP_TERMS:
            continue
        terms.add(stemmed)
    return terms


def observation_fields(db, sid, row_id):
    if not row_id:
        return ""
    found = db.execute("SELECT body FROM observation WHERE source=? AND id=?", (sid, row_id)).fetchone()
    if found is None:
        return ""
    try:
        body = json.loads(found[0])
    except (TypeError, ValueError):
        return ""
    parts = []
    for field in ("environment", "progression", "activities", "events", "state_changes", "visible_entities"):
        value = body.get(field)
        parts.extend(value if isinstance(value, list) else [value] if isinstance(value, str) else [])
    return " ".join(str(part) for part in parts)


def anchor_is_speech(text):
    return bool(SPEECH_ANCHOR.search(text or ""))


def _coordinated_modality_request(query):
    speech = list(SPEECH_REQUEST.finditer(query))
    visual = list(VISUAL_REQUEST.finditer(query))
    for left in speech:
        for right in visual:
            first, second = sorted((left, right), key=lambda match: match.start())
            between = query[first.end():second.start()]
            if re.search(r"\b(?:and|or|both|plus|also)\b|\bas well as\b|,\s*(?:what|where|which|who|how)\b",
                         between, re.I):
                return True
    return False


_COMPONENT_SPEECH_CUE = re.compile(
    r"\b(?:say|says|said|saying|tell|tells|told|telling|speak|speaks|spoke|spoken|speaking|"
    r"mention|mentions|mentioned|mentioning|discuss|discusses|discussed|discussing|"
    r"talk|talks|talked|talking|warn|warns|warned|ask|asks|asked|"
    r"reply|replied|answer|answered|quote|utterance|statement|list|lists|listed|"
    r"recount|recounts|recalled|recall|shout|shouts|shouted|call|calls|called)\b"
    r"|\bwhat\s+(?:are|were)\s+(?:they|we)\s+(?:looking|searching)\s+for\b",
    re.I,
)
_COMPONENT_VISUAL_CUE = re.compile(r"""\b(?:
    visible|visibly|visually|visual|
    shown|
    see|sees|saw|seen|seeing|appearance|surroundings|
    appears?|appeared|appearing|
    on[\s-]?screen|
    looks?\s+like|looked\s+like|
    what(?:'s|\s+is|\s+are|\s+was|\s+were)\s+(?:on|in)\s+(?:the\s+)?(?:screen|table|inventory|crafting\s+screen|frame|shot|scene|room|background|area)\b|
    what(?:\s+does|\s+do|\s+did|'s)\s+(?:the\s+|this\s+|that\s+|it\s+|everything\s+)?(?:screen|shot|scene|clip|view|place|room|area|setting|environment|inventory|crafting\s+screen|video|it|everything)?\s*(?:show|shows|display|displays|contain|contains|look\s+like|looks\s+like)\b|
    what(?:\s+is|\s+was|'s)\s+(?:visible|shown|displayed|happening|going\s+on|appearing)\b|
    what\s+(?:is|was|are|were)\s+(?:happening\s+)?(?:on\s+screen|visible|shown)\b|
    what\s+(?:kind|type)\s+of\s+(?:place|room|setting|environment|location|scene|area)\b|
    what\s+place\b|
    where\s+(?:are|were|is|was)\s+(?:they|we|he|she|i)\b|
    what\s+(?:are|were)\s+(?:they|we|he|she)\s+doing\b|
    who\s+(?:is|was|are|were)\s+(?:on\s+screen|visible|shown|in\s+the\s+(?:shot|scene|frame|clip))\b|
    (?:shot|scene|screen|frame|clip|visuals?|footage)\s+(?:look|looks|show|shows|display|displays)\b|
    in\s+the\s+(?:inventory|crafting\s+screen|frame|shot|scene)\b|
    what\s+can\s+be\s+seen\b|
    what\b[^?]{0,60}\bcan\s+(?:you|we)\s+(?:actually\s+)?(?:see|notice|spot)\b|
    what\b[^?]{0,60}\b(?:are|is)\s+(?:visible|shown)\b
)\b""", re.I | re.X)


def _explicit_speech_only(query):
    return bool(re.search(
        r"\b(?:only|solely)\s+(?:the\s+)?(?:speech|transcript|dialogue)\b|"
        r"\btranscript[- ]only\b|"
        r"\b(?:use|using)\s+only\s+(?:the\s+)?(?:speech|transcript)\b",
        query or "", re.I,
    ))


def _component_clauses(query):
    parts = re.split(
        r"(?:(?<=[,;])\s*(?:and\s+)?|\s+and\s+)(?=(?:what|where|which|who|whom|whose|how|when|why)\b)",
        query, flags=re.I,
    )
    clauses = []
    for part in parts:
        part = part.strip(" ,;")
        if not part:
            continue
        while_match = re.search(r"\bwhile\b", part, re.I)
        if while_match and while_match.start() > 0:
            left, right = part[:while_match.start()].strip(" ,;"), part[while_match.start():].strip(" ,;")
            clauses.extend(item for item in (left, right) if item)
        else:
            clauses.append(part)
    return clauses or [query.strip()]


def _clause_component(clause):
    speech = _COMPONENT_SPEECH_CUE.search(clause)
    visual = _COMPONENT_VISUAL_CUE.search(clause)
    if speech and visual:
        if _coordinated_modality_request(clause):
            return "both"
        # Reported speech such as "saying they know what it looks like" is one speech request.
        return "speech" if speech.start() < visual.start() else "visual"
    if speech:
        return "speech"
    if visual:
        return "visual"
    return "context"


def requested_components(query):
    """Separate independently requested spoken and visible answer components."""
    empty = dict(speech=False, visual=False, mixed=False, speech_query="", visual_query="",
                 speech_clause="", visual_clause="", context_clause="", clauses=[], roles=[])
    if not isinstance(query, str) or not query.strip():
        return empty
    clauses = _component_clauses(query)
    roles = [_clause_component(clause) for clause in clauses]
    speech = any(role in {"speech", "both"} for role in roles)
    visual = any(role in {"visual", "both"} for role in roles)
    if visual_only(query):
        speech, visual = False, True
    if _explicit_speech_only(query):
        visual, speech = False, True
    speech_parts = [clause for clause, role in zip(clauses, roles) if role in {"speech", "both"}]
    visual_parts = [clause for clause, role in zip(clauses, roles) if role in {"visual", "both"}]
    context_parts = [clause for clause, role in zip(clauses, roles) if role == "context"]
    if speech and not speech_parts:
        speech_parts = [query]
    if visual and not visual_parts:
        visual_parts = [query]
    return dict(
        speech=speech, visual=visual,
        mixed=speech and visual and not visual_only(query) and not _explicit_speech_only(query),
        speech_query=" ".join(speech_parts + context_parts).strip() or query,
        visual_query=" ".join(visual_parts + context_parts).strip() or query,
        speech_clause=" ".join(speech_parts).strip(), visual_clause=" ".join(visual_parts).strip(),
        context_clause=" ".join(context_parts).strip(), clauses=clauses, roles=roles,
    )


def asks_both(query):
    components = requested_components(query)
    return components["speech"] and components["visual"]


def explicit_mixed(query):
    return bool(requested_components(query)["mixed"])


def requested_modality(query):
    """Infer whether the question asks for speech, visual evidence, or both."""
    if visual_only(query):
        return "visual"
    components = requested_components(query)
    if components["mixed"]:
        return "mixed"
    if components["speech"]:
        return "speech"
    if components["visual"]:
        return "visual"
    return "mixed"


def relation_context_modality(query, relation):
    main = relation.main if relation is not None and relation.main else query
    return requested_modality(main)


def _extract_anchor(raw_after, query, marker_start):
    text = raw_after
    for stop in ("?", "!"):
        if (index := text.find(stop)) >= 0:
            text = text[:index]
    if (period := re.search(r"\.(?=\s|$)", text)) is not None:
        text = text[:period.start()]
    if (instruction := INSTRUCTION_CUE.search(text)) is not None and instruction.start() > 0:
        text = text[:instruction.start()]
    comma_split = False
    positions = [index for index in (text.find(","), text.find(";")) if index >= 0]
    if positions:
        cut = min(positions)
        remainder = text[cut + 1:].lstrip()
        # Commas inside a described utterance such as "hit it, come back" belong
        # to the anchor; stop only when the next clause starts a new request.
        if re.match(
            r"(?:and\s+|but\s+|then\s+)?(?:what|which|who|whom|whose|how|where|when|why|"
            r"did|do|does|is|are|was|were|can|could|would|should|will|show|tell|describe|"
            r"list|find|locate|explain|summari[sz]e|give|use|using|only)\b",
            remainder, re.I,
        ):
            text = text[:cut]
            comma_split = True
    text = text.strip()
    if not comma_split and not REQUEST_CUE.search(query[:marker_start]):
        cue = REQUEST_CUE.search(text)
        if cue and cue.start() > 0:
            text = text[:cue.start()]
    return text.strip(" \t\r\n.,;:?!")


def _relation_from(query, kind, anchors):
    cleaned = []
    for anchor in anchors:
        anchor = " ".join(anchor.strip(" \t\r\n.,;:?!").split())
        if not anchor or TIME_ANCHOR.search(anchor):
            return None
        cleaned.append(anchor)
    main = query
    for anchor in cleaned:
        main = re.sub(re.escape(anchor), " ", main, count=1, flags=re.I)
    if not REQUEST_CUE.search(main) or not CONTEXT_CUE.search(main.strip()):
        return None
    if kind == "between" and COMPARISON_CUE.search(main):
        return None
    described = all(bool(content_terms(anchor)) and
                    " ".join(anchor.casefold().split()) not in REFERENCE_PHRASES
                    for anchor in cleaned)
    if not described:
        if kind == "between" or len(cleaned) != 1:
            return None
        normalized = " ".join(cleaned[0].casefold().split())
        if normalized not in REFERENCE_PHRASES and content_terms(cleaned[0]):
            return None
    window = explicit_window(main) if kind in {"before", "after"} else None
    return AnchorRelation(kind, tuple(cleaned), described, main, window)


def parse_relation(query):
    """Parse a question that asks for evidence before, after, or between event anchors."""
    if not isinstance(query, str) or not query.strip():
        return None
    text = " ".join(query.strip().split())
    if re.search(r"\bbefore\s+and\s+after\b|\bafter\s+and\s+before\b|\bbefore\s+or\s+after\b", text, re.I):
        return None
    if re.search(r"\b(?:at|near|towards?|by) the (?:very )?end of (?:the )?(?:program|recording|video|session)\b",
                 text, re.I):
        return None
    markers = list(RELATION_MARKER.finditer(text))
    for match in markers:
        token = re.sub(r"\s+", " ", match.group("relation").casefold())
        if token == "following":
            prefix = text[:match.start()].rstrip().casefold()
            if prefix.endswith("the") or prefix.endswith("a") or prefix.endswith("an"):
                continue
            kind = "after"
        elif token in {"prior to", "before"}:
            kind = "before"
        else:
            kind = "after"
        anchor = _extract_anchor(text[match.end():], text, match.start())
        # "Which recording explains X after right-clicking it?" describes a
        # procedure inside the requested explanation, not an event anchor.
        if (kind == "after" and anchor and not anchor_is_speech(anchor)
                and re.match(r"^[a-z][a-z-]*ing\b", anchor, re.I)
                and re.search(r"\b(?:which|what)\s+(?:recording|video|session|clip)\s+"
                              r"(?:explains?|describes?)\b", text, re.I)):
            continue
        relation = _relation_from(text, kind, (anchor,)) if anchor else None
        if relation is not None:
            return relation
    between = BETWEEN_MARKER.search(text)
    if between is not None:
        rest = text[between.end():]
        positions = [index for index in (rest.find(","), rest.find(";")) if index >= 0]
        if positions:
            clause = rest[:min(positions)]
        else:
            clause = rest
        parts = re.split(r"\s+and\s+", clause, maxsplit=1, flags=re.I)
        if len(parts) != 2:
            return None
        prefix = text[:between.start()]
        left = _extract_anchor(parts[0], prefix + " between ", 0)
        right = _extract_anchor(parts[1], prefix + " between " + left + " and ", 0)
        if not left or not right:
            return None
        if not positions and not REQUEST_CUE.search(prefix):
            cue = REQUEST_CUE.search(parts[1])
            if cue and cue.start() > 0:
                right = parts[1][:cue.start()].strip(" \t\r\n.,;:?!")
        relation = _relation_from(text, "between", (left, right))
        if relation is not None:
            return relation
    return None


def _cluster_candidates(candidates, order):
    grouped = []
    ordered = sorted(candidates, key=lambda row: (order[row["video_id"]], row["start"], row["end"], row.get("id") or ""))
    for row in ordered:
        if (grouped and grouped[-1][0] == row["video_id"]
                and row["start"] <= max(item["end"] for item in grouped[-1][1]) + CLUSTER_GAP):
            grouped[-1][1].append(row)
        else:
            grouped.append((row["video_id"], [row]))
    return [rows for _, rows in grouped]


def _candidate_rank(row):
    return (row.get("_match", 0), row.get("match") == "direct",
            row.get("kind") == "verified_event", len(row.get("evidence", [])),
            -abs(row["end"] - row["start"]))


def _resolve_single(engine, project, sources, description, *, speech_allowed, retrieve):
    anchor_speech = anchor_is_speech(description)
    if anchor_speech and not speech_allowed:
        return dict(status="speech_excluded", description=description,
                    message="Speech evidence is excluded from this request, so the spoken anchor "
                            "cannot be established.")
    anchor_terms = content_terms(description)
    if not anchor_terms:
        return dict(status="missing", description=description, coverage=[],
                    message="The requested anchor does not contain a descriptive event to locate.")
    negated = bool(NEGATION.search(description))
    if negated and not anchor_speech:
        return dict(status="missing", description=description, coverage=[],
                    message=f"The anchor \"{description}\" describes something that did not happen, which "
                            "cannot be located as a visible event, so no surrounding evidence was retrieved.")
    words = [word for word in re.findall(r"[a-z]+|\d+", description.casefold())
             if word not in STOP_TERMS and (stem_token(word) in anchor_terms or word.isdigit())]
    search_text = " ".join(dict.fromkeys(words)) or description
    findings, coverage = [], []
    for include_speech in ([True] if anchor_speech else [False, True] if speech_allowed else [False]):
        result = retrieve(search_text, include_speech, list(sources))
        findings.extend(result.get("findings", result) if isinstance(result, dict) else list(result or []))
        coverage.extend(result.get("coverage", []) if isinstance(result, dict) else [])
    incomplete = any(isinstance(row, dict) and row.get("state") != "searched" for row in coverage)
    required = (len(anchor_terms) if len(anchor_terms) <= 2 else max(2, ceil(.66 * len(anchor_terms)))
                if len(anchor_terms) < 4 else ceil(.5 * len(anchor_terms)))
    order = {sid: index for index, sid in enumerate(sources)}
    visual_candidates, speech_candidates, speech_mentions = [], [], []
    seen = set()

    def collect(rows_found):
        with engine.store.connect() as db:
            for row in rows_found:
                sid = row.get("video_id")
                if sid not in sources:
                    continue
                source = sources[sid]
                start, end = row.get("start"), row.get("end")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= source["duration"]:
                    continue
                refs = []
                for locator in row.get("evidence", []):
                    if not isinstance(locator, dict) or not locator.get("id"):
                        continue
                    ref = evidence_record(db, sid, locator["id"], kind=locator.get("kind"))
                    if not ref:
                        continue
                    in_span = (start <= ref["time"] < end) if ref["kind"] == "frame" else (
                        start <= ref["start"] < ref["end"] <= end)
                    if in_span:
                        refs.append(ref)
                if not refs:
                    continue
                text = " ".join([row.get("answer", ""), row.get("support_text", ""),
                                 *[str(unit.get("text", "")) for unit in row.get("support_units", [])
                                   if isinstance(unit, dict)],
                                 observation_fields(db, sid, row.get("id"))])
                found_terms = content_terms(text)
                overlap = {term for term in anchor_terms if term in found_terms or len(term) >= 4 and any(
                    other.startswith(term) for other in found_terms)}
                if len(overlap) < required:
                    continue
                if negated and not NEGATION.search(row.get("answer", "")):
                    continue
                identity = (sid, start, end, row.get("answer"),
                            tuple(sorted(ref["id"] for ref in refs)))
                if identity in seen:
                    continue
                seen.add(identity)
                candidate = row | {
                    "video_id": sid, "start": start, "end": end, "evidence": refs,
                    "_match": round(len(overlap) / len(anchor_terms), 3),
                }
                kinds = {ref["kind"] for ref in refs}
                if anchor_speech:
                    if "transcript" in kinds:
                        speech_candidates.append(candidate)
                elif "frame" in kinds:
                    visual_candidates.append(candidate)
                elif "transcript" in kinds:
                    speech_mentions.append(candidate)

    collect(findings)
    if not anchor_speech and not visual_candidates and len(words) >= 3:
        for index in range(min(len(words), 4)):
            partial = " ".join(words[:index] + words[index + 1:])
            result = retrieve(partial, False, list(sources))
            collect(result.get("findings", result) if isinstance(result, dict) else list(result or []))
            if visual_candidates:
                break
    candidates = speech_candidates if anchor_speech else visual_candidates
    if not candidates:
        if not anchor_speech and speech_allowed and speech_mentions:
            clusters = _cluster_candidates(speech_mentions, order)
            best = max(clusters[0], key=_candidate_rank)
            message = ("A speech passage mentions the described event, but a spoken mention "
                       "does not establish that the event occurred, so there is no supported "
                       "anchor interval or surrounding evidence.")
            if incomplete:
                message += " Some selected recordings were not searched before the query limit."
            return dict(status="speech_only_mention", description=description, coverage=coverage,
                        mention=best, incomplete_coverage=incomplete, message=message)
        message = ("Some selected recordings were not searched before the query limit, so the anchor "
                   "event could not be established for the full scope." if incomplete else
                   f"The indexed evidence does not establish the anchor event \"{description}\" "
                   "in the selected scope, so surrounding evidence cannot be retrieved.")
        return dict(status="missing", description=description, coverage=coverage,
                    incomplete_coverage=incomplete, message=message)
    clusters = _cluster_candidates(candidates, order)
    if len(clusters) > 1:
        # Prefer clusters that match more of the anchor description; partial
        # co-occurrences (for example "eat ... food" without "raw") must not
        # create false ambiguity against an exact match.
        best_match = max(max(item.get("_match", 0) for item in cluster) for cluster in clusters)
        strongest = [cluster for cluster in clusters
                     if max(item.get("_match", 0) for item in cluster) == best_match]
        if len(strongest) == 1:
            clusters = strongest
        else:
            clusters = strongest
    if len(clusters) > 1:
        choices = []
        for cluster in clusters:
            best = max(cluster, key=_candidate_rank)
            choices.append({key: best[key] for key in ("video_id", "start", "end", "kind", "answer")})
        return dict(status="ambiguous", description=description, coverage=coverage,
                    candidates=choices, count=len(choices), incomplete_coverage=incomplete,
                    message=f"The anchor description \"{description}\" matches multiple moments "
                            f"({len(choices)} distinct evidence intervals) in the selected scope, so I did not "
                            "choose one. Specify which occurrence or a narrower time span you mean.")
    if incomplete:
        return dict(status="incomplete_coverage", description=description, coverage=coverage,
                    incomplete_coverage=True,
                    message="Some selected recordings were not searched before the query limit, so a "
                            "unique anchor event could not be established for the full scope.")
    anchor = max(clusters[0], key=_candidate_rank)
    anchor.pop("_match", None)
    return dict(status="resolved", description=description, coverage=coverage, anchor=anchor,
                anchor_speech=anchor_speech)


def resolve_relation(engine, project, sources, relation, *, speech, retrieve):
    """Resolve all described anchors for a parsed relation, reporting honest failure states."""
    resolved = []
    for description in relation.anchors:
        result = _resolve_single(engine, project, sources, description,
                                 speech_allowed=speech, retrieve=retrieve)
        if result["status"] != "resolved":
            return result
        resolved.append(result["anchor"])
    if relation.kind == "between" and len(resolved) == 2:
        if resolved[0]["video_id"] != resolved[1]["video_id"]:
            return dict(status="incomparable", anchors=resolved,
                        message="The two anchor events are in different recordings, so the index has "
                                "no single timeline interval between them.")
    return dict(status="resolved", anchors=resolved)


def anchor_label(anchor, source):
    filename = Path(source["path"]).name
    return f"{overview_time(anchor['start'])}–{overview_time(anchor['end'])} in {filename}"


def surrounding_evidence(store, sources, relation, anchors, *, speech, modality,
                         playable=None, window=DEFAULT_WINDOW):
    """Retrieve verified, strictly ordered evidence around already-resolved anchors."""
    if playable is None:
        from .conversational import playable_rows as playable
    from .conversational import temporal_records
    from .conversation_knowledge import row_identity

    if window is None:
        window = (SPEECH_WINDOW if any(anchor_is_speech(description) for description in relation.anchors)
                  else DEFAULT_WINDOW)
        if window == SPEECH_WINDOW and relation.kind == "before":
            window = 75 * US
    phase = {"before": "Before", "after": "After", "between": "Between"}[relation.kind]
    if relation.kind == "between":
        if len(anchors) != 2:
            return dict(status="empty_context", reason="invalid_anchors", rows=[], ranges=[])
        left, right = sorted(anchors, key=lambda row: (row["start"], row["end"]))
        if left["video_id"] != right["video_id"]:
            return dict(status="empty_context", reason="different_recordings", rows=[], ranges=[])
        sid = left["video_id"]
        if left["end"] >= right["start"]:
            return dict(status="empty_context", reason="overlap", rows=[], ranges=[])
        bounds = (left["end"], right["start"])
        anchors_for_context = (left, right)
    else:
        anchor = anchors[0]
        sid = anchor["video_id"]
        source = sources[sid]
        if relation.kind == "before":
            right = anchor["start"]
            left = max(0, right - window)
            if left >= right:
                return dict(status="empty_context", reason="recording_start",
                            rows=[], ranges=[], anchor=anchor)
        else:
            left = anchor["end"]
            right = min(source["duration"], left + window)
            if left >= right:
                return dict(status="empty_context", reason="recording_end",
                            rows=[], ranges=[], anchor=anchor)
        bounds = (left, right)
        anchors_for_context = (anchor,)
    source = sources[sid]
    left, right = bounds
    ranges = [dict(video_id=sid, start=left, end=right)]
    speech_allowed = speech and modality != "visual"
    rows = temporal_records(store, source, (left, right), speech_allowed, all_speech=True)
    rows = playable(store, rows, {sid: source}, speech_allowed)
    unique = {}
    for row in rows:
        if relation.kind == "before":
            if not (left <= row["start"] < row["end"] <= anchors_for_context[0]["start"]):
                continue
        elif relation.kind == "after":
            if not (row["start"] >= anchors_for_context[0]["end"] and row["start"] < right):
                continue
        elif not (left <= row["start"] < row["end"] <= right):
            continue
        if any(row["start"] < anchor["end"] and anchor["start"] < row["end"]
               for anchor in anchors_for_context):
            continue
        kinds = {ref["kind"] for ref in row.get("evidence", [])}
        if modality == "speech" and "transcript" not in kinds:
            continue
        if modality == "visual" and "frame" not in kinds:
            continue
        if not kinds:
            continue
        unique.setdefault(row_identity(row), row)
    rows = list(unique.values())
    if relation.kind == "between":
        chosen = sorted(rows, key=lambda row: (row["start"], row["end"], row["kind"]))[:12]
    else:
        anchor = anchors_for_context[0]
        boundary = anchor["start"] if relation.kind == "before" else anchor["end"]
        def distance(row):
            return boundary - row["end"] if relation.kind == "before" else row["start"] - boundary
        ordered = sorted(rows, key=lambda row: (max(0, distance(row)), row["start"], row["end"], row["kind"]))
        # Keep the closest boundary passage first in the provider packet; this
        # prevents a long surrounding window from burying the adjacent answer.
        chosen = ordered[:24 if relation.kind == "before" else 18]
    chosen = [row | {"relation_phase": phase} for row in chosen]
    if not chosen:
        return dict(status="empty_context", reason="no_evidence", rows=[], ranges=ranges,
                    bounds=(left, right), phase=phase)
    return dict(status="context", rows=chosen, ranges=ranges, bounds=(left, right), phase=phase)
