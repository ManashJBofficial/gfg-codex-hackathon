"""Evidence policies for scene, relative-context, and summary questions."""
from dataclasses import dataclass
import re

from .config import US, encode
from .reasoner import InvalidModelOutput, array_of, choice, object_schema, short_text
from .retrieval import tokens


@dataclass(frozen=True)
class Intent:
    kind: str
    direction: str | None = None


def interpret(question, transitions, speech):
    text = " ".join(question.casefold().split())
    words = set(tokens(question))
    if (words & {"summary", "summarize", "summarise", "overview"} and words & {"video", "recording", "footage"}) or text in {
        "summarize", "summarise", "what is this video about?", "what is this recording about?", "what happens overall?",
    }:
        return Intent("summary")
    relative = re.search(r"\b(?:what (?:happens?|happened|was visible|is visible|do (?:i|we) see)|"
                         r"show (?:me )?(?:what|the (?:scene|view)))\b[^?.,;]{0,45}?\b(before|after)\b", text)
    if relative:
        return Intent("relative", relative.group(1))
    if re.search(r"\bwhat (?:happens?|happened) next\b", text):
        return Intent("relative", "after")
    if words & speech:
        return Intent("speech")
    if words & transitions or words & {"interact", "interacted", "toward", "away"}:
        return Intent("action")
    return Intent("scene")


def clock_microseconds(clock):
    units = [int(part) for part in clock.split(":")]
    if any(unit >= 60 for unit in units[1:]):
        raise ValueError("A clock reference must use valid MM:SS or HH:MM:SS.")
    seconds = 0
    for unit in units:
        seconds = seconds * 60 + unit
    return seconds * US


def requested_clocks(question):
    clocks = re.findall(r"\b(?:at|around|near|about|approximately|exactly|timestamp|compare|contrast|between|versus|vs\.?|and|with)"
                        r"\s+(?:(?:at|about|approximately|exactly)\s+)?"
                        r"(\d{1,3}:\d{2}(?::\d{2})?)\b", question.casefold())
    return list(dict.fromkeys(clock_microseconds(clock) for clock in clocks))


def requested_interval(question):
    clock = r"\d{1,3}:\d{2}(?::\d{2})?"
    match = re.search(rf"\b(?:from\s+({clock})\s+to\s+({clock})|"
                      rf"between\s+({clock})\s+and\s+({clock})|({clock})\s*[-–—]\s*({clock}))\b",
                      question, re.I)
    if not match:
        return None
    start, end = (clock_microseconds(value) for value in match.groups() if value is not None)
    if end <= start:
        raise ValueError("A time range needs an ending timestamp after its starting timestamp.")
    return start, end


def requested_clock(question):
    return next(iter(requested_clocks(question)), None)


def visual_only(question):
    return bool(re.search(r"\b(?:visual[- ]only|without\s+(?:using\s+)?(?:the\s+)?"
                          r"(?:audio|speech|transcripts?|sound)|"
                          r"(?:do not|don't|never) (?:use|rely on|include) (?:the )?(?:audio|speech|transcripts?)|"
                          r"(?:only|solely) (?:the )?(?:visuals?|frames|visual evidence)|"
                          r"(?:visuals?|frames|visual evidence) only|visually compare)\b",
                          question, re.I))


def visual_clock_request(question):
    """A request to inspect what is on screen at a clock point."""
    visible = re.search(r"\b(?:visibl\w*|visually|see|on.screen|look(?:s|ed)? like|appear\w*|"
                        r"frames?|show|shown|describe|legible|labels?|tooltip|caption|inscription|"
                        r"expressions?|colou?r|exactly\s+\d{1,3}:\d{2}|what .{1,35} fills|"
                        r"hold(?:s|ing)?|wear(?:s|ing)?|carr(?:y|ies|ying)|standing|sitting|seated)\b", question, re.I)
    spoken = re.search(r"\b(?:what (?:did|does) .{0,45}\b(?:say|said|discuss)|transcript|spoken)\b", question, re.I)
    if not (visual_only(question) or visible and not spoken):
        return False
    if not re.search(r"\b(?:compare|contrast|versus|vs)\b", question, re.I) and requested_interval(question):
        return False
    return bool(requested_clocks(question))


MIXED_CLOCK_VISUAL = re.compile(
    r"\b(?:visibl\w*|visually|on.screen|appear\w*|shown|see|saw|looks?\s+like|colou?rs?|"
    r"fram(?:e|ing|ed)|setting|objects?)\b", re.I,
)
MIXED_CLOCK_SPEECH = re.compile(
    r"\b(?:say|says|said|saying|speaker|speakers|tell|tells|mention|explain|transcript|spoken)\b",
    re.I,
)


def mixed_clock_visual_request(question):
    """A clock question that explicitly asks both about visibility and speech."""
    if requested_interval(question) or not requested_clocks(question):
        return False
    if visual_only(question) or visual_clock_request(question):
        return False
    return bool(MIXED_CLOCK_VISUAL.search(question) and MIXED_CLOCK_SPEECH.search(question))


def polar_question(question):
    text = question.casefold().strip()
    # "Can you inspect/describe that again?" is a request for an action, not a
    # yes/no claim about the video.
    if re.match(r"\s*(?:can|could|would|will)\s+you\b", text):
        return False
    auxiliaries = r"(?:is|are|was|were|did|does|do|can|could|has|have)"
    if re.match(rf"\s*{auxiliaries}\b", text):
        return True
    return bool(re.match(
        rf"^(?:around|at|near|about|between|from|during|in|after|before|within)\b[^,?]{{0,90}},\s*{auxiliaries}\b",
        text,
    ))


ATTRIBUTE_CLAIM = re.compile(
    r"\b(?:red|reddish|pink|blue|green|yellow|purple|orange|white|black|brown|grey|gray|"
    r"wooden|stone|metal|glass|concrete|brick|sandstone|birch|oak|striped|patterned)\b", re.I)


def scene_confirmation(query):
    text = query.casefold().strip()
    if polar_question(query):
        return "polar-confirm-v1"
    # Strip a leading request stem, then only treat a genuine two-object phrase
    # as a joint claim. A second request clause ("... and when does it appear?")
    # still contains a question word and is excluded.
    text = re.sub(r"^\s*(?:find|show|locate|search for|give me|tell me|"
                  r"where can i see|where do i see|where is|where are|"
                  r"what is|what are|which|describe|explain)\s+", "", text)
    if not re.search(r"\s+and\s+", text):
        return None
    clauses = re.split(r"\s+and\s+", text)
    question = re.compile(r"\b(?:which|when|where|who|why|how|what|does|did|can|could|would|should)\b")
    if len(clauses) == 2 and not question.search(clauses[0]) and not question.search(clauses[1]):
        return "joint-state-confirm-v1"
    return None


def unresolved_uncertainty(message):
    return bool(re.search(r"\b(?:not clear enough|cannot confirm|can.t confirm|unable to confirm|"
                          r"cannot verify|can.t verify|not enough (?:evidence|detail)|cannot tell|can.t tell)\b",
                          message.casefold()))


def confirm_presence(reasoner, source, packet, query, refs, pixels):
    selected = [(alias, frame) for alias, frame in packet.images.items()
                if any(frame.id == item["id"] for item in refs)]
    schema = object_schema(dict(description=short_text(256),
                                judgment=choice(["literal_claim_visible", "unclear"])))
    prompt = (
        f"Inspect these cited frames independently for the literal claim in this yes/no question: {encode(query)}. "
        "Describe the exact subject and visual medium. Verify every important qualifier in the question, "
        "including the kind of subject and how it appears. A visual resemblance, different subject, "
        "uncertain distinction, unseen feature or relayed claim requires unclear. A lack of positive "
        "evidence in these samples never proves that the video lacks the requested subject."
    )
    result = reasoner.infer(source, prompt, schema, selected, pixels=pixels, limit=180,
                            kind="polar-presence-corroboration")
    return result["judgment"] == "literal_claim_visible" and bool(result["description"].strip())


def scene_turn(reasoner, source, packet, query, candidate, pixels, *, one_occurrence=False):
    aliases = list(packet.images)
    schema = object_schema(dict(
        observed=short_text(256), evidence=array_of(choice(aliases), 2),
        answer=short_text(256), verdict=choice(["supported", "contradicted", "insufficient", "needs_motion"]),
        uncertainty=short_text(256),
    ))
    prompt = (
        f"Answer this viewer question using directly visible objects, setting or state: {encode(query)}. "
        "Describe the relevant objects or setting first, then cite the best supporting image. "
        "If that image clearly shows the requested subject or relationship, choose supported. "
        "If there is no clear visible evidence, choose insufficient and leave answer empty. Contradicted "
        "requires directly incompatible visual evidence. Choose needs_motion when the claim requires "
        "an interaction or an ordered change. Limit the answer to one short sentence."
        + (" Check whether the scene shows a single occurrence. Multiple occurrences are counted across "
           "separate intervals by the application." if one_occurrence else "")
    )
    result = reasoner.infer(source, prompt, schema, packet.images.items(), limit=190,
                            pixels=min(pixels, 576), kind="scene-state")
    refs = packet.references(result["evidence"])
    in_core = [item for item in refs if candidate["start"] <= item["time"] < candidate["end"]]
    if result["verdict"] in {"supported", "contradicted"} and not in_core:
        raise InvalidModelOutput("A scene verdict needs a visible citation inside the candidate interval.")
    if result["verdict"] == "supported" and ATTRIBUTE_CLAIM.search(query):
        attributes = {match.group(0).casefold() for match in ATTRIBUTE_CLAIM.finditer(query)}
        observed = (result["observed"] + " " + result["answer"]).casefold()
        missing = [term for term in attributes
                   if term not in observed and term[:4] not in observed
                   and not (term == "grey" and "gray" in observed)
                   and not (term == "gray" and "grey" in observed)]
        if missing:
            result = result | {"verdict": "insufficient", "answer": "",
                               "uncertainty": "The cited frames did not show the requested visible attributes."}
    if result["verdict"] == "supported" and scene_confirmation(query):
        if (unresolved_uncertainty(result["uncertainty"])
                or not confirm_presence(reasoner, source, packet, query, in_core, pixels)):
            result = result | {"verdict": "insufficient", "answer": "",
                               "uncertainty": "The cited frames did not corroborate the full literal claim."}
    return result | {"basis": "visible_state", "evidence": in_core,
                     "actor": "", "target": "", "observed_action": result["answer"]}


def relative_turn(reasoner, source, packet, query, candidate, pixels, direction):
    aliases = choice(["unknown", *packet.images])
    schema = object_schema(dict(
        verdict=choice(["supported", "insufficient"]), anchor=aliases, context=aliases,
        anchor_state=short_text(220), answer=short_text(256), uncertainty=short_text(256),
    ))
    prompt = (
        f"Answer the relative-context question: {encode(query)}. Identify the named anchor in one "
        f"image inside {candidate['start'] / US:.3f}–{candidate['end'] / US:.3f}s, "
        f"then cite a separate image strictly {direction} that anchor showing the answer. "
        "Both states must be directly visible; do not infer a transition or unseen action. "
        "Use insufficient if the anchor or the relative context is unobservable. "
        "Do not treat an image chosen for retrieval as proof of the anchor."
    )
    result = reasoner.infer(source, prompt, schema, packet.images.items(), pixels=pixels,
                            limit=245, kind="relative-context")
    anchor = packet.images.get(result["anchor"])
    context = packet.images.get(result["context"])
    if result["verdict"] == "supported":
        ordered = anchor and context and (context.at < anchor.at if direction == "before" else context.at > anchor.at)
        if (not ordered or (re.search(r"\bimmediately\b", query, re.I) and abs(anchor.at-context.at) > 4*US)
                or anchor.image == context.image
                or not candidate["start"] <= anchor.at < candidate["end"]
                or not result["anchor_state"].strip()):
            raise InvalidModelOutput("The relative answer needs a visible anchor and a distinct, correctly ordered context frame.")
        evidence = packet.references([result["anchor"], result["context"]])
        evidence[0]["role"] = "anchor"
        evidence[1]["role"] = direction
    else:
        evidence = []
    return result | {"basis": "relative_context", "evidence": evidence, "actor": "",
                     "target": "", "observed_action": result["answer"]}


def searched_scope(checked, source, indexed_us):
    spans = sorted({(row["candidate"]["start"], row["candidate"]["end"]) for row in checked})
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return dict(source_duration_us=source["duration"], visual_indexed_us=indexed_us,
                candidate_count=len(spans), inspected_core_us=sum(end - start for start, end in merged),
                inspected_intervals=[dict(start=start, end=end) for start, end in spans])


def compact_playback(item, duration):
    evidence = [row["time"] for row in item["evidence"] if row["kind"] == "frame"]
    if not evidence:
        return None
    first, last = min(evidence), max(evidence)
    return dict(start=max(0, first - US), end=min(duration, last + 1_500_000),
                boundary=dict(basis="sampled_view", onset=[None, first], ending=[last, None],
                              uncertainty="The interval surrounds cited samples. Event boundaries are unmeasured."),
                boundary_evidence=[])

