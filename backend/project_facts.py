"""Extract attributed claims from existing indexed records, without model calls."""
import json
import re

from .config import key
from .retrieval import STOP_WORDS, tokens


IDENTIFIER = re.compile(r"\b[a-z]{1,12}[-#]\d+[a-z0-9-]*\b", re.I)
INTENTION = re.compile(r"^\s*(?:i|we)\s+(?:will|plan to|intend to|want to|need to|must|should)\s+", re.I)
REQUIREMENT = re.compile(r"\b(?:need to|must|required)\b", re.I)
REFERENCE = re.compile(r"\b(?:previous recording|earlier recording|previous session|as we discussed earlier)\b", re.I)
CONTINUE = re.compile(r"\b(?:resum(?:e|ed|ing)|continu(?:e|ed|ing))\b", re.I)
REVISIT = re.compile(r"\b(?:return(?:ed|ing)? to|revisit(?:ed|ing)?)\b", re.I)
PREPARE = re.compile(r"\b(?:prepar(?:e|ed|ing)|set(?:ting)? up|gather(?:ed|ing)?)\b", re.I)
DISCOVERY = re.compile(r"\b(?:discover(?:ed|s)|found|first noticed)\b", re.I)
PAST = {
    "installed": "install", "repaired": "repair", "replaced": "replace", "opened": "open",
    "closed": "close", "removed": "remove", "added": "add", "painted": "paint",
    "recorded": "record", "published": "publish", "delivered": "deliver", "submitted": "submit",
    "built": "build", "cleared": "clear", "finished": "finish", "completed": "complete",
}
ACTIONS = set(PAST.values())
FILLER = STOP_WORDS | set("i we will plan intend need should must not never did was were has have been "
                          "the a an to on for is are remains remained stays stayed visible looks".split())
ACTOR = re.compile(r"^(?:(?:we|i|they|he|she|someone|the team)\s+)?(?:did\s+)?(?:(not|never)\s+)?")


def words(text):
    return set(tokens(text)) - FILLER


def proposition(text, kind):
    """Recognize narrow explicit action/object or state statements."""
    value = text.casefold().strip(" .?!")
    ids = sorted(set(match.lower() for match in IDENTIFIER.findall(value)))
    if len(ids) > 1 or re.search(r"\b(?:might|maybe|if|could|possibly|appears to)\b", value):
        return None
    negative = False
    state = re.fullmatch(r"(.+?)\s+(?:is|was|remains|remained|stays|stayed)\s+(not )?(open|closed)", value)
    if state and kind not in {"objective", "requirement"}:
        target, negation, status = state.groups()
        action = "open"
        negative = (status == "closed") != bool(negation)
    else:
        text = INTENTION.split(value, maxsplit=1)[-1] if kind in {"objective", "requirement"} else value
        passive = re.fullmatch(r"(.+?)\s+(?:is|was|were|has been|had been)\s+(not )?(\w+)", text)
        if passive and passive[3] in PAST and kind not in {"objective", "requirement"}:
            target, negation, verb = passive.groups()
            action, negative = PAST[verb], bool(negation)
        else:
            actor = ACTOR.match(text)
            active = re.fullmatch(r"(\w+)\s+(.+)", text[actor.end():])
            if not active:
                return None
            verb, target = active.groups()
            negative = bool(actor[1])
            if kind in {"objective", "requirement"}:
                action = verb if verb in ACTIONS else None
            else:
                action = PAST.get(verb) or (verb if negative and verb in ACTIONS else None)
    identifier = ids[0] if ids else None
    if not action or (identifier and identifier not in target) or not words(target):
        return None
    target = " ".join(word for word in tokens(target) if word not in FILLER)
    return dict(action=action, identifier=identifier, target=target, positive=not negative)


def terms(item):
    body = item["body"]
    result = ["id:" + value for value in body["identifiers"]]
    if (action := body.get("proposition")) and action["identifier"]:
        result.append("claim:" + action["action"] + ":" + action["identifier"])
    result.extend("word:" + word for word in sorted(words(item["text"]), key=lambda word: (-len(word), word))[:8])
    return list(dict.fromkeys(result))[:12]


def extract(db, source):
    source_id, version = source["id"], source["context_version"] or ""
    frames = {row["id"]: row["time"] for row in db.execute("SELECT id,time FROM frame WHERE source=?", (source_id,))}
    speech = {row["id"]: dict(row) | {"kind": "transcript", "video_id": source_id} for row in db.execute(
        "SELECT id,track,start,end,text FROM transcript WHERE source=?", (source_id,))}
    observations = {}
    items = {}

    def frame_refs(values):
        return [value | {"kind": "frame", "video_id": source_id, "time": frames[value["id"]],
                         "image_url": f"/api/evidence/{value['id']}"}
                for value in values if value.get("id") in frames]

    def add(kind, text, start, end, refs, origin, uncertainty="", anchor=None):
        text = " ".join((text or "").split())
        if not text or not refs or not 0 <= start < end <= source["duration"]:
            return
        body = dict(evidence=refs, origin=origin, uncertainty=uncertainty or "",
                    identifiers=sorted({match.lower() for match in IDENTIFIER.findall(text)}))
        if action := proposition(text, kind):
            body["proposition"] = action
        identity = key(source_id, source["fingerprint"], kind, text, start, end, body, anchor)
        items[identity] = dict(id=identity, source=source_id, kind=kind, start=start, end=end,
                               text=text, body=body, speech=any(ref["kind"] == "transcript" for ref in refs))

    def attributed(text, start, end, refs, origin, uncertainty="", anchor=None):
        if len(words(text)) >= 2:
            add("topic", text, start, end, refs, origin, uncertainty, anchor)
        if INTENTION.search(text) and not re.search(r"\b(?:if|might|maybe)\b", text, re.I):
            add("requirement" if REQUIREMENT.search(text) else "objective", text, start, end, refs, origin, uncertainty, anchor)
        if REFERENCE.search(text):
            add("reference", text, start, end, refs, origin, uncertainty, anchor)

    for row in db.execute("SELECT id,start,end,body FROM observation WHERE source=? AND context_key=?",
                          (source_id, version)):
        body = json.loads(row["body"])
        refs = frame_refs(body.get("evidence", []))
        if body.get("used_transcript"):
            cited = [speech[ref["id"]] for ref in body.get("evidence", []) if ref.get("id") in speech]
            if not cited:
                continue
            attributed(body.get("progression", ""), row["start"], row["end"], cited,
                       "speech_informed_observation", body.get("uncertainty"), row["id"])
            continue
        if not refs:
            continue
        observations[row["id"]] = dict(row) | {"refs": refs}
        for field, kind in (("visible_entities", "entity"), ("environment", "location"),
                            ("activities", "activity"), ("events", "event"), ("state_changes", "state_change"),
                            ("progression", "event")):
            values = body.get(field) or []
            for text in [values] if isinstance(values, str) else values:
                add(kind, text, row["start"], row["end"], refs, "ai_observation", body.get("uncertainty"), row["id"])
                if kind in {"event", "state_change"} and DISCOVERY.search(text):
                    add("discovery", text, row["start"], row["end"], refs, "ai_observation", body.get("uncertainty"), row["id"])
                action = proposition(text, kind)
                if kind in {"event", "state_change"} and action and action["positive"] and (
                        set(tokens(text)) & PAST.keys()):
                    add("outcome", text, row["start"], row["end"], refs, "ai_observation", body.get("uncertainty"), row["id"])

    for value in speech.values():
        attributed(value["text"], value["start"], value["end"], [value], "transcript", anchor=value["id"])

    for row in db.execute("SELECT id,start,end,body FROM event WHERE source=?", (source_id,)):
        body = json.loads(row["body"])
        if body.get("verdict") != "supported":
            continue
        text = body.get("observed_action") or body.get("answer") or ""
        refs = frame_refs(body.get("evidence", []))
        add("event", text, row["start"], row["end"], refs, "verified_event", body.get("uncertainty"), row["id"])
        action = proposition(text, "event")
        if action and action["positive"] and set(tokens(text)) & PAST.keys():
            add("outcome", text, row["start"], row["end"], refs, "verified_event", body.get("uncertainty"), row["id"])

    bundle = db.execute("SELECT body FROM multimodal WHERE source=? AND context_key=?", (source_id, version)).fetchone()
    for episode in json.loads(bundle[0]).get("episodes", []) if bundle else []:
        for field, kind in (("activity", "activity"), ("discussion", "topic"), ("objectives", "objective"),
                            ("events", "event"), ("outcomes", "outcome")):
            group = episode.get(field) or []
            for claim in [group] if isinstance(group, dict) else group:
                refs, spans = [], []
                for ref in claim.get("references", []):
                    ref_id = ref.get("id")
                    if ref.get("kind") in {"speech", "transcript"} and ref_id in speech:
                        record = speech[ref_id]
                        refs.append(record)
                    elif ref.get("kind") == "visual" and ref_id in observations:
                        record = observations[ref_id]
                        refs.extend(record["refs"])
                    else:
                        refs = []
                        break
                    spans.append((record["start"], record["end"]))
                if not refs:
                    continue
                spoken = any(ref["kind"] == "transcript" for ref in refs)
                if (kind in {"topic", "objective"}) != spoken:
                    continue
                text = claim.get("text", "")
                start, end = min(s[0] for s in spans), max(s[1] for s in spans)
                add(kind, text, start, end, refs, "episode_speech" if spoken else "episode_visual",
                    episode.get("uncertainty"), [ref["id"] for ref in claim["references"]])
                if spoken and REFERENCE.search(text):
                    add("reference", text, start, end, refs, "episode_speech", episode.get("uncertainty"))

    saved = db.execute("SELECT body FROM overview WHERE source=? AND context_key=?", (source_id, version)).fetchone()
    if not saved:
        saved = db.execute("""SELECT body FROM summary WHERE source=? AND root=1
                              AND json_extract(body,'$.context_key')=?
                              AND COALESCE(json_extract(body,'$.used_transcript'),0)=0""",
                           (source_id, version)).fetchone()
    if saved:
        overview = json.loads(saved[0])
        for highlight in overview.get("notable", []):
            if record := observations.get(highlight.get("id")):
                add("highlight", highlight.get("description"), record["start"], record["end"],
                    record["refs"], "saved_overview", anchor=record["id"])
        for chapter in overview.get("chapters", []):
            proven = chapter.get("highlights") or chapter.get("observations") or []
            record = next((observations[ref["id"]] for ref in proven if ref.get("id") in observations), None)
            if record:
                add("topic", chapter.get("title"), record["start"], record["end"], record["refs"],
                    "saved_overview", chapter.get("uncertainty"), record["id"])
        for child in overview.get("children", [])[:3]:
            if record := observations.get(child):
                add("highlight", json.loads(record["body"]).get("progression"),
                    record["start"], record["end"], record["refs"], "saved_summary", anchor=record["id"])
    return items
