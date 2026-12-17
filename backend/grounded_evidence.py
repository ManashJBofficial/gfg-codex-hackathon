"""Canonical support for structured episode claims and indexed observations."""
import json
import re

from .evidence import evidence_record
from .project_facts import words


EPISODE_FIELDS = ("activity", "discussion", "objectives", "events", "outcomes", "reactions")
COMMON = set("shows showing visible appears appearance video screen scene view looking seen open".split())


def observation_answer(body):
    return body.get("progression") or ". ".join(body.get("events", [])[:2]) or body.get("environment") or ""


def scoped_reference(db, source, ref, speech, bounds=None):
    sid = source["id"]
    if ref.get("kind") in {"speech", "transcript"}:
        evidence = evidence_record(db, sid, ref.get("id"), kind="transcript") if speech else None
        if not evidence:
            return None
        start, end = evidence["start"], evidence["end"]
        refs, text = [evidence], evidence["text"]
    else:
        row = db.execute("""SELECT start,end,body FROM observation WHERE source=? AND id=? AND context_key=?""",
                         (sid, ref.get("id"), source["context_version"] or "")).fetchone()
        if not row:
            return None
        start, end, raw = row
        data = json.loads(raw)
        if data.get("used_transcript") and not speech:
            return None
        refs, text = data.get("evidence", []), observation_answer(data)
    if bounds and not bounds[0] <= start < end <= bounds[1]:
        return None
    return start, end, refs, text


def episode_rows(db, source, episodes, speech, bounds=None):
    for episode in episodes:
        if bounds and not (episode["start"] < bounds[1] and episode["end"] > bounds[0]):
            continue
        for field in EPISODE_FIELDS:
            if not speech and field in {"discussion", "objectives"}:
                continue
            claims = episode.get(field) or []
            for claim in [claims] if isinstance(claims, dict) else claims:
                refs = claim.get("references", [])
                text = claim.get("text", "").strip()
                if not refs or not text:
                    continue
                supports = [scoped_reference(db, source, ref, speech, bounds) for ref in refs]
                if any(support is None for support in supports):
                    continue
                first = min(supports, key=lambda row: row[0])
                last = max(supports, key=lambda row: row[1])
                anchor = supports.index(first)
                support_text = " ".join(part[3] for part in supports if part[3])
                yield dict(id=refs[anchor]["id"], video_id=source["id"], start=first[0], end=last[1],
                           kind="episode_" + field, answer=text, support_text=support_text,
                           support_units=[dict(id=ref["id"], kind=ref["kind"], start=part[0], end=part[1], text=part[3])
                                          for ref, part in zip(refs, supports) if part[3]],
                           evidence=list({r["id"]: r for part in supports for r in part[2]}.values()),
                           episode=episode.get("title", ""), episode_start=episode["start"], episode_end=episode["end"],
                           uncertainty=episode.get("uncertainty", ""))


def salient_words(text):
    # Fold frequent English inflections to compare a paraphrase with its cited records.
    return {re.sub(r"(?:ing|ed|es|s)$", "", word) if len(word) > 4 else word
            for word in words(text) - COMMON}


def normalized_claim(text):
    return " ".join(text.strip().rstrip(".!?").casefold().split())


def quote_words(text):
    """Normalize punctuation/typographic quotes while preserving word order."""
    normalized = (text.replace("\u2019", "'").replace("\u2018", "'")
                  .replace("\u201c", '"').replace("\u201d", '"'))
    normalized = re.sub(r"[^\w\s']+", " ", normalized.casefold())
    return " ".join(normalized.split())


DURATION_NUMBER = re.compile(
    r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"fifteen|twenty|thirty|forty|fifty|sixty|ninety)\s*"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b", re.I)
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
                "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90"}


def _numeric_tokens(text):
    spaced = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", text.casefold())
    values = set()
    for token in re.findall(r"\d+(?:\.\d+)?|[a-z]+", spaced):
        if token in NUMBER_WORDS:
            token = NUMBER_WORDS[token]
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            values.add(token.rstrip("0").rstrip(".") if "." in token else token)
    return values


def inspect_claim(claim, aliases, *, editorial=False):
    """Return deterministic diagnostics and whether semantic review is still needed."""
    if not isinstance(claim, dict):
        return None, "claim_shape"
    raw_text = claim.get("text")
    claim_type = claim.get("type", "editorial" if editorial else "fact")
    if not isinstance(raw_text, str):
        return None, "claim_shape"
    text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", raw_text).strip()
    if not text or len(text) > 800:
        return None, "claim_shape"
    if claim_type not in {"fact", "inference", "editorial"} or editorial != (claim_type == "editorial"):
        return None, "claim_type"
    refs = claim.get("refs", [])
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        return None, "invalid_reference_shape"
    if any(ref not in aliases for ref in refs):
        return None, "invalid_evidence_id"
    refs = list(dict.fromkeys(refs))
    if editorial and (not refs or any(not aliases[ref].get("editorial") for ref in refs)
                      or any(not isinstance(claim.get(field), str) or not claim[field].strip()
                             or len(claim[field]) > cap for field, cap in (("title", 120), ("why", 280), ("angle", 280)))
                      or ("hook" in claim and (not isinstance(claim["hook"], str) or len(claim["hook"]) > 220))):
        return None, "editorial_format"
    displayed = " ".join([text] + [claim.get(field, "") for field in ("title", "why", "angle", "hook")]) if editorial else text
    if re.search(r"\b\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?\b", displayed):
        return None, "timestamp_in_claim"
    matching = [ref for ref, row in aliases.items() if normalized_claim(text) == normalized_claim(row["answer"])]
    if not refs and len(matching) == 1 and claim_type == "fact":
        refs = matching
    if claim_type == "inference" and len({(aliases[ref]["video_id"], aliases[ref]["id"]) for ref in refs}) < 2:
        return None, "inference_needs_distinct_evidence"
    if not refs:
        return None, "missing_evidence"
    text_scope = " ".join((aliases[ref]["answer"] + " " + aliases[ref].get("support_text", "")) for ref in refs)
    scope_words = quote_words(text_scope)
    for quote in re.findall(r'[“"]([^”"]+)[”"]', text):
        quote_text = quote_words(quote)
        if not quote_text or f" {quote_text} " not in f" {scope_words} ":
            return None, "unverified_quote"
    durations = _numeric_tokens(" ".join(match.group(1) for match in DURATION_NUMBER.finditer(text)))
    evidence_numbers = _numeric_tokens(text_scope)
    if not durations <= evidence_numbers:
        return None, "unverified_duration"
    exact = claim_type == "fact" and len(refs) == 1 and refs[0] in matching
    return claim | {"type": claim_type, "refs": refs, "text": text.strip()}, (
        "supported_extract" if exact else "needs_review")
