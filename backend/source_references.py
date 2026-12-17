from dataclasses import dataclass, field
from pathlib import Path
import re

ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
                 "eighth": 8, "ninth": 9, "tenth": 10}
RECORDING_NOUN = r"(?:video|recording|session|clip|episode|file|part|footage)"
ORDINAL = r"(?P<ord>" + "|".join(ORDINAL_WORDS) + r")"
EXPLICIT_ORDINAL = re.compile(rf"\b(?:the\s+)?{ORDINAL}\s+{RECORDING_NOUN}s?\b", re.I)
BARE_ORDINAL = re.compile(rf"\bthe\s+{ORDINAL}(?:\s+one)?\b(?!\s+(?:\w+\s+)?(?:minutes?|seconds?|hours?|time|times))", re.I)
PLURAL_OR_COMPARE = re.compile(rf"\b(?:compar\w*|contrast\w*|both|between|each|all|across|versus|vs\.?|differ\w*)\b|"
                               rf"\b{RECORDING_NOUN}s\b|\bones\b", re.I)
LAST_RECORDING = re.compile(
    r"\b(?:the\s+)?(?:last|final|latest)\s+(?:video|recording|session|clip|episode|file|footage)\b", re.I)
DATE_TIME = re.compile(r"\d{4}[-_. ]\d{1,2}[-_. ]\d{1,2}|\d{1,2}[-_. ]\d{1,2}[-_. ]\d{4}|"
                       r"\d{1,2}[-_.:h]\d{2}(?:[-_.:m]\d{2})?s?")
RELATIONAL = {"between", "before", "after", "during", "while", "until", "since", "about", "around", "across",
              "through", "into", "onto", "over", "under", "near", "with", "without", "within", "start", "end",
              "beginning", "ending", "middle", "minute", "minutes", "second", "seconds", "hour", "hours"}
GENERIC_TOKENS = {"mp4", "mkv", "mov", "webm", "avi", "video", "recording", "clip", "part", "final", "copy", "the",
                  "and", "of", "a", "an", "with", "in", "on", "at", "to", "for", "edit", "v", "raw", "new", "untitled"}


def tokens(text):
    return re.findall(r"[a-z]+|\d+", (text or "").casefold())


def informative(token):
    from .retrieval import STOP_WORDS
    if (token in GENERIC_TOKENS or token in RELATIONAL or token in ORDINAL_WORDS or token in STOP_WORDS or token in {"last", "next", "other"}
            or len(token) == 1 and not token.isdigit()):
        return False
    return True


def aliases(source):
    names = [source.get("display_name") or "", Path(source.get("path") or "").stem]
    sequences = []
    for name in names:
        name = DATE_TIME.sub(" ", name)
        words = tokens(name)
        if not words:
            continue
        words = [w for w in words if not (w.isdigit() and len(w) >= 4)]
        for size in (3, 2, 1):
            for i in range(len(words) - size + 1):
                gram = tuple(words[i:i + size])
                if not all(informative(w) for w in gram):
                    continue
                if size == 1 and (gram[0].isdigit() or len(gram[0]) < 3
                                  or sum(informative(w) and not w.isdigit() for w in words) > 1):
                    continue
                if size > 1 and all(w.isdigit() for w in gram):
                    continue
                sequences.append(gram)
    return set(sequences)


@dataclass
class SourceReferences:
    named: list = field(default_factory=list)
    clarification: str = ""
    query: str = ""
    explicit: bool = False


def single_word_reference(query, word):
    name = re.escape(word)
    return bool(re.search(rf"\b{name}\.(?:mp4|mkv|mov|webm|avi|m4v)\b|\b{name}(?:\s*(?:,|and|or|&)\s*[\w-]+)*\s+{RECORDING_NOUN}s?\b|"
                          rf"\b{RECORDING_NOUN}s?\s+(?:called|named|titled)\s+[\"']?{name}\b|[\"']{name}[\"']",
                          query, re.I))


def contains(words, gram):
    n = len(gram)
    return any(tuple(words[i:i + n]) == gram for i in range(len(words) - n + 1))


def resolve(query, scope, members):
    result = SourceReferences(query=query)
    scope_ids = list(scope)
    words = tokens(query)
    explicit = [ORDINAL_WORDS[m["ord"].casefold()] for m in EXPLICIT_ORDINAL.finditer(query)]
    ordinals = list(dict.fromkeys(explicit))
    if explicit:
        ordinals += [ORDINAL_WORDS[m["ord"].casefold()] for m in BARE_ORDINAL.finditer(query)
                     if ORDINAL_WORDS[m["ord"].casefold()] not in ordinals]
    if LAST_RECORDING.search(query) and scope_ids:
        ordinals.append(len(scope_ids))
    ordinals = list(dict.fromkeys(ordinals))
    out_of_range = [n for n in ordinals if n > len(scope_ids)]
    all_sources = {m["id"]: m for m in members}
    table = {sid: aliases(src) for sid, src in all_sources.items()}
    owners = {}
    for sid, grams in table.items():
        for gram in grams:
            owners.setdefault(gram, set()).add(sid)
    matched, ambiguous_grams = {}, []
    for gram in sorted({g for grams in table.values() for g in grams}, key=len, reverse=True):
        if not contains(words, gram):
            continue
        if len(gram) == 1 and not single_word_reference(query, gram[0]):
            continue
        if any(set(gram) <= set(longer) for longer in matched):
            continue
        owner = owners[gram]
        if len(owner) == 1:
            matched[gram] = next(iter(owner))
        elif len(gram) > 1 or gram[0].isalpha() and len(gram[0]) >= 4:
            ambiguous_grams.append(gram)
    named_any = list(dict.fromkeys(matched.values()))
    if ambiguous_grams and not named_any and PLURAL_OR_COMPARE.search(query):
        shared = set().union(*(owners[g] for g in ambiguous_grams))
        named_any = [m["id"] for m in members if m["id"] in shared]
        for gram in ambiguous_grams:
            matched.setdefault(gram, None)
    elif ambiguous_grams and not named_any and len(scope_ids) > 1 and any(
            len(owners[g] & set(scope_ids)) > 1 for g in ambiguous_grams):
        result.clarification = ("That recording name matches more than one recording. "
                                "Name the recording more specifically or choose it in the scope.")
        return result
    outside = [sid for sid in named_any if sid not in scope]
    if out_of_range or outside:
        result.clarification = ("The requested recording is outside this conversation's selected recordings. "
                                "Add it to the scope or ask about one of the selected recordings.")
        return result
    selected = [sid for sid in scope_ids if sid in named_any]
    for n in ordinals:
        sid = scope_ids[n - 1]
        if sid not in selected:
            selected.append(sid)
    if not selected:
        result.named = []
        return result
    result.explicit = True
    result.named = [sid for sid in scope_ids if sid in selected]
    cleaned = query
    for gram in matched:
        pattern = r"[\s\-_]*".join(re.escape(w) for w in gram)
        cleaned = re.sub(rf"(?i)\b(?:the\s+)?{pattern}\b(?:\s+{RECORDING_NOUN}s?)?", " the recording ", cleaned)
    if explicit:
        cleaned = EXPLICIT_ORDINAL.sub(" the recording ", cleaned)
        cleaned = BARE_ORDINAL.sub(" the recording ", cleaned)
    cleaned = LAST_RECORDING.sub(" the recording ", cleaned)
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", " ".join(cleaned.split()))
    result.query = cleaned or query
    return result
