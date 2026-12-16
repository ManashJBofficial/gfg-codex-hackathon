"""Typed execution boundary for conversation planning and evidence coverage."""
from dataclasses import asdict, dataclass
import re

from .clip_duration import ClipDuration, parse_clip_duration

OPERATORS = frozenset(("temporal", "search", "speech", "overview", "progression", "relationships",
                      "discovery", "stories", "reactions", "visual_comparison", "cross_comparison",
                      "clarify", "acoustic_event", "events", "episode_plan", "sequence", "occurrences"))
PERIODS = frozenset(("none", "beginning", "middle", "ending", "before", "after", "between", "clock", "range"))
PRIMARY = {
    "speech": ("transcript_fts", "transcript_dense"),
    "visual_comparison": ("ocr", "visual", "observations", "events"),
    "cross_comparison": ("transcript_fts", "transcript_dense", "ocr", "visual", "observations", "events"),
    "search": ("transcript_fts", "ocr", "visual", "observations", "events"),
    "temporal": ("native_interval", "transcript_fts", "visual"),
    "discovery": ("source_units", "observations", "events"),
    "stories": ("source_units", "transcript_fts"),
    "reactions": ("observations", "events", "ordered_frames"),
    "events": ("events", "observations", "source_units"),
    "episode_plan": ("source_units", "native_interval"),
    "sequence": ("events", "observations", "native_interval"),
    "occurrences": ("observations", "events", "transcript_fts", "visual"),
}


@dataclass(frozen=True)
class Operation:
    tool: str
    query: str
    part: str
    seconds: int
    span_seconds: int
    video: int
    targets: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw, source_count):
        values = tuple(raw.get(k, 0) for k in ("seconds", "span_seconds", "video"))
        tool, part, query = raw.get("tool"), raw.get("part"), raw.get("query")
        if (tool not in OPERATORS or part not in PERIODS or not isinstance(query, str)
                or not query.strip() or any(type(v) is not int or v < 0 for v in values)
                or values[2] > source_count or max(values[:2]) > 24*60*60):
            return None
        targets = raw.get("targets", ())
        if not isinstance(targets, (list, tuple)) or len(targets) > 4 or any(
            not isinstance(t, str) or not t.strip() for t in targets
        ):
            return None
        if tool == "temporal" and (part == "none" or part == "range" and not values[1]):
            return None
        if tool != "temporal" and part != "none":
            return None
        return cls(tool, query, part, *values, tuple(targets))

    def command(self):
        result = asdict(self)
        result["targets"] = list(self.targets)
        return result


@dataclass(frozen=True)
class QueryPlan:
    operations: tuple[Operation, ...]
    sources: tuple[str, ...]
    subject: str
    entities: tuple[str, ...]
    reference: tuple[str, int, int] | None
    modalities: tuple[str, ...]
    channels: tuple[str, ...]
    count: int
    verification: str
    clarification: bool
    clip_duration: ClipDuration | None = None

    @classmethod
    def build(cls, requests, sources, subject, entities, focus, speech, count):
        operations = tuple(op for raw in requests[:3] if (op := Operation.parse(raw, len(sources))))
        tasks = {op.tool for op in operations}
        reference = ((focus["video_id"], focus["start"], focus["end"])
                     if focus and focus["video_id"] in sources else None)
        modalities = ("audio_event",) if "acoustic_event" in tasks else (
            ("speech",) if tasks == {"speech"} and speech else ("visual", "speech") if speech else ("visual",))
        channels = tuple(dict.fromkeys(channel for item in operations for channel in PRIMARY.get(item.tool, ())))
        if not speech:
            channels = tuple(ch for ch in channels if not ch.startswith("transcript"))
        clip = parse_clip_duration(subject)
        return cls(operations, tuple(sources), subject, tuple(entities), reference, modalities, channels, clip.count if clip else count,
                   "per_target" if tasks & {"visual_comparison","cross_comparison"} else
                   "ordered_frames" if "reactions" in tasks else
                   "original_frame" if "temporal" in tasks and any(op.part=="clock" for op in operations) else
                   "cited_claim", "clarify" in tasks, clip)

    def sufficiency(self, rows, limited=False):
        if self.clarification:
            return "ambiguous"
        if self.modalities == ("audio_event",):
            return "unsupported_modality"
        if not rows:
            return "budget_exhausted" if limited else "missing"
        if self.clip_duration is not None and len(rows) < self.clip_duration.count:
            return "budget_exhausted" if limited else "insufficient"
        if self.verification == "per_target":
            labels = {row.get("comparison_target") for row in rows if row.get("evidence")}
            needed = {target for op in self.operations if op.tool in {"cross_comparison", "visual_comparison"}
                      for target in op.targets}
            if needed - labels or len({row["video_id"] for row in rows}) < min(2, len(self.sources)):
                return "insufficient"
        return "evidence_available"


RECORDING = r"(?:recordings?|sessions?|videos?|clips?)"


def project_comparison(query):
    """Produce lanes for explicit recording comparisons, leaving ordinary project search alone."""
    text = query.strip().rstrip("?")
    if re.search(r"\b"+RECORDING+r"\b", text, re.I):
        causal = re.search(r"\b(?:establish|show|confirm|prove)(?:\s+that)?\s+(.+?)"
                           r"\s+(?:led to|caused|resulted in|explains)\s+(.+)", text, re.I)
        if causal:
            return "causal", (causal[1], causal[2])
    shared_identity = re.search(r"^(?:are|were)\s+(.+?)\s+(?:confirmed to be|identified as|actually)\s+"
                                r"(?:the\s+)?same\s+(?:person|people|individual|entity|object)\b", text, re.I)
    if shared_identity:
        return "identity", (re.sub(r"\b(?:in|from|across)\s+(?:the\s+)?(?:two|both)\b", "in", shared_identity[1], flags=re.I),)
    which = re.search(r"\bwhich\s+"+RECORDING+r"\s+(.+?),?\s+and\s+which(?:\s+"+RECORDING+r")?\s+(.+)",text,re.I)
    if which:
        return "none", (which[1], which[2])
    # "Compare ... of the two recordings" has one shared subject and several source lanes.
    shared = re.search(r"\b(?:compare|contrast)\s+(.+?)\s+(?:of|in|across|between)\s+(?:the\s+)?(?:two|both|each)\s+"+RECORDING,text,re.I)
    if not shared:
        shared = re.search(r"\bhow\s+(?:do|did|does)\s+(.+?)\s+(?:of|in|across|between)\s+"
                           r"(?:the\s+)?(?:two|both|each)\s+"+RECORDING+r"\s+(?:differ|compare)\b", text, re.I)
    if shared:
        subject = shared[1].strip()
        if re.fullmatch(r"(?:what (?:happens?|happened|goes on|went on)|the (?:events|action))",
                        subject, re.I):
            return None
        return ("ending" if re.search(r"\b(?:ends?|endings?|closing|final)\b",subject,re.I) else "none"), (subject,)
    return None
