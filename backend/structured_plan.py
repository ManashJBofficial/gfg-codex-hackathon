"""Shared structured query contract for production and the isolated planner."""
import re

INTENTS = ("overview", "search", "discovery", "editorial", "episode_plan", "compare", "follow_up", "clarify")
SCOPES = ("current", "selected", "project", "anchor")
MODALITIES = ("any", "visual", "speech", "audio", "mixed")
TIMING = ("at", "start", "end", "each_min", "each_max", "each_preferred",
          "total_min", "total_max", "total_preferred", "window_seconds")
REACH = ("whole_scope", "targeted", "anchor", "unspecified")
CHANNELS = ("observations", "events", "visual", "ordered_frames", "transcript_fts",
            "transcript_dense", "source_units", "native_interval", "audio_events")
INSTRUCTIONS = """Return a JSON plan, not an answer. Use search even for events that may be absent.
Use discovery for noteworthy moments, editorial for playable cuts, and episode_plan for a multi-part narrative.
Give required, optional and excluded modalities separately. Speech mentions cannot verify actions or sounds.
Use whole_scope for global context or broad discovery, targeted for specific topics or windows, anchor for
prior evidence. Use 1-based source_ordinals within the supplied sources for source restrictions and a
1-based reference to the supplied evidence. Empty source_ordinals means no additional restriction.
Use count for an exact requested count or count_min/count_max for a range. Zero is unspecified.
Use seconds and -1 for unspecified time. Use at for a clock, start/end for an absolute interval, or
window_position for a relative interval. Supply window_seconds only if the request gives a numerical span.
Use each_* for individual clip lengths
and total_* for combined duration. The preferred value is a target; bounds are strict when explicitly
stated and approximate only when the user says so. Use each_mode and total_mode accordingly.
Use -1 in every unused timing field, including unused bounds within a strict duration group.
Use 0 only for an actual time zero or an explicit duration of zero. Never use null or omit a key.
Keep per-clip bounds separate from the runtime of the complete set. Use the supplied source selection.
For visual discovery or an episode outline, leave unrequested speech optional.
Preserve conflicting constraints, including unavailable sources. Set disposition to clarify for unresolved
ambiguity, scope_conflict for conflicting source selection, infeasible for incompatible numerical bounds,
or plan otherwise. Preserve requirements for distinct events, chronological order and non-overlap.
Use false for unspecified requirements. Never guess an evidence result."""


def plan_fields():
    from backend.reasoner import array_of, choice

    integer = {"type": "integer", "default": 0}
    boolean = choice([True, False], kind="boolean") | {"default": False}
    modality = array_of(choice(["visual", "speech", "audio"]), 3)
    return {"intent": choice(list(INTENTS)) | {"default": "clarify"},
            "scope": choice(list(SCOPES)) | {"default": "current"},
            "required_modalities": modality, "optional_modalities": modality, "excluded_modalities": modality,
            "reach": choice(list(REACH)) | {"default": "unspecified"},
            "channels": array_of(choice(list(CHANNELS)), len(CHANNELS)),
            "source_ordinals": array_of(integer, 3), "reference": integer,
            "count": integer, "count_min": integer, "count_max": integer,
            "window_position": choice(["none", "beginning", "ending", "before", "after"]) | {"default": "none"},
            "each_mode": choice(["none", "strict", "approximate"]) | {"default": "none"},
            "total_mode": choice(["none", "strict", "approximate"]) | {"default": "none"},
            "distinct": boolean, "chronological": boolean, "non_overlap": boolean,
            "disposition": choice(["plan", "clarify", "infeasible", "scope_conflict"]) | {"default": "clarify"},
            **dict.fromkeys(TIMING, {"type": "integer", "default": -1})}


class PlanValidationError(ValueError):
    def __init__(self, stage, field, expected, actual, message):
        super().__init__(message)
        self.detail = {"stage": stage, "field": field, "expected": expected,
                       "actual_type": type(actual).__name__, "message": message}


def schema_check(value, schema, path="response"):
    kind = schema["type"]
    actual_kind = {"object": dict, "array": list, "integer": int, "boolean": bool, "string": str}[kind]
    if type(value) is not actual_kind:
        raise PlanValidationError("schema", path, kind, value, f"{path} must be {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise PlanValidationError("schema", path, kind, value, f"{path} must use an allowed value")
    if kind == "object":
        fields = schema["properties"]
        for key, child in fields.items():
            if key not in value:
                raise PlanValidationError("schema", f"{path}.{key}", child["type"], None,
                                          "Required field missing")
            schema_check(value[key], child, f"{path}.{key}")
        if value.keys() - fields.keys():
            raise PlanValidationError("schema", path, kind, value, "Unexpected fields")
    if kind == "array":
        if len(value) > schema.get("maxItems", len(value)):
            raise PlanValidationError("schema", path, kind, value, "Array exceeds schema maximum")
        for index, item in enumerate(value):
            schema_check(item, schema["items"], f"{path}[{index}]")


def validate_timing_values(plan):
    for field in TIMING:
        value = plan[field]
        if not -1 <= value <= 604800:
            raise PlanValidationError("semantic", f"response.{field}", "integer -1..604800",
                                      value, "Invalid timing value")
        if value == 0 and field in {"each_max", "each_preferred", "total_max", "total_preferred"}:
            raise PlanValidationError("semantic", f"response.{field}", "-1 or positive duration",
                                      value, "Maximum and preferred durations must be positive")


def validate(plan, source_count=3, reference_count=0):
    schema_check(plan, {"type": "object", "properties": plan_fields()})
    validate_timing_values(plan)

    def reject(field, expected, message):
        raise PlanValidationError("semantic", f"response.{field}", expected, plan.get(field), message)

    for k in ("count", "count_min", "count_max"):
        if not 0 <= plan[k] <= 1000:
            reject(k, "integer 0..1000", "Invalid result count")
    for k in ("channels", "required_modalities", "optional_modalities", "excluded_modalities", "source_ordinals"):
        if len(plan[k]) != len(set(plan[k])):
            reject(k, "array of unique values", f"Duplicate {k}")
    if any(set(plan[a]) & set(plan[b]) for a, b in (
        ("required_modalities", "optional_modalities"), ("required_modalities", "excluded_modalities"),
        ("optional_modalities", "excluded_modalities"),
    )):
        reject("required_modalities", "modalities disjoint from optional and excluded", "Modalities overlap")
    if any(not 1 <= item <= 1000 for item in plan["source_ordinals"]):
        reject("source_ordinals", "positive source ordinals", "Invalid source ordinal")
    if not 0 <= plan["reference"] <= reference_count:
        reject("reference", f"integer 0..{reference_count}", "Invalid evidence reference")
    timing = {k: plan[k] for k in TIMING if plan[k] != -1}
    problems = []
    if ("start" in timing) != ("end" in timing):
        reject("end" if "start" in timing else "start", "both endpoints or neither", "Range requires both endpoints")
    if {"start", "end"} <= timing.keys():
        timing["range"] = [timing.pop("start"), timing.pop("end")]
        if timing["range"][0] >= timing["range"][1]:
            problems.append("source_interval")
    position = plan["window_position"]
    if timing.get("window_seconds") == 0 or (position == "none" and "window_seconds" in timing):
        reject("window_seconds", "positive span with position, or -1", "A numerical span requires a relative position")
    if position != "none":
        timing["relative"] = [position, timing.pop("window_seconds", None)]
    if "at" in timing and "range" in timing and not timing["range"][0] <= timing["at"] <= timing["range"][1]:
        problems.append("clock_outside_range")
    for prefix in ("each", "total"):
        bounds = {key: timing[f"{prefix}_{key}"] for key in ("min", "max", "preferred")
                  if f"{prefix}_{key}" in timing}
        mode = plan[f"{prefix}_mode"]
        if bool(bounds) != (mode != "none"):
            reject(f"{prefix}_mode", "none iff all group fields are -1", "Duration mode must match specified duration")
        lower, upper = bounds.get("min", 0), bounds.get("max", float("inf"))
        if lower > upper or (mode == "strict" and not lower <= bounds.get("preferred", lower) <= upper):
            problems.append(f"{prefix}_duration")
        if bounds:
            timing[f"{prefix}_mode"] = mode
    count, minimum, maximum = (plan[k] or None for k in ("count", "count_min", "count_max"))
    min_count = max(minimum or 1, count or 1)
    max_count = min(maximum or 1000, count or 1000)
    if min_count > max_count:
        problems.append("count_bounds")
    each_min = timing.get("each_min", timing.get("each_preferred", 0)) if plan["each_mode"] == "strict" else 0
    each_max = timing.get("each_max", timing.get("each_preferred", float("inf"))) if plan["each_mode"] == "strict" else float("inf")
    total_min = timing.get("total_min", timing.get("total_preferred", 0)) if plan["total_mode"] == "strict" else 0
    total_max = timing.get("total_max", timing.get("total_preferred", float("inf"))) if plan["total_mode"] == "strict" else float("inf")
    if min_count * each_min > total_max or max_count * each_max < total_min:
        problems.append("combined_duration")
    relative_span = timing.get("relative", [None, None])[1]
    span = min(timing["range"][1] - timing["range"][0] if "range" in timing else float("inf"),
               relative_span if relative_span is not None else float("inf"))
    if plan["non_overlap"] and min_count * each_min > span:
        problems.append("interval_capacity")
    blocked_sources = any(item > source_count for item in plan["source_ordinals"])
    resolved = ("scope_conflict" if blocked_sources else "infeasible" if problems else
                "clarify" if position in {"before", "after"} and not plan["reference"] else plan["disposition"])
    if not problems and not blocked_sources and resolved in {"infeasible", "scope_conflict"}:
        resolved = "unsubstantiated"
    required = set(plan["required_modalities"])
    modality = "mixed" if len(required) > 1 else next(iter(required), "any")
    return plan | {"count": count, "count_min": minimum, "count_max": maximum, "timing": timing,
                   "modality": modality, "effective_disposition": resolved, "conflicts": problems,
                   "blocked_sources": blocked_sources}


def normalize_response(value, query):
    """Resolve harmless provider aliases and an omitted duration mode."""
    validate_timing_values(value)
    normalized = value.copy()
    changes = []
    aliases = {
        "scope": {"all": "project", "both": "project", "project-wide": "project",
                  "collection": "project", "video": "current", "single": "current",
                  "recording": "current", "selection": "selected", "selected_videos": "selected",
                  "citation": "anchor", "prior": "anchor"},
        "intent": {"comparison": "compare", "compare_recordings": "compare", "followup": "follow_up",
                   "summary": "overview", "summarize": "overview", "moments": "discovery",
                   "moment_discovery": "discovery", "highlights": "editorial", "episode": "episode_plan",
                   "event_search": "search", "question": "search", "lookup": "search"},
        "reach": {"global": "whole_scope", "full": "whole_scope", "entire": "whole_scope",
                  "specific": "targeted", "local": "targeted", "any": "unspecified"},
        "window_position": {"start": "beginning", "opening": "beginning", "end": "ending",
                            "closing": "ending", "mid": "none"},
        "disposition": {"ok": "plan", "proceed": "plan", "valid": "plan", "question": "clarify",
                        "ambiguous": "clarify", "impossible": "infeasible", "conflict": "infeasible",
                        "scope": "scope_conflict"},
    }
    for field, mapping in aliases.items():
        key = normalized.get(field)
        if isinstance(key, str) and key.casefold() in mapping:
            target = mapping[key.casefold()]
            if target != key:
                normalized[field] = target
                changes.append({"field": field, "from": key, "to": target, "reason": "provider_alias"})
    approximate = re.search(r"\b(?:about|around|roughly|approximately|give or take|more or less)\s+(?:a\b|\d|"
                            r"(?:one|two|three|four|five|six|seven|eight|nine|ten|half)\b)", query, re.I)
    for prefix in ("each", "total"):
        field = f"{prefix}_mode"
        lower, upper, preferred = (value[f"{prefix}_{bound}"] for bound in ("min", "max", "preferred"))
        if value[field] != "none" or approximate or max(lower, upper) <= 0:
            continue
        floor = max(0, lower)
        ceiling = upper if upper != -1 else float("inf")
        if floor <= ceiling and (preferred == -1 or floor <= preferred <= ceiling):
            normalized[field] = "strict"
            changes.append({"field": field, "from": "none", "to": "strict", "reason": "explicit_bounds"})
    return normalized, changes
