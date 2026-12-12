"""Isolated planner experiment. This module is never imported by the dashboard."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median, quantiles
from threading import Event
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "runtime"
DATA = ROOT / "tests" / "fixtures" / "phase1_planner_cases.json"
SUPPLEMENT = ROOT / "tests" / "fixtures" / "phase1_planner_supplement.json"
TARGETED = ROOT / "tests" / "fixtures" / "phase1_planner_targeted_retest.json"
PLANNING_SECONDS = 12
OUTPUT_TOKENS = 640
FIELDS = ("intent", "scope", "modality", "count", "timing")
INTENTS = ("overview", "search", "discovery", "editorial", "episode_plan", "compare", "follow_up", "clarify")
SCOPES = ("current", "selected", "project", "anchor")
MODALITIES = ("any", "visual", "speech", "audio", "mixed")
TIMING = ("at", "start", "end", "each_min", "each_max", "each_preferred",
          "total_min", "total_max", "total_preferred", "window_seconds")
REACH = ("whole_scope", "targeted", "anchor", "unspecified")
CHANNELS = ("observations", "events", "visual", "ordered_frames", "transcript_fts",
            "transcript_dense", "source_units", "native_interval", "audio_events")
SMOKE_IDS = ("plan-001", "plan-013", "plan-021", "plan-053", "plan-s01")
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


def plan_with_reasoner(reasoner, sources, query, context):
    """Adapter entry point using a caller-provisioned, authorized Reasoner.

    The benchmark passes only synthetic prompt text and synthetic conversation
    context. No frames, transcripts or retrieval results are requested.
    """
    from backend.reasoner import object_schema

    schema = object_schema(plan_fields())
    input_context = context | {"available_source_count": len(sources)}
    if context.get("anchor") and not context.get("evidence"):
        input_context["evidence"] = [{"source": 1, "interval": [30, 40], "summary": context["anchor"]}]
    prompt = (INSTRUCTIONS + "\nUse whole_scope for exhaustive or high-level discovery or summaries, "
              "targeted for specific subjects or time windows, and anchor for a prior cited moment. "
              "Choose distinct evidence channels needed by the request. A spoken mention cannot verify a visual "
              "action or an audible sound. Proposed channels do not imply that evidence exists or is indexed."
              "\nInput: " + json.dumps({"query": query, "context": input_context}, ensure_ascii=False))
    source, *rest = sources.values()
    return reasoner.infer(source, prompt, schema, transcript=False, limit=OUTPUT_TOKENS,
                          kind="conversation_plan", additional_sources=rest)


def canonical_example(schema):
    if schema["type"] == "object":
        return {name: canonical_example(child) for name, child in schema["properties"].items()}
    if schema["type"] == "array":
        return []
    return schema["default"]


def prototype_reasoner(settings, store):
    from backend.reasoner import Reasoner, example_value

    class PrototypeReasoner(Reasoner):
        def _prepare_payload(self, data, *, thinking=False):
            spec = data["response_format"]
            schema = spec["json_schema"]["schema"]
            super()._prepare_payload(data, thinking=thinking)
            message = data["messages"][0]
            old = json.dumps(example_value(schema))
            if not message["content"].endswith(old):
                raise RuntimeError("Prototype could not install its canonical schema example")
            message["content"] = message["content"][:-len(old)] + json.dumps(canonical_example(schema))

    return PrototypeReasoner(settings, store)


def sanitized_content(text):
    """Strip credential-like substrings. Never serialize the HTTP envelope or request."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"(?i)\b(?:Bearer\s+[^\s,\"}]+|sk-[A-Za-z0-9_-]{10,})", "[redacted]", text)
    return re.sub(r'(?i)("?(?:authorization|api[_-]?key|access[_-]?token|password|secret)"?\s*[:=]\s*)'
                  r'(?:"[^"\r\n]*"|[^\s,}]+)', r'\1"[redacted]"', text)[:16_384]


def normalize_response(value, query):
    """Resolve an omitted mode for explicit bounds without changing any durations."""
    validate_timing_values(value)
    normalized = value.copy()
    changes = []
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


def apply_runtime_scope(plan, sources, context, evidence, query, *, ready_channels=None):
    """Apply trusted source bounds and report execution readiness independently of intent."""
    allowed = list(sources)
    requested = plan["source_ordinals"]
    chosen = [allowed[n - 1] for n in requested if n <= len(allowed)] if requested else allowed
    scope = plan["scope"]
    if scope == "anchor" and plan["reference"]:
        index = evidence[plan["reference"] - 1]["source"] - 1
        anchored_source = set(allowed[index:index + 1])
        chosen = [source for source in chosen if source in anchored_source]
    elif context["scope"] == "current":
        scope = "current"
        chosen = [source for source in chosen if source == allowed[0]]
    elif context.get("selected_sources") and scope == "project":
        scope = "selected"
    if scope == "current":
        chosen = chosen[:1]

    relative = plan["timing"].get("relative")
    temporal = None
    if relative:
        position, seconds = relative
        priority = None
        if position in {"before", "after"}:
            if re.search(r"\b(?:immediat\w*|right (?:before|after)|just (?:before|after|afterward)|"
                         r"(?:few|couple of) seconds)\b", query, re.I):
                priority = "adjacent"
            elif position == "after" and re.search(r"\b(?:eventually|ultimately|later on|at some point)\b", query, re.I):
                priority = "later"
        temporal = {"position": position, "explicit_seconds": seconds, "priority": priority,
                    "reference": plan["reference"] or None}
    # Native acoustic-event retrieval is absent. The synthetic fixture has no media
    # readiness data. External callers must supply a trusted ready-channel set.
    channels = set(plan["channels"])
    supported = channels - {"audio_events"}
    ready = supported & set(ready_channels or ())
    unavailable = channels - supported
    requested_modalities = set(plan["required_modalities"])
    modality_blockers = requested_modalities & {"audio"}
    has_clip_constraints = any(key.startswith(("each_", "total_")) for key in plan["timing"])
    output_type = ("episode_outline" if plan["intent"] == "episode_plan" else
                   "clips" if plan["intent"] == "editorial" or has_clip_constraints else "findings")
    bounded = bool(relative or {"range", "at"} & plan["timing"].keys())
    return plan | {
        "model_scope": plan["scope"], "scope": scope, "source_ids": chosen,
        "effective_disposition": "scope_conflict" if not chosen else plan["effective_disposition"],
        "planning_facets": {"objective": plan["intent"], "retrieval_strategy": plan["reach"],
                            "eligible_timeline": "restricted" if bounded else "full_selected_sources",
                            "output": output_type,
                            "timeline": temporal or {"range": plan["timing"].get("range"), "at": plan["timing"].get("at")}},
        "execution_capabilities": {
            "supported_channels": sorted(supported), "unavailable_channels": sorted(unavailable),
            "ready_channels": sorted(ready), "readiness_known": ready_channels is not None,
            "required_modality_blockers": sorted(modality_blockers),
            "optional_unsupported_modalities": sorted(set(plan["optional_modalities"]) & {"audio"}),
        },
    }


def process_content(content, source_count, reference_count, *, query=""):
    diagnostic = {"json_parsed": False, "schema_valid": False, "semantic_valid": False,
                  "sanitized_provider_output": sanitized_content(content)}
    if not isinstance(content, str):
        diagnostic.update(stage="response_extraction", field="choices[0].message.content",
                          expected="string", actual_type=type(content).__name__, message="No response text")
        return None, diagnostic
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        diagnostic.update(stage="json", field="response", expected="JSON object", actual_type="str",
                          message=exc.msg, json_position=exc.pos)
        return None, diagnostic
    diagnostic["json_parsed"] = True
    try:
        schema_check(value, {"type": "object", "properties": plan_fields()})
        normalized, changes = normalize_response(value, query)
        diagnostic["normalization"] = changes
        plan = validate(normalized, source_count, reference_count)
    except PlanValidationError as exc:
        diagnostic |= exc.detail
        diagnostic["schema_valid"] = exc.detail["stage"] == "semantic"
        return None, diagnostic
    diagnostic.update(stage="validated", schema_valid=True, semantic_valid=True,
                      feasibility=plan["effective_disposition"], conflicts=plan["conflicts"])
    return plan, diagnostic


def run_prototype(fixture, sources, query, context):
    from backend.config import DATA_ROOT, ConfigurationError
    from backend.deadline import Budget
    from backend.reasoner import (BudgetExhausted, InvalidModelOutput, ModelError,
                                  ProviderAccountUnavailable, RateLimited)
    from backend.reasoner_errors import QueryStopped
    from backend.telemetry import Profile

    class ResponseCapture(Profile):
        raw = None
        finish = None

        def record(self, request, packet, response, elapsed, kind, **metadata):
            try:
                choice = response["choices"][0]
                self.finish = choice.get("finish_reason")
                self.raw = choice["message"]["content"]
            except (IndexError, KeyError, TypeError, AttributeError):
                self.raw = None

    capture = ResponseCapture()
    failure = None
    try:
        with capture.use(), Budget(perf_counter() + PLANNING_SECONDS, Event()).use():
            plan_with_reasoner(fixture.reasoner, sources, query, context)
    except (ModelError, ConfigurationError, QueryStopped) as exc:
        failure = exc
    evidence = context.get("evidence") or ([{"source": 1}] if context.get("anchor") else [])
    plan, diagnostic = process_content(capture.raw, len(sources), len(evidence), query=query)
    diagnostic["finish_reason"] = capture.finish if capture.finish in {"stop", "length", "content_filter"} else None
    if failure:
        diagnostic["adapter_error"] = sanitized_content(str(failure))
        if plan or not isinstance(failure, InvalidModelOutput):
            diagnostic.update(stage="adapter_output" if isinstance(failure, InvalidModelOutput) else "provider",
                              message=diagnostic["adapter_error"])
        plan = None
    if plan is None:
        return {"error": type(failure).__name__ if failure else "PlanValidationError",
                "diagnostic": diagnostic,
                "stop": isinstance(failure, (ProviderAccountUnavailable, RateLimited, BudgetExhausted, ConfigurationError))}
    plan = apply_runtime_scope(plan, sources, context, evidence, query)
    plan["historical"] = {name: plan[name] for name in FIELDS}
    plan["historical"]["timing"] = {k: plan["timing"][k] for k in ("at", "range", "each_min", "each_max", "total_max")
                                     if k in plan["timing"]}
    return {"plan": plan, "diagnostic": diagnostic}


def production_plan(query, context, sources, invoke=None):
    from backend.config import US
    from backend.conversational import (apply_visual_only, initial_planning, needs_comparison_sources,
                                        provider_plan, requested_count)
    from backend.evidence_plan import QueryPlan

    focus = (dict(video_id=next(iter(sources)), start=30 * US, end=40 * US,
                  text=context["anchor"], evidence=[]) if context.get("anchor") and not context.get("evidence") else None)
    commands, tool, compare, location, speech = initial_planning(query, focus, True)
    if needs_comparison_sources(query, tool, len(sources)):
        tool = "clarify"
        commands = [dict(tool=tool, query=query, part="none", seconds=0, span_seconds=0, video=0)]
    speech = apply_visual_only(query, speech)

    def build(requests):
        return QueryPlan.build(requests, sources, query, (), focus, speech, requested_count(query))

    if invoke is not None:
        commands = provider_plan(commands[:2], tool, location, compare, sources, build,
                                 query, focus, speech, False, invoke)
    return tool, build(commands[:2])


def historical_projection(tool, plan, context):
    """Reproduce the earlier projection for the unchanged 104-case score."""
    from backend.config import US

    intent = {"overview": "overview", "progression": "overview", "discovery": "discovery",
              "stories": "discovery", "reactions": "discovery", "speech": "search",
              "acoustic_event": "search", "search": "search", "temporal": "search", "causal": "search",
              "relationships": "search", "cross_comparison": "compare",
              "visual_comparison": "compare", "clarify": "clarify"}.get(tool)
    if plan.reference and any(op.part in {"before", "after"} or op.tool == "relationships"
                              for op in plan.operations):
        intent = "follow_up"
    if plan.clip_duration:
        intent = "editorial"
    modality = {("speech",): "speech", ("visual",): "visual", ("audio_event",): "audio",
                ("visual", "speech"): "mixed"}.get(plan.modalities)
    scope = "selected" if context.get("selected_sources") else context["scope"]
    if any(op.video for op in plan.operations):
        scope = "selected"
    if intent == "follow_up":
        scope = "anchor"
    clocks = [op.seconds for op in plan.operations if op.part == "clock"]
    timing = {"at": clocks[0]} if len(clocks) == 1 else {}
    clip = plan.clip_duration
    if clip:
        if clip.minimum_us:
            timing["each_min"] = clip.minimum_us / US
        if clip.maximum_us is not None:
            timing["each_max"] = clip.maximum_us / US
        if clip.region_start_us is not None:
            timing["range"] = [clip.region_start_us / US, clip.region_end_us / US]
        if clip.anchor_us is not None:
            timing["at"] = clip.anchor_us / US
    return dict(intent=intent, scope=scope, modality=modality,
                count=plan.count if intent in {"discovery", "editorial"} else None, timing=timing,
                operations=[{"tool": op.tool, "part": op.part, "seconds": op.seconds,
                             "span_seconds": op.span_seconds, "video": op.video} for op in plan.operations],
                channels=plan.channels, verification=plan.verification, requested_count=plan.count,
                clip_duration=clip.public() if clip else None)


def project_production_plan(tool, plan, context):
    """Score final typed operations. Preserve the initial dispatch separately."""
    from backend.config import US

    legacy = historical_projection(tool, plan, context)
    operations = plan.operations
    intents = {historical_projection(op.tool, plan, context)["intent"] for op in operations}
    intents.discard(None)
    intent = historical_projection(operations[0].tool, plan, context)["intent"] if operations else None
    eligible = set(plan.sources)
    effective = set().union(*(eligible if op.video == 0 else {plan.sources[op.video - 1]} for op in operations))
    anchored = bool(plan.reference and (
        any(op.part in {"before", "after"} for op in operations) or intent == "follow_up"))
    if anchored and all(op.part in {"before", "after"} for op in operations):
        effective &= {plan.reference[0]}
    scope = ("anchor" if anchored else "current" if effective == {"synthetic-1"} and len(eligible) == 1
             else "project" if effective == {"synthetic-1", "synthetic-2", "synthetic-3"}
             else "selected" if effective else None)
    requested_count = plan.count
    strategy_count = None
    if intent in {"discovery", "editorial"}:
        strategy_count = requested_count
        if not plan.clip_duration and any(op.tool == "discovery" for op in operations):
            if re.search(r"^\s*(?:please\s+)?(?:suggest|pick|recommend|find|give|select|propose|choose)"
                         r"(?:\s+me)?\s+(?:a|one)\s+(?:[\w-]+\s+){0,4}(?:clip|highlight|moment)\b",
                         plan.subject, re.I):
                strategy_count = 1
            elif strategy_count == 5 and re.search(r"\bcontrast\s+between\b", plan.subject, re.I):
                strategy_count = 2
    timing = dict(legacy["timing"])
    clip = plan.clip_duration
    if clip:
        if clip.region_part:
            timing["relative"] = ["beginning" if clip.region_part == "first" else "ending", clip.region_span_us / US]
        if clip.preferred_us:
            timing["each_preferred"] = clip.preferred_us / US
    for op in operations:
        if op.part in {"beginning", "ending", "before", "after"} and op.span_seconds:
            timing.setdefault("relative", [op.part, op.span_seconds])
    channels = set(plan.channels)
    available = {"audio" if modality == "audio_event" else modality for modality in plan.modalities}
    if plan.verification in {"ordered_frames", "original_frame"}:
        channels.add("ordered_frames")
    if "audio" in available:
        channels.add("audio_events")  # Declared by the acoustic operator. No acoustic verifier runs here.
    reach = ("anchor" if anchored else "targeted" if intent == "search" or timing.get("relative")
             else "whole_scope" if intent in {"overview", "discovery", "editorial"} else None)
    if (reach == "whole_scope" and intent in {"discovery", "editorial"} and
            re.search(r"\b(?:about|regarding|concerning)\b", plan.subject, re.I)):
        reach = "targeted"
    unsupported = ["combined_duration", "episode_plan", "flexible_count", "chronological", "scope_conflict",
                   "constraint_feasibility", "duration_modes",
                   "distinct_constraint", "specific_reference", "mandatory_mixed"]
    if not clip:
        unsupported.append("non_overlap")
    if clip and clip.error:
        strategy_count = None
        unsupported.append("duration_strategy")
    if "audio" in available:
        unsupported.append("acoustic_execution")
    return legacy | {
        "historical": {name: legacy[name] for name in FIELDS},
        "initial_tool": tool, "intent": intent, "equivalent_intents": sorted(intents),
        "scope": scope, "source_ids": sorted(effective), "reference": 1 if anchored else 0,
        "available_modalities": sorted(available), "excluded_modalities": sorted({"visual", "speech", "audio"} - available),
        "explicit_duration_count": plan.count if clip else None, "strategy_count": strategy_count,
        "timing": timing, "reach": reach, "channels": sorted(channels),
        "effective_disposition": ("clarify" if plan.clarification else "unsupported" if clip and clip.error else "plan"),
        "non_overlap": True if clip else None, "unsupported": unsupported,
    }


class PlannerFixture:
    """Use production consent and accounting on an isolated synthetic workspace."""

    def __init__(self, folder, cloud, *, prototype_only=False):
        from backend.config import DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, US

        self.sources = {}
        self.reasoner = None
        self.store = None
        for idx in range(1, 4):
            sid = f"synthetic-{idx}"
            self.sources[sid] = dict(id=sid, fingerprint=sid, duration=3600 * US)
        if cloud:
            from backend.reasoner import Reasoner
            from backend.store import Store
            from scripts.diagnose_day7_knowledge import api_key

            settings = Settings(database=folder / "planner.sqlite3", provider="deepseek",
                                reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                                reasoner_version=DEEPSEEK_VERSION, api_key=api_key(), timeout=12,
                                auto_index=False, ingest_reasoning=False, cloud_enabled=True,
                                cloud_modalities=("context",),
                                provider_daily_requests=int(os.getenv("VIDEO_PROVIDER_DAILY_REQUESTS", "1200")),
                                provider_daily_tokens=int(os.getenv("VIDEO_PROVIDER_DAILY_TOKENS", "12000000")))
            self.settings = settings
            self.store = Store(settings.database)
            with self.store.connect() as db:
                for source in self.sources.values():
                    sid = source["id"]
                    db.execute("""INSERT INTO source
                        (id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                         visual_version,encoder) VALUES (?,?,?,0,0,0,?,'[]',0,'synthetic','synthetic')""",
                               (sid, sid, sid, source["duration"]))
            self.store.set_workspace_cloud_consent(settings)
            self.reasoner = (prototype_reasoner(settings, self.store) if prototype_only else
                             Reasoner(settings, self.store))

    def scope(self, context):
        count = context.get("selected_sources", 1 if context["scope"] == "current" else 3)
        return dict(list(self.sources.items())[:count])

    def marker(self):
        if not self.store:
            return 0
        with self.store.connect() as db:
            return db.execute("SELECT coalesce(max(id),0) FROM provider_request").fetchone()[0]

    def usage_after(self, marker):
        if not self.store:
            return {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        with self.store.connect() as db:
            calls, input_tokens, output_tokens, reported, failed, pending = db.execute("""
                SELECT count(*),coalesce(sum(input_tokens),0),coalesce(sum(output_tokens),0),count(input_tokens),
                       coalesce(sum(status='failed'),0),coalesce(sum(status='pending'),0)
                FROM provider_request WHERE id>?""", (marker,)).fetchone()
        return dict(calls=calls, input_tokens=input_tokens, output_tokens=output_tokens, reported_calls=reported,
                    failed_calls=failed, pending_calls=pending)


def measure(call, fixture):
    from backend.config import ConfigurationError
    from backend.reasoner import BudgetExhausted, ModelError, ProviderAccountUnavailable, RateLimited
    from backend.reasoner_errors import QueryStopped

    marker = fixture.marker()
    started = perf_counter()
    try:
        plan = call()
        provider_error = plan.pop("provider_error", None)
        result = {"plan": plan}
        if provider_error:
            result["error"] = provider_error
    except (ValueError, ModelError, ConfigurationError, QueryStopped) as exc:
        result = {"error": type(exc).__name__,
                  "stop": isinstance(exc, (ProviderAccountUnavailable, RateLimited, BudgetExhausted, ConfigurationError))}
    return result | {"latency_ms": round((perf_counter() - started) * 1000, 3),
                     "usage": fixture.usage_after(marker)}


def score(rows, arm):
    fields = Counter()
    exact = 0
    usage = Counter()
    by_intent = defaultdict(Counter)
    eligible = Counter()
    latency = []
    failures = Counter()
    for row in rows:
        result = row[arm]
        if "latency_ms" in result:
            latency.append(result["latency_ms"])
        for k, value in result.get("usage", {}).items():
            if k in {"calls", "reported_calls", "input_tokens", "output_tokens"} and type(value) is int:
                usage[k] += value
        plan = result.get("plan", {})
        plan = plan.get("historical", plan)
        if "error" in result:
            failures[result["error"]] += 1
        applicable = set(FIELDS)
        if row["expected"]["count"] is None:
            applicable.remove("count")
        if row["expected"]["modality"] == "any":
            applicable.remove("modality")
        eligible.update(applicable)
        matches = {field for field in applicable if field in plan and plan[field] == row["expected"][field]}
        fields.update(matches)
        passed = matches == applicable
        exact += passed
        group = by_intent[row["expected"]["intent"]]
        group.update({"total": 1, "exact": int(passed)})
    return {"cases": len(rows), "exact": exact, "correct_fields": dict(fields), "eligible_fields": dict(eligible),
            "by_intent": dict(by_intent), "median_ms": median(latency) if latency else None,
            "p95_ms": quantiles(latency, n=100, method="inclusive")[94] if len(latency) > 1 else next(iter(latency), None),
            "usage": dict(usage), "failures": dict(failures)}


def requirements(case):
    expected = case["expected"]
    intent, modality = expected["intent"], expected["modality"]
    required = (["visual", "speech"] if modality == "mixed" else
                [] if modality == "any" else [modality])
    channels = {
        "visual": ["visual", "observations", "ordered_frames", "events", "ocr"],
        "speech": ["transcript_fts", "transcript_dense", "source_units"],
        "audio": ["audio_events"],
    }
    reach = {"overview": "whole_scope", "search": "targeted", "follow_up": "anchor"}.get(intent)
    checks = {"intent": [intent], "scope": expected["scope"]}
    if reach:
        checks["reach"] = reach
    if required:
        checks["required_modalities"] = required
        checks["channel_groups"] = [channels[k] for k in required]
    if expected["count"] is not None:
        checks["count"] = expected["count"]
    if expected["timing"]:
        checks["timing"] = expected["timing"]
    if intent == "follow_up":
        checks["reference"] = 1
    return checks | case.get("requirements", {})


def semantic_checks(case, plan, *, single_clip_equivalence=False):
    label = requirements(case)
    if not plan:
        return {key: "unavailable" for field, expected in label.items()
                for key in ([f"timing.{name}" for name in expected] if field == "timing" else [field])}
    unsupported = set(plan.get("unsupported", ()))
    intents = set(plan.get("equivalent_intents", ())) | {plan.get("intent")}
    available = set(plan.get("available_modalities", ())) | set(plan.get("required_modalities", ()))
    channels = set(plan.get("channels", ()))
    excluded = set(plan.get("excluded_modalities", ()))
    timing = plan.get("timing", {})
    disposition = plan.get("effective_disposition")
    status = lambda ok: "correct" if ok else "incorrect"
    result = {}
    for field, expected in label.items():
        if field == "intent":
            result[field] = ("unsupported" if expected == ["episode_plan"] and "episode_plan" in unsupported
                             else status(bool(intents.intersection(expected))))
        elif field == "required_modalities":
            result[field] = status(set(expected) <= available)
        elif field == "joint_modalities":
            result[field] = ("unsupported" if "mandatory_mixed" in unsupported
                             else status(set(expected) <= set(plan.get("required_modalities", ()))))
        elif field == "excluded_modalities":
            result[field] = status(set(expected) <= excluded)
        elif field == "channel_groups":
            result[field] = status(all(channels.intersection(group) for group in expected))
        elif field == "count":
            result[field] = ("unsupported" if "duration_strategy" in unsupported
                             else status(plan.get("strategy_count", plan.get("count")) == expected))
        elif field == "timing":
            for key, value in expected.items():
                missing = ((key.startswith("total_") and "combined_duration" in unsupported)
                           or (key.endswith("_mode") and "duration_modes" in unsupported))
                actual = timing.get(key)
                if (single_clip_equivalence and actual is None and label.get("count") == 1
                        and plan.get("strategy_count", plan.get("count")) == 1
                        and not plan.get("conflicts") and key.startswith(("total_", "each_"))):
                    prefix, suffix = key.split("_", 1)
                    other = "each" if prefix == "total" else "total"
                    mode_ok = (suffix == "mode" or timing.get(f"{other}_mode") ==
                               expected.get(f"{prefix}_mode", "strict"))
                    if mode_ok:
                        actual = timing.get(f"{other}_{suffix}")
                result[f"timing.{key}"] = "unsupported" if missing else status(actual == value)
        elif field == "disposition":
            capability = {"scope_conflict": "scope_conflict", "infeasible": "constraint_feasibility"}.get(expected)
            result[field] = ("unsupported" if capability in unsupported and disposition != expected
                             else status(disposition == expected))
        elif field == "scope":
            result[field] = status(plan.get("scope") in (expected if isinstance(expected, list) else [expected]))
        elif field == "source_ordinals":
            actual = plan.get(field)
            if actual is None:
                actual = [int(sid.rsplit("-", 1)[1]) for sid in plan.get("source_ids", ())]
            result[field] = status(sorted(actual) == sorted(expected))
        elif field == "reference":
            result[field] = ("unsupported" if expected > 1 and "specific_reference" in unsupported
                             else status(plan.get(field) == expected))
        else:
            capability = {"count_min": "flexible_count", "count_max": "flexible_count",
                          "distinct": "distinct_constraint"}.get(field, field)
            result[field] = ("unsupported" if capability in unsupported else status(plan.get(field) == expected))
    return result


def semantic_summary(rows, arm, *, single_clip_equivalence=False):
    fields, categories, failures, usage = defaultdict(Counter), defaultdict(Counter), Counter(), Counter()
    exact, timings, calls_timing = 0, [], []
    for row in rows:
        result = row.get(arm, {})
        if "latency_ms" in result:
            timings.append(result["latency_ms"])
        if result.get("usage", {}).get("calls") and "latency_ms" in result:
            calls_timing.append(result["latency_ms"])
        usage.update(result.get("usage", {}))
        if result.get("error"):
            failures[result["error"]] += 1
        checks = semantic_checks(row, result.get("plan"), single_clip_equivalence=single_clip_equivalence)
        result["semantic_checks"] = checks
        passed = all(value == "correct" for value in checks.values())
        exact += passed
        category = categories[row["category"]]
        category.update({"cases": 1, "semantic_exact": int(passed)})
        for field, value in checks.items():
            fields[field][value] += 1
            category[value] += 1
    constraints = Counter()
    for field, counts in fields.items():
        if field.startswith("timing.") or field in {"count", "count_min", "count_max", "distinct",
                                                   "chronological", "non_overlap", "disposition"}:
            constraints.update(counts)
    with_timing = sum(bool(requirements(row).get("timing")) for row in rows)
    total_checks = sum(sum(counts.values()) for counts in fields.values())
    correct_checks = sum(counts["correct"] for counts in fields.values())
    return {"cases": len(rows), "semantic_exact": exact, "fields": fields,
            "semantic_score": {"correct_checks": correct_checks, "total_checks": total_checks,
                               "percent": round(100 * correct_checks / total_checks, 2) if total_checks else None},
            "cases_with_explicit_timing": with_timing, "cases_without_explicit_timing": len(rows) - with_timing,
            "explicit_constraints": constraints, "categories": categories, "usage": usage,
            "unsupported_capabilities": {key: row["unsupported"] for key, row in fields.items() if row["unsupported"]},
            "acoustic_execution_unavailable": sum(
                "acoustic_execution" in row.get(arm, {}).get("plan", {}).get("unsupported", ()) for row in rows),
            "failures": failures, "median_ms": median(timings) if timings else None,
            "p95_ms": quantiles(timings, n=100, method="inclusive")[94] if len(timings) > 1 else next(iter(timings), None),
            "provider_case_median_ms": median(calls_timing) if calls_timing else None}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cases():
    original = json.loads(DATA.read_text(encoding="utf-8"))["cases"]
    supplemental = json.loads(SUPPLEMENT.read_text(encoding="utf-8"))["cases"]
    return [case | {"category": case["expected"]["intent"], "suite": "original"} for case in original] + [
        case | {"suite": "supplement"} for case in supplemental]


def run_arm(fixture, checkpoint, checkpoint_path, row, arm, call):
    if arm in row:
        return row[arm]
    inflight = checkpoint.get("inflight")
    if inflight and (inflight["case"], inflight["arm"]) == (row["id"], arm):
        usage = fixture.usage_after(inflight["marker"])
        if usage["calls"]:
            row[arm] = {"error": "InterruptedAfterReservation", "usage": usage}
            checkpoint["inflight"] = None
            save_json(checkpoint_path, checkpoint)
            return row[arm]
    checkpoint["inflight"] = {"case": row["id"], "arm": arm, "marker": fixture.marker()}
    save_json(checkpoint_path, checkpoint)
    row[arm] = measure(call, fixture)
    checkpoint["inflight"] = None
    save_json(checkpoint_path, checkpoint)
    return row[arm]


def prepare_resume(checkpoint):
    for row in checkpoint["rows"].values():
        for arm in ("production_cloud", "prototype"):
            result = row.get(arm)
            if not result or not result.get("stop"):
                continue
            row.setdefault("previous_stops", {})[arm] = result
            if result.get("usage", {}).get("calls"):
                row[arm] = result | {"stop": False}
            else:
                del row[arm]


def comparison_manifest():
    return {"suite_sha256": sha256(DATA.read_bytes() + SUPPLEMENT.read_bytes()).hexdigest(),
            "backend_sha256": {name: sha256((ROOT / "backend" / name).read_bytes()).hexdigest()
                               for name in ("conversational.py", "evidence_plan.py", "clip_duration.py", "reasoner.py")},
            "seconds_per_provider_call": PLANNING_SECONDS, "output_tokens_per_call": OUTPUT_TOKENS}


def compatible_baseline(path, cases, manifest):
    raw = path.read_bytes()
    baseline = json.loads(raw)
    if not baseline.get("complete") or any(baseline["comparison"].get(k) != v for k, v in manifest.items()):
        raise ValueError("Baseline is incomplete or its dataset, backend or provider budget fingerprint differs.")
    saved = baseline["rows"]
    if len(saved) != len(cases) or any(any(row.get(k) != case.get(k) for k in
            ("id", "query", "context", "expected", "requirements", "category", "suite"))
            or any(arm not in row for arm in ("deterministic", "production_cloud"))
            for row, case in zip(saved, cases)):
        raise ValueError("Baseline rows do not match the original evaluation cases and arms.")
    return baseline, sha256(raw).hexdigest()


def replay_captures(path, output):
    raw = path.read_bytes()
    data = json.loads(raw)
    comparison = comparison_manifest()
    if any(data.get("comparison", {}).get(key) != value for key, value in comparison.items()):
        raise ValueError("Capture dataset or production backend fingerprint changed")
    cases = {case["id"]: case for case in load_cases()}
    rows = []
    unsupported = Counter()
    for row in data["rows"]:
        case = cases[row["id"]]
        if any(row.get(k) != case.get(k) for k in ("query", "context", "expected", "requirements", "category")):
            raise ValueError(f"Saved case differs from the frozen label: {row['id']}")
        saved = row["prototype"]
        capture = saved.get("diagnostic", {})
        content = capture.get("sanitized_provider_output")
        context = case["context"]
        count = context.get("selected_sources", 1 if context["scope"] == "current" else 3)
        evidence = context.get("evidence") or ([{"source": 1}] if context.get("anchor") else [])
        plan, diagnostic = process_content(content, count, len(evidence), query=case["query"])
        if plan is not None and capture.get("adapter_error"):
            plan = None
            diagnostic.update(stage="adapter_output", message=capture["adapter_error"])
        if plan is not None:
            plan = apply_runtime_scope(plan, [f"synthetic-{i}" for i in range(1, count + 1)],
                                       context, evidence, case["query"])
            for key in ("unavailable_channels", "required_modality_blockers", "optional_unsupported_modalities"):
                unsupported.update(f"{key}:{item}" for item in plan["execution_capabilities"][key])
        corrected = {"diagnostic": diagnostic}
        if plan is None:
            corrected["error"] = "MissingCapture" if content is None else "ReplayValidationError"
        else:
            corrected["plan"] = plan
        rows.append(case | {"original": {k: saved[k] for k in ("plan", "error") if k in saved},
                            "normalized": corrected})
    if not rows or len({row["id"] for row in rows}) != len(rows) or (
            data.get("kind") == "prototype_full" and {row["id"] for row in rows} != cases.keys()):
        raise ValueError("Replay source has missing or repeated cases")
    original = semantic_summary(rows, "original")
    corrected = semantic_summary(rows, "normalized")
    equivalent = semantic_summary([row | {"alternative": row["normalized"].copy()} for row in rows],
                                  "alternative", single_clip_equivalence=True)
    changes = {}
    for name, current in corrected["categories"].items():
        previous = original["categories"][name]
        changes[name] = {"exact_delta": current["semantic_exact"] - previous["semantic_exact"],
                         "correct_check_delta": current.get("correct", 0) - previous.get("correct", 0),
                         "improved_checks": [], "regressed_checks": []}
    for row in rows:
        before = row["original"]["semantic_checks"]
        after = row["normalized"]["semantic_checks"]
        for key in before.keys() | after.keys():
            if before.get(key) == after.get(key):
                continue
            change = {"case": row["id"], "check": key, "from": before.get(key), "to": after.get(key)}
            if after.get(key) == "correct":
                changes[row["category"]]["improved_checks"].append(change)
            if before.get(key) == "correct":
                changes[row["category"]]["regressed_checks"].append(change)
    failures = [row["id"] for row in rows if "plan" not in row["normalized"]]
    save_json(output, {"source": path.name, "source_sha256": sha256(raw).hexdigest(),
                       "comparison": comparison, "replayed_cases": len(rows),
                       "validated_plans": len(rows) - len(failures), "remaining_validation_failures": failures,
                       "original_report_score": data.get("prototype_result", {}).get("semantic_score"),
                       "original": original, "corrected": corrected, "category_changes": changes,
                       "alternative_rubric": {"rule": "One explicitly requested clip can share equivalent per-clip and total bounds.",
                                              "results": equivalent},
                       "unsupported_execution": unsupported, "new_provider_calls": 0, "rows": rows})
    print(f"{len(rows) - len(failures)}/{len(rows)} captured responses validated. Report: {output}")
    return int(bool(failures))


def prototype_only(args, cases):
    manifest = comparison_manifest()
    baseline, baseline_hash = compatible_baseline(args.baseline, cases, manifest)
    implementation = sha256(Path(__file__).read_bytes()).hexdigest()
    identity = manifest | {"baseline_sha256": baseline_hash, "prototype_sha256": implementation}
    smoke_rows = {}
    if args.prototype_targeted:
        control = json.loads(TARGETED.read_bytes())
        by_id = {case["id"]: case for case in cases}
        cases = [by_id[sid] for sid in control["controls"]] + control["paraphrases"]
        if len(cases) > 8 or len({case["id"] for case in cases}) != len(cases):
            raise ValueError("The targeted retest permits at most eight distinct cases.")
        identity["targeted_sha256"] = sha256(TARGETED.read_bytes()).hexdigest()
    elif args.prototype_full:
        if not args.smoke_report:
            raise ValueError("A matching passed five-case smoke report is required before the full run.")
        smoke = json.loads(args.smoke_report.read_bytes())
        if (smoke.get("kind") != "prototype_smoke" or smoke.get("comparison") != identity
                or not smoke.get("smoke_passed") or tuple(r["id"] for r in smoke["rows"]) != SMOKE_IDS
                or any("plan" not in r.get("prototype", {}) for r in smoke["rows"])):
            raise ValueError("The smoke report does not match this implementation and baseline or did not pass.")
        smoke_rows = {r["id"]: r["prototype"] for r in smoke["rows"]}
    else:
        by_id = {case["id"]: case for case in cases}
        cases = [by_id[sid] for sid in SMOKE_IDS]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        raise ValueError("Use a simple new run name.")
    folder = DATA_ROOT / "video-reliability" / args.name
    folder.mkdir()
    os.environ["VIDEO_ACCEPTANCE_LEDGER"] = str(folder / "provider-ledger.sqlite3")
    os.environ.pop("VIDEO_ACCEPTANCE_ACCOUNTING_ONLY", None)
    fixture = PlannerFixture(folder, True, prototype_only=True)
    rows, previous_error, stop_reason = [], None, None
    smoke_ok = False
    try:
        for case in cases:
            row = case.copy()
            rows.append(row)
            if case["id"] in smoke_rows:
                row["prototype"] = smoke_rows[case["id"]] | {"reused_smoke": True}
                continue
            print(f"Prototype {len(rows)}/{len(cases)} {case['id']}", flush=True)
            marker = fixture.marker()
            start = perf_counter()
            try:
                result = run_prototype(fixture, fixture.scope(case["context"]), case["query"], case["context"])
            except KeyboardInterrupt:
                result = {"error": "Interrupted", "stop": True}
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                result = {"error": type(exc).__name__, "stop": True,
                          "diagnostic": {"stage": "runner", "message": sanitized_content(str(exc))}}
            row["prototype"] = result | {"usage": fixture.usage_after(marker),
                                         "latency_ms": round((perf_counter() - start) * 1000, 3)}
            save_json(folder / "checkpoint.json", {"comparison": identity, "rows": rows})
            if result.get("stop"):
                stop_reason = result["error"]
                break
            diagnostic = result["diagnostic"]
            signature = ((diagnostic["stage"], diagnostic.get("field"), diagnostic.get("message"))
                         if "error" in result else None)
            if args.prototype_smoke and signature and signature == previous_error:
                stop_reason = "repeated_response_processing_failure"
                break
            previous_error = signature
        smoke_ok = args.prototype_smoke and len(rows) == len(SMOKE_IDS) and all(
            "plan" in row["prototype"] for row in rows)
    finally:
        fixture.reasoner.close()
        for case in cases[len(rows):]:
            rows.append(case | {"prototype": {"error": "NotAttempted"}})
        result = semantic_summary(rows, "prototype") | {
            "historical_strict_exact": score([row for row in rows if row["suite"] == "original"], "prototype")}
        saved = {row["id"]: row for row in baseline["rows"]}
        matched = [saved[row["id"]] for row in rows if row["id"] in saved]
        baselines = {arm: semantic_summary(matched, arm) | {
            "historical_strict_exact": score([row for row in matched if row["suite"] == "original"], arm)}
            for arm in ("deterministic", "production_cloud", "prototype")}
        new_calls = sum(row["prototype"].get("usage", {}).get("calls", 0)
                        for row in rows if not row["prototype"].get("reused_smoke"))
        kind = ("prototype_targeted" if args.prototype_targeted else "prototype_smoke" if args.prototype_smoke
                else "prototype_full")
        save_json(args.output, {"kind": kind,
                   "comparison": identity, "baseline_file": args.baseline.name, "smoke_passed": smoke_ok,
                   "stop_reason": stop_reason, "planned_cases": len(cases), "new_provider_calls": new_calls,
                   "validated_plans": sum("plan" in row["prototype"] for row in rows),
                   "historical_reports_unchanged": True, "preserved_arm_results": baselines,
                   "prototype_result": result, "rows": rows})
    print(f"{sum('plan' in row['prototype'] for row in rows)}/{len(cases)} validated plans. Report: {args.output}")
    return int(not all("plan" in row["prototype"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Evaluate the local planner only")
    mode.add_argument("--cloud", action="store_true", help="Authorize paid text-only A/B on the synthetic suite")
    mode.add_argument("--prototype-smoke", action="store_true", help="Run the five-case paid prototype smoke")
    mode.add_argument("--prototype-full", action="store_true", help="Run only the prototype after a matching passed smoke")
    mode.add_argument("--prototype-targeted", action="store_true", help="Paid, eight-case maximum diagnostic retest")
    mode.add_argument("--replay", type=Path, help="Replay previously captured synthetic response text offline")
    parser.add_argument("--baseline", type=Path, default=DATA_ROOT / "video-reliability/phase1-planner-ab-v2.json")
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--name", default="phase1-planner", help="Fresh run name for the paid A/B")
    parser.add_argument("--resume", action="store_true", help="Continue this paid run without replaying saved arms")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "video-reliability" / "phase1-planner.json")
    args = parser.parse_args()
    if args.resume and not args.cloud:
        parser.error("--resume requires --cloud")
    cases = load_cases()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.prototype_smoke or args.prototype_full or args.prototype_targeted or args.replay:
        if args.output.exists() or args.output.resolve() in {
                path.resolve() for path in (args.baseline, args.smoke_report, args.replay) if path}:
            parser.error("Choose a new output filename. Existing reports are preserved.")
        try:
            if args.replay:
                return replay_captures(args.replay, args.output)
            return prototype_only(args, cases)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    folder = DATA_ROOT / "video-reliability" / args.name
    backend_hashes = {name: sha256((ROOT / "backend" / name).read_bytes()).hexdigest()
                      for name in ("conversational.py", "evidence_plan.py", "clip_duration.py", "reasoner.py")}
    manifest = {"suite_sha256": sha256(DATA.read_bytes() + SUPPLEMENT.read_bytes()).hexdigest(),
                "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "backend_sha256": backend_hashes,
                "seconds_per_provider_call": PLANNING_SECONDS, "output_tokens_per_call": OUTPUT_TOKENS}
    checkpoint_path = folder / "checkpoint.json"
    checkpoint = {"manifest": manifest, "rows": {}, "inflight": None}
    if args.cloud:
        if folder.parent != DATA_ROOT / "video-reliability" or not args.name.isascii() or not args.name.replace("-", "").isalnum():
            parser.error("Use a simple run name.")
        folder.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            if not checkpoint_path.is_file() or not (folder / "planner.sqlite3").is_file() or not (
                    folder / "provider-ledger.sqlite3").is_file():
                parser.error("Resume needs the original checkpoint and both provider accounting databases.")
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint["manifest"] != manifest:
                parser.error("Resume requires the same runner, suite and comparison settings.")
            prepare_resume(checkpoint)
        else:
            folder.mkdir()
        os.environ["VIDEO_ACCEPTANCE_LEDGER"] = str(folder / "provider-ledger.sqlite3")
        os.environ.pop("VIDEO_ACCEPTANCE_ACCOUNTING_ONLY", None)
    fixture = PlannerFixture(folder, args.cloud)
    from backend.deadline import Budget
    from backend.config import ConfigurationError
    from backend.reasoner import BudgetExhausted, ModelError, ProviderAccountUnavailable, RateLimited
    from backend.reasoner_errors import QueryStopped

    interrupted = False
    stop_reason = None
    execution_error = None
    try:
        for index, case in enumerate(cases, 1):
            query, context = case["query"], case["context"]
            sources = fixture.scope(context)
            row = checkpoint["rows"].setdefault(case["id"], case.copy())

            def invoke(prompt, schema, _tokens, kind):
                source, *rest = sources.values()
                with Budget(perf_counter() + PLANNING_SECONDS, Event()).use():
                    return fixture.reasoner.infer(source, prompt, schema, limit=OUTPUT_TOKENS, kind=kind,
                                                  additional_sources=rest)

            def current(online=False):
                try:
                    tool, plan = production_plan(query, context, sources, invoke if online else None)
                except (ProviderAccountUnavailable, RateLimited, BudgetExhausted, ConfigurationError):
                    raise
                except (ModelError, QueryStopped) as exc:
                    tool, plan = production_plan(query, context, sources)
                    return project_production_plan(tool, plan, context) | {"provider_error": type(exc).__name__}
                return project_production_plan(tool, plan, context)

            if "deterministic" not in row:
                row["deterministic"] = measure(current, fixture)
            if args.cloud:
                def prototype():
                    with Budget(perf_counter() + PLANNING_SECONDS, Event()).use():
                        result = validate(plan_with_reasoner(fixture.reasoner, sources, query, context),
                                          len(sources), len(context.get("evidence") or ([1] if context.get("anchor") else [])))
                    result["historical"] = {name: result[name] for name in FIELDS}
                    result["historical"]["timing"] = {
                        k: result["timing"][k] for k in ("at", "range", "each_min", "each_max", "total_max")
                        if k in result["timing"]}
                    allowed = list(sources)
                    if not result["source_ordinals"]:
                        chosen = allowed[:1] if result["scope"] == "current" else allowed
                        if result["scope"] == "anchor" and result["reference"]:
                            evidence = context.get("evidence") or [{"source": 1}]
                            index = evidence[result["reference"] - 1]["source"] - 1
                            chosen = allowed[index:index + 1]
                        result["source_ids"] = chosen
                    else:
                        result["source_ids"] = [allowed[n - 1] for n in result["source_ordinals"] if n <= len(allowed)]
                    return result

                for arm, call in (("production_cloud", lambda: current(True)), ("prototype", prototype)):
                    result = run_arm(fixture, checkpoint, checkpoint_path, row, arm, call)
                    if result.get("stop"):
                        stop_reason = result["error"]
                        break
                if stop_reason:
                    break
            if index % 10 == 0 or index == len(cases):
                print(f"Planner cases: {index}/{len(cases)}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        execution_error = type(exc).__name__
    finally:
        if fixture.reasoner:
            fixture.reasoner.close()
    rows = list(checkpoint["rows"].values())
    recorded_arms = ("deterministic", "production_cloud", "prototype") if args.cloud else ("deterministic",)
    full = sum(all(arm in row and not row[arm].get("stop") for arm in recorded_arms) for row in rows)
    arms = {}
    for arm in recorded_arms:
        available = [row for row in rows if arm in row]
        strict = score([row for row in available if row["suite"] == "original"], arm)
        arms[arm] = {"historical_strict_exact": strict, **semantic_summary(available, arm),
                     "missing": len(cases) - len(available),
                     "unavailable_plans": sum("plan" not in row[arm] for row in available)}
    report = {"labels": "draft developer expectations", "cases_expected": len(cases), "rows": rows,
              "comparison": manifest, "arm_results": arms, "complete": full == len(cases),
              "interrupted": interrupted, "stopped_at": checkpoint.get("inflight"), "stop_reason": stop_reason,
              "execution_error": execution_error, "cases_with_all_arms": full,
              "boundary": "Planning only. Proposed channels and scope do not establish retrieval coverage or answer correctness."}
    if fixture.reasoner:
        settings = fixture.settings
        report["provider_policy"] = {
            "workspace_daily_requests": settings.provider_daily_requests,
            "workspace_daily_tokens": settings.provider_daily_tokens,
            "isolated_acceptance_guard_enforced": True,
            "maximum_planner_calls_in_suite": len(cases) * 2,
        }
    save_json(args.output, report)
    print(args.output)
    if stop_reason:
        print(f"Provider stopped the comparison: {stop_reason}")
    if execution_error:
        print(f"Execution stopped: {execution_error}")
    return int(not report["complete"] or any(arm["failures"] for arm in arms.values()))


if __name__ == "__main__":
    raise SystemExit(main())
