"""Structured video understanding based exclusively on persisted text observations."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from time import perf_counter, time

from .config import ConfigurationError, US, encode
from .reasoner import (InvalidModelOutput, StructuredOutputLimit, TemporaryProviderError,
                       array_of, invalid_field, object_schema, short_text, trim_lists)
from .telemetry import Profile

INTEGER = {"type": "integer"}

# The persisted final overview contract remains backwards compatible with all
# downstream consumers (chapters, notable moments, uncertainties and questions).
CHAPTER = object_schema(dict(end_observation=INTEGER, title=short_text(100), description=short_text(550),
                             activities=array_of(short_text(145), 6), highlights=array_of(INTEGER, 5),
                             uncertainty=short_text(250)))
OVERVIEW = object_schema(dict(title=short_text(140), overview=short_text(2100),
                              activities=array_of(short_text(220), 9), chapters=array_of(CHAPTER, 16),
                              notable=array_of(INTEGER, 12), uncertainties=array_of(short_text(260), 8),
                              questions=array_of(object_schema(dict(question=short_text(160),
                                                                    observation=INTEGER)), 8)))

# Bounded intermediate schemas. Every value valid under FINAL_OVERVIEW is also
# valid under OVERVIEW; intermediate digests keep observation numbers global so
# references survive hierarchical reduction and merging.
DIGEST_CHAPTER = object_schema(dict(
    end_observation=INTEGER, title=short_text(90), description=short_text(340),
    activities=array_of(short_text(90), 3), highlights=array_of(INTEGER, 3),
    uncertainty=short_text(150)))
DIGEST = object_schema(dict(
    title=short_text(120), overview=short_text(750), activities=array_of(short_text(110), 4),
    chapters=array_of(DIGEST_CHAPTER, 4), notable=array_of(INTEGER, 4),
    uncertainties=array_of(short_text(150), 3),
    questions=array_of(object_schema(dict(question=short_text(120), observation=INTEGER)), 3)))
REDUCE_CHAPTER = object_schema(dict(
    end_observation=INTEGER, title=short_text(100), description=short_text(360),
    activities=array_of(short_text(90), 3), highlights=array_of(INTEGER, 3),
    uncertainty=short_text(140)))
REDUCE = object_schema(dict(
    title=short_text(140), overview=short_text(750), activities=array_of(short_text(120), 5),
    chapters=array_of(REDUCE_CHAPTER, 6), notable=array_of(INTEGER, 6),
    uncertainties=array_of(short_text(140), 4),
    questions=array_of(object_schema(dict(question=short_text(120), observation=INTEGER)), 4)))
FINAL_CHAPTER = object_schema(dict(
    end_observation=INTEGER, title=short_text(100), description=short_text(320),
    activities=array_of(short_text(80), 2), highlights=array_of(INTEGER, 3),
    uncertainty=short_text(130)))
FINAL_OVERVIEW = object_schema(dict(
    title=short_text(140), overview=short_text(1200), activities=array_of(short_text(120), 6),
    chapters=array_of(FINAL_CHAPTER, 10), notable=array_of(INTEGER, 10),
    uncertainties=array_of(short_text(140), 5),
    questions=array_of(object_schema(dict(question=short_text(120), observation=INTEGER)), 5)))

OVERVIEW_CHECKPOINT_VERSION = 1
SINGLE_MAX_OBSERVATIONS = 12
SINGLE_MAX_BYTES = 7000
BATCH_MAX_OBSERVATIONS = 24
BATCH_MAX_BYTES = 14000
DIGEST_LIMIT = 2800
REDUCTION_LIMIT = 3200
FINAL_LIMIT = 4400
REDUCTION_GROUP_ITEMS = 4
REDUCTION_GROUP_BYTES = 16000
FINAL_MAX_UNITS = 6
FINAL_MAX_BYTES = 40000
MAX_REDUCTION_LEVELS = 8
MAX_FINAL_ROUNDS = 2

_STOPPED = ContextVar("overview_stopped", default=None)
_PROGRESS = ContextVar("overview_progress", default=None)


class OverviewRecoveryError(TemporaryProviderError):
    """Bounded adaptive overview attempts failed; the job may retry automatically."""


@contextmanager
def overview_runtime(*, stopped=None, progress=None):
    """Thread-safe interruption and progress context for ingestion-owned overviews."""
    stopped_token = _STOPPED.set(stopped)
    progress_token = _PROGRESS.set(progress)
    try:
        yield
    finally:
        _STOPPED.reset(stopped_token)
        _PROGRESS.reset(progress_token)


def compact_observation(row, number):
    body = row["body"]
    return [number, round(row["start"] / US, 1), round(row["end"] / US, 1),
            body["environment"], body["visible_entities"], body["activities"],
            body.get("events", []), body["state_changes"], body["progression"], body["uncertainty"]]


def reference(row):
    return dict(id=row["id"], start=row["start"], end=row["end"])


def _number(value):
    return int(value) if isinstance(value, str) and value.isascii() and value.isdigit() else value


def _normalize_segmented(value, schema, chapter_schema):
    if not isinstance(value, dict):
        return value

    def fields(item, spec):
        if not isinstance(item, dict):
            return item
        return {name: item[name] for name in spec["properties"] if name in item}

    value = fields(value, schema)
    if isinstance(value.get("chapters"), list):
        chapters = []
        for item in value["chapters"]:
            if isinstance(item, dict):
                end = item.get("end_observation", item.get("end", item.get("last_observation")))
                chapter = fields(item, chapter_schema)
                chapter["end_observation"] = _number(end)
                chapter.setdefault("activities", [])
                chapter.setdefault("uncertainty", "")
                chapter.setdefault("highlights", [])
                highlights = chapter.get("highlights")
                chapter["highlights"] = ([_number(number) for number in highlights]
                                          if isinstance(highlights, list) else highlights)
                chapters.append(chapter)
            else:
                chapters.append(item)
        value["chapters"] = chapters
    if isinstance(value.get("notable"), list):
        value["notable"] = [_number(number) for number in value["notable"]]
    if isinstance(value.get("questions"), list):
        questions = []
        for item in value["questions"]:
            if isinstance(item, dict) and "question" in item and "observation" in item:
                questions.append({"question": item["question"], "observation": _number(item["observation"])})
        value["questions"] = questions
    return trim_lists(value, schema, keep={"chapters"}) | (
        {"chapters": [trim_lists(chapter, chapter_schema) for chapter in value["chapters"]]}
        if isinstance(value.get("chapters"), list) else {})


def normalize_overview(value):
    return _normalize_segmented(value, OVERVIEW, CHAPTER)


def _validate_segmented(output, schema, chapter_schema, start_observation, end_observation, label):
    output = _normalize_segmented(output, schema, chapter_schema)
    if field := invalid_field(output, schema):
        raise InvalidModelOutput(f"{label} failed the structured evidence contract at {field}.")
    if not isinstance(output.get("overview"), str) or not output["overview"].strip():
        raise InvalidModelOutput(f"{label} returned an empty overview.")
    chapters = output["chapters"]
    ends = [chapter["end_observation"] for chapter in chapters]
    if (not ends or ends[-1] != end_observation or sorted(set(ends)) != ends
            or ends[0] <= start_observation):
        raise InvalidModelOutput(
            f"{label} chapters did not partition observations {start_observation + 1}-{end_observation}.")

    def inside(number):
        return type(number) is int and start_observation < number <= end_observation

    previous = start_observation
    for chapter in chapters:
        end = chapter["end_observation"]
        if any(not (previous < number <= end) for number in chapter["highlights"]):
            raise InvalidModelOutput(f"{label} chapter highlights must lie inside their chapter.")
        previous = end
    if any(not inside(number) for number in output["notable"]):
        raise InvalidModelOutput(f"{label} cited an unknown observation in notable.")
    if any(not inside(item["observation"]) for item in output["questions"]):
        raise InvalidModelOutput(f"{label} cited an unknown observation in questions.")
    return output


def validate_final_storage(output, observation_count):
    return _validate_segmented(output, OVERVIEW, CHAPTER, 0, observation_count, "Overview")


def validate_final_model_output(output, observation_count):
    output = normalize_overview(output)
    if field := invalid_field(output, FINAL_OVERVIEW):
        raise InvalidModelOutput(f"Model output failed the structured evidence contract at {field}.")
    return validate_final_storage(output, observation_count)


def _clip(text, limit):
    value = " ".join((text or "").split())
    if len(value) <= limit:
        return value
    cut = value[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") or value[:limit]


def _unique_texts(values, limit, count):
    result = []
    for value in values:
        if not isinstance(value, str):
            continue
        text = _clip(value, limit)
        if text and text not in result:
            result.append(text)
            if len(result) >= count:
                break
    return result


def _unique_numbers(values, low, high, limit):
    result = []
    for value in values:
        if type(value) is int and low < value <= high and value not in result:
            result.append(value)
            if len(result) >= limit:
                break
    return result


def _assemble_digest(units, start_index, end_index, schema, chapter_schema):
    """Deterministic bounded merge of already validated digests (no provider call)."""
    properties = schema["properties"]
    chapter_properties = chapter_schema["properties"]
    title = _clip(units[0]["digest"].get("title", ""), properties["title"]["maxLength"]) or "Visual overview"
    overview = _clip(" ".join(unit["digest"].get("overview", "") for unit in units),
                     properties["overview"]["maxLength"]) or "Chronological visual overview."
    activities = _unique_texts(
        [value for unit in units for value in unit["digest"].get("activities", [])],
        properties["activities"]["items"]["maxLength"], properties["activities"]["maxItems"])
    title_limit = chapter_properties["title"]["maxLength"]
    description_limit = chapter_properties["description"]["maxLength"]
    activity_limit = chapter_properties["activities"]["items"]["maxLength"]
    activity_count = chapter_properties["activities"]["maxItems"]
    highlight_count = chapter_properties["highlights"]["maxItems"]
    uncertainty_limit = chapter_properties["uncertainty"]["maxLength"]
    chapters = []
    for unit in units:
        for chapter in unit["digest"].get("chapters", []):
            chapters.append({
                "end_observation": chapter["end_observation"],
                "title": _clip(chapter.get("title", ""), title_limit),
                "description": _clip(chapter.get("description", ""), description_limit),
                "activities": _unique_texts(chapter.get("activities", []), activity_limit, activity_count),
                "highlights": _unique_numbers(chapter.get("highlights", []), 0, chapter["end_observation"],
                                              highlight_count),
                "uncertainty": _clip(chapter.get("uncertainty", ""), uncertainty_limit),
            })
    if not chapters:
        chapters = [{
            "end_observation": end_index, "title": title,
            "description": _clip(overview, description_limit), "activities": activities[:activity_count],
            "highlights": [], "uncertainty": "",
        }]
    max_chapters = properties["chapters"]["maxItems"]
    if len(chapters) > max_chapters:
        total = len(chapters)
        grouped = [chapters[(index * total) // max_chapters:(index + 1) * total // max_chapters]
                   for index in range(max_chapters)]
        merged = []
        previous = start_index
        for group in grouped:
            if not group:
                continue
            end = group[-1]["end_observation"]
            highlights = []
            for chapter in group:
                for number in chapter["highlights"]:
                    if previous < number <= end and number not in highlights:
                        highlights.append(number)
            merged.append({
                "end_observation": end,
                "title": _clip(group[0]["title"], title_limit),
                "description": _clip("; ".join(dict.fromkeys(chapter["description"] for chapter in group
                                                             if chapter["description"])), description_limit),
                "activities": _unique_texts([value for chapter in group for value in chapter["activities"]],
                                             activity_limit, activity_count),
                "highlights": highlights[:highlight_count],
                "uncertainty": _clip("; ".join(dict.fromkeys(chapter["uncertainty"] for chapter in group
                                                             if chapter["uncertainty"])), uncertainty_limit),
            })
            previous = end
        chapters = merged
    questions = []
    seen_questions = set()
    for unit in units:
        for item in unit["digest"].get("questions", []):
            observation = item.get("observation")
            if not (type(observation) is int and start_index < observation <= end_index):
                continue
            question = _clip(item.get("question", ""), properties["questions"]["items"]["properties"]["question"]["maxLength"])
            if question and (question, observation) not in seen_questions:
                seen_questions.add((question, observation))
                questions.append({"question": question, "observation": observation})
                if len(questions) >= properties["questions"]["maxItems"]:
                    break
        if len(questions) >= properties["questions"]["maxItems"]:
            break
    return {
        "title": title,
        "overview": overview,
        "activities": activities,
        "chapters": chapters,
        "notable": _unique_numbers([number for unit in units for number in unit["digest"].get("notable", [])],
                                   start_index, end_index, properties["notable"]["maxItems"]),
        "uncertainties": _unique_texts(
            [value for unit in units for value in unit["digest"].get("uncertainties", [])],
            properties["uncertainties"]["items"]["maxLength"], properties["uncertainties"]["maxItems"]),
        "questions": questions,
    }


def _compact_digest(record):
    digest = record["digest"]
    return {
        "start_observation": record["start_observation"],
        "end_observation": record["end_observation"],
        "start_seconds": round(record["start"] / US, 1),
        "end_seconds": round(record["end"] / US, 1),
        "title": digest["title"],
        "overview": digest["overview"],
        "activities": digest["activities"],
        "chapters": digest["chapters"],
        "notable": digest["notable"],
        "uncertainties": digest["uncertainties"],
        "questions": digest["questions"],
    }


def _plan_batches(rows, max_observations, max_bytes):
    plan, start, size = [], 0, 0
    for index, row in enumerate(rows):
        observation_size = len(encode(compact_observation(row, index + 1)).encode("utf-8"))
        if index > start and (index - start >= max_observations or size + observation_size > max_bytes):
            plan.append([start, index])
            start, size = index, 0
        size += observation_size
    if start < len(rows):
        plan.append([start, len(rows)])
    return plan


def _checkpoint_identity(source, rows, reasoner):
    signature = sha256(encode([[row["id"], row["start"], row["end"]] for row in rows]).encode("utf-8")).hexdigest()
    return {
        "source_id": source["id"],
        "context_version": source.get("context_version") or "",
        "source_fingerprint": source.get("fingerprint"),
        "duration": source.get("duration"),
        "reasoning_model": getattr(reasoner.settings, "reasoner_model", None),
        "observation_count": len(rows),
        "observation_signature": signature,
    }


def _new_checkpoint(identity, plan):
    return dict(identity) | {
        "version": OVERVIEW_CHECKPOINT_VERSION,
        "base_plan": [[start, end] for start, end in plan],
        "units": {},
        "recovery": {"validation_retries": 0, "adaptive_splits": 0, "resumed_units": 0,
                     "final_fallbacks": 0, "reduction_fallbacks": 0, "single_fallbacks": 0},
    }


def _valid_plan(plan, observation_count):
    if not isinstance(plan, list) or not plan:
        return False
    cursor = 0
    for item in plan:
        if not (isinstance(item, list) and len(item) == 2 and all(type(value) is int for value in item)):
            return False
        start, end = item
        if start != cursor or end <= start or end > observation_count:
            return False
        cursor = end
    return cursor == observation_count


def _load_checkpoint(store, source, rows, reasoner):
    getter = getattr(store, "overview_checkpoint", None)
    if not callable(getter):
        return None
    state = getter(source["id"], source.get("context_version") or "")
    if not isinstance(state, dict) or state.get("version") != OVERVIEW_CHECKPOINT_VERSION:
        return None
    identity = _checkpoint_identity(source, rows, reasoner)
    if any(state.get(name) != value for name, value in identity.items()):
        return None
    if not _valid_plan(state.get("base_plan"), len(rows)) or not isinstance(state.get("units"), dict):
        return None
    recovery = state.setdefault("recovery", {})
    for name in ("validation_retries", "adaptive_splits", "resumed_units", "final_fallbacks",
                 "reduction_fallbacks", "single_fallbacks"):
        recovery.setdefault(name, 0)
    recovery["resumed_units"] = 0
    state["base_plan"] = [[int(start), int(end)] for start, end in state["base_plan"]]
    return state


def _save_checkpoint(store, source, state):
    saver = getattr(store, "save_overview_checkpoint", None)
    if callable(saver):
        saver(source["id"], source.get("context_version") or "", state)


def _unit_key(level, start_index, end_index):
    return f"L{level}:{start_index + 1}-{end_index}"


def _make_record(level, start_index, end_index, start, end, digest, inputs=None):
    record = {
        "level": level, "start_index": start_index, "end_index": end_index,
        "start_observation": start_index + 1, "end_observation": end_index,
        "start": start, "end": end, "key": _unit_key(level, start_index, end_index), "digest": digest,
    }
    if inputs is not None:
        record["inputs"] = inputs
    return record


def _record_size(record):
    return len(encode(_compact_digest(record)).encode("utf-8"))


def _needs_reduction(units):
    return len(units) > FINAL_MAX_UNITS or sum(_record_size(unit) for unit in units) > FINAL_MAX_BYTES


def _group_units(units):
    groups, current, size = [], [], 0
    for unit in units:
        unit_size = _record_size(unit)
        if current and (len(current) >= REDUCTION_GROUP_ITEMS or size + unit_size > REDUCTION_GROUP_BYTES):
            groups.append(current)
            current, size = [], 0
        current.append(unit)
        size += unit_size
    if current:
        groups.append(current)
    return groups


def _small_chapter_range(count):
    if count <= 1:
        return "1 chapter"
    if count <= 4:
        return f"1-{count} chronological chapters"
    return "2-6 chronological chapters"


def _single_prompt(rows):
    count = len(rows)
    chapter_range = _small_chapter_range(count)
    return (
        "Write a concise visual overview for this recording from the ordered observations below. "
        "Use only these observations as evidence and do not infer off-screen events. "
        "Return a JSON object with a title under 140 characters, an overview under 1,050 characters covering "
        "the opening, middle and ending, and " + chapter_range + ". "
        "Each chapter needs title, description, activities, highlights, uncertainty and an inclusive "
        "end_observation number; the final chapter must end at observation "
        f"{count}. Highlights must be observation numbers within that chapter. Use at most 6 overall activities, "
        "10 notable observation numbers, 5 uncertainties and 5 discovery questions. This overview covers visual "
        "observations only; omit claims about speech transcription status. Observation data: "
        + encode([compact_observation(row, index + 1) for index, row in enumerate(rows)])
    )


def _batch_prompt(rows, start_index, end_index):
    start_observation, end_observation = start_index + 1, end_index
    count = end_index - start_index
    chapter_max = min(4, count)
    chapter_phrase = "1 chapter" if chapter_max == 1 else f"1-{chapter_max} chronological chapters"
    return (
        f"Summarize observations {start_observation}-{end_observation} ({count} consecutive windows) of a longer "
        "recording. This is one chronological segment; a later merge will combine segment summaries. "
        "Use only these observations as evidence and do not infer off-screen events. "
        "Return a title under 120 characters and an overview under 600 characters. Build "
        f"{chapter_phrase} covering observations {start_observation} through {end_observation} exactly. "
        "Each chapter needs end_observation, title under 90 characters, description under 280 characters, up to "
        "three activities (each under 90 characters), up to three highlight observation numbers within that chapter "
        "and uncertainty under 150 characters. The final chapter must end at observation "
        f"{end_observation}; chapter end_observation numbers must increase. Use at most 4 overall activities, "
        "4 notable observation numbers, 3 uncertainties and 3 discovery questions; all observation numbers must "
        "lie within this segment. Do not infer objectives, causal links, identities or outcomes unless supplied "
        "text states them. Be explicit about uncertainty. Visual observations only; omit speech transcription "
        "status. Observation data: "
        + encode([compact_observation(rows[index], index + 1) for index in range(start_index, end_index)])
    )


def _reduction_prompt(items):
    start_observation = items[0]["start_observation"]
    end_observation = items[-1]["end_observation"]
    return (
        f"Merge these {len(items)} chronological validated segment summaries covering observations "
        f"{start_observation}-{end_observation} into one concise segment digest. Preserve order, major activities, "
        "changes, uncertainty and evidence observation numbers from the supplied summaries; do not add new facts. "
        "Return a title under 140 characters and an overview under 600 characters. Use no more than six chapters "
        f"that partition observations {start_observation}-{end_observation}; the first chapter ends after "
        f"{start_observation} and the final chapter ends at {end_observation}. Keep chapter titles under 100 "
        "characters, descriptions under 260 characters, up to three activities under 90 characters, up to three "
        "highlights inside each chapter and uncertainty under 140 characters. Use at most 5 overall activities, "
        "6 notable observation numbers, 4 uncertainties and 4 questions, all inside the covered range. "
        "Segment summaries: " + encode([_compact_digest(item) for item in items])
    )


def _final_units_prompt(units, observation_count):
    chapter_range = "7-10 chronological chapters" if observation_count >= 12 else _small_chapter_range(observation_count)
    return (
        "Write one coherent final overview for this entire recording by merging these chronological validated "
        "segment summaries. Cover every segment from opening through ending and preserve the major chronological "
        "shifts, activities and uncertainty. Use only the supplied summaries as evidence; do not invent details, "
        "objectives or outcomes. Return a JSON object with a title under 140 characters, an overview under 1,050 "
        f"characters, {chapter_range} partitioning observations 1-{observation_count} "
        f"(the last end_observation must be {observation_count}), each with title under 100 characters, "
        "description under 230 characters, at most two activities under 80 characters, up to three highlight "
        "numbers within the chapter and uncertainty under 130 characters. Use at most 6 overall activities (each "
        "under 120 characters), 10 notable observation numbers, 5 uncertainties (each under 140 characters) and "
        "5 discovery questions (each under 120 characters), all tied to observation numbers 1-"
        f"{observation_count}. Visual observations only; omit speech transcription status. Segment summaries: "
        + encode([_compact_digest(unit) for unit in units])
    )


def generate_overview(store, reasoner, source, *, stopped=None, progress=None):
    started = perf_counter()
    stopped = stopped if stopped is not None else (_STOPPED.get() or (lambda: False))
    progress = progress if progress is not None else _PROGRESS.get()
    reasoner.authorize(source, {"context"})
    rows = store.observations(source["id"])
    if not rows or any(row["body"].get("used_transcript") for row in rows):
        raise ValueError("A complete transcript-free observation set is needed for this overview.")
    if rows[0]["start"] != 0 or not source["duration"] - US < rows[-1]["end"] <= source["duration"] or any(
        left["end"] != right["start"] for left, right in zip(rows, rows[1:])
    ):
        raise ValueError("The active observations do not cover the full recording.")

    def ensure_running():
        if stopped():
            raise TemporaryProviderError(
                "Overview processing was interrupted; completed batch checkpoints were saved.")

    profile = Profile()

    def emit(payload):
        if progress is None:
            return
        try:
            progress(payload)
        except Exception:
            pass

    with profile.use():
        state = _load_checkpoint(store, source, rows, reasoner)
        identity = _checkpoint_identity(source, rows, reasoner)
        total_bytes = sum(len(encode(compact_observation(row, index + 1)).encode("utf-8"))
                          for index, row in enumerate(rows))
        single_failed = None
        multiple_checks = False

        # Retain the single-request path only for genuinely small recordings.
        if state is None and len(rows) <= SINGLE_MAX_OBSERVATIONS and total_bytes <= SINGLE_MAX_BYTES:
            correction = ""
            for attempt in range(2):
                ensure_running()
                try:
                    output = reasoner.infer(
                        source, _single_prompt(rows) + correction, FINAL_OVERVIEW, limit=FINAL_LIMIT,
                        kind="structured_overview" if attempt == 0 else "structured_overview_retry",
                        normalize=lambda value: validate_final_model_output(value, len(rows)))
                    output = validate_final_model_output(output, len(rows))
                    processing = profile.metrics() | {"overview_recovery": {
                        "mode": "single", "base_batches": 1, "adaptive_splits": 0,
                        "validation_retries": attempt, "resumed_units": 0, "final_fallbacks": 0}}
                    return persist_overview(store, source, rows, output, reasoner.settings.reasoner_model,
                                            processing, perf_counter() - started)
                except StructuredOutputLimit as error:
                    single_failed = error
                    break
                except InvalidModelOutput as error:
                    single_failed = error
                    if attempt == 0:
                        correction = (f" Correct the JSON contract failure: {error} "
                                      "Use fewer or shorter items and stay within all limits. ")
                        emit({"phase": "single_retry", "validation_retries": 1,
                              "observations": len(rows)})
                        continue
                    break

        # Oversized or failed single requests switch to chronological batching;
        # a failed small single request is forced into at least two smaller ranges.
        force_split = state is None and single_failed is not None and len(rows) > 1
        if state is None:
            if force_split:
                middle = len(rows) // 2
                plan = [[0, middle], [middle, len(rows)]]
            elif len(rows) <= SINGLE_MAX_OBSERVATIONS and total_bytes <= SINGLE_MAX_BYTES:
                plan = [[0, len(rows)]]
            else:
                plan = _plan_batches(rows, BATCH_MAX_OBSERVATIONS, BATCH_MAX_BYTES)
            state = _new_checkpoint(identity, plan)
            if single_failed is not None:
                state["recovery"]["single_fallbacks"] = 1
            _save_checkpoint(store, source, state)

        recovery = state["recovery"]

        def checkpoint_save():
            _save_checkpoint(store, source, state)

        def report(phase, **extra):
            completed = sum(1 for value in state["units"].values()
                            if isinstance(value, dict) and value.get("status") == "complete")
            payload = {
                "phase": phase, "observations": len(rows), "completed_units": completed,
                "base_batches": len(state["base_plan"]),
                "adaptive_splits": recovery.get("adaptive_splits", 0),
                "validation_retries": recovery.get("validation_retries", 0),
                "resumed_units": recovery.get("resumed_units", 0),
                "final_fallbacks": recovery.get("final_fallbacks", 0),
            }
            payload.update(extra)
            emit(payload)

        def cached_unit(entry, level, start_index, end_index):
            if not isinstance(entry, dict) or entry.get("status") != "complete":
                return None
            if entry.get("start_index") != start_index or entry.get("end_index") != end_index:
                return None
            start_us, end_us = rows[start_index]["start"], rows[end_index - 1]["end"]
            if entry.get("start") != start_us or entry.get("end") != end_us:
                return None
            schema, chapter_schema = ((DIGEST, DIGEST_CHAPTER) if level == 0
                                      else (REDUCE, REDUCE_CHAPTER))
            digest = entry.get("digest")
            if not isinstance(digest, dict):
                return None
            try:
                digest = _validate_segmented(digest, schema, chapter_schema, start_index, end_index,
                                             "Overview checkpoint")
            except InvalidModelOutput:
                return None
            return _make_record(level, start_index, end_index, start_us, end_us, digest)

        def request_segmented(prompt, schema, chapter_schema, start_index, end_index, label, kind, limit):
            def normalize(value):
                return _validate_segmented(_normalize_segmented(value, schema, chapter_schema),
                                           schema, chapter_schema, start_index, end_index, label)

            output = reasoner.infer(source, prompt, schema, limit=limit, kind=kind, normalize=normalize)
            return normalize(output)

        def request_final(prompt, kind):
            def validate(value):
                return validate_final_model_output(value, len(rows))

            output = reasoner.infer(source, prompt, FINAL_OVERVIEW, limit=FINAL_LIMIT, kind=kind,
                                    normalize=validate)
            return validate(output)

        def resolve_batch(level, start_index, end_index):
            key = _unit_key(level, start_index, end_index)
            entry = state["units"].get(key)
            if isinstance(entry, dict) and entry.get("status") == "complete":
                record = cached_unit(entry, level, start_index, end_index)
                if record is not None:
                    recovery["resumed_units"] = recovery.get("resumed_units", 0) + 1
                    report("batch_resumed", unit=key)
                    return [record]
            if isinstance(entry, dict) and entry.get("status") == "split":
                middle = entry.get("mid")
                if type(middle) is int and start_index < middle < end_index:
                    return (resolve_batch(level, start_index, middle)
                            + resolve_batch(level, middle, end_index))
            previous_attempts = entry.get("attempts", 0) if isinstance(entry, dict) else 0
            correction = ""
            for attempt in range(2):
                ensure_running()
                try:
                    digest = request_segmented(
                        _batch_prompt(rows, start_index, end_index) + correction,
                        DIGEST, DIGEST_CHAPTER, start_index, end_index,
                        f"Overview batch {start_index + 1}-{end_index}",
                        "overview_batch" if attempt == 0 else "overview_batch_retry", DIGEST_LIMIT)
                except StructuredOutputLimit as error:
                    if end_index - start_index > 1:
                        middle = start_index + (end_index - start_index) // 2
                        state["units"][key] = {
                            "status": "split", "mid": middle, "start_index": start_index,
                            "end_index": end_index, "attempts": previous_attempts + attempt + 1,
                            "reason": str(error)[:300], "updated": round(time(), 3)}
                        recovery["adaptive_splits"] = recovery.get("adaptive_splits", 0) + 1
                        checkpoint_save()
                        report("batch_split", unit=key, middle=middle,
                               observations=f"{middle + 1}-{end_index}")
                        return (resolve_batch(level, start_index, middle)
                                + resolve_batch(level, middle, end_index))
                    state["units"][key] = {
                        "status": "failed", "start_index": start_index, "end_index": end_index,
                        "attempts": previous_attempts + attempt + 1, "reason": str(error)[:300],
                        "updated": round(time(), 3)}
                    checkpoint_save()
                    report("batch_failed", unit=key, reason=str(error)[:200])
                    raise OverviewRecoveryError(
                        f"Overview observations {start_index + 1}-{end_index} could not fit within the "
                        f"structured output limit after bounded adaptive attempts: {error}") from error
                except InvalidModelOutput as error:
                    if attempt == 0:
                        recovery["validation_retries"] = recovery.get("validation_retries", 0) + 1
                        correction = (f" Correct the JSON contract failure: {error} "
                                      "Use concise fields and respect every list and character limit. ")
                        report("batch_retry", unit=key, reason=str(error)[:200])
                        continue
                    if end_index - start_index > 1:
                        middle = start_index + (end_index - start_index) // 2
                        state["units"][key] = {
                            "status": "split", "mid": middle, "start_index": start_index,
                            "end_index": end_index, "attempts": previous_attempts + attempt + 1,
                            "reason": str(error)[:300], "updated": round(time(), 3)}
                        recovery["adaptive_splits"] = recovery.get("adaptive_splits", 0) + 1
                        checkpoint_save()
                        report("batch_split", unit=key, middle=middle,
                               observations=f"{middle + 1}-{end_index}")
                        return (resolve_batch(level, start_index, middle)
                                + resolve_batch(level, middle, end_index))
                    state["units"][key] = {
                        "status": "failed", "start_index": start_index, "end_index": end_index,
                        "attempts": previous_attempts + attempt + 1, "reason": str(error)[:300],
                        "updated": round(time(), 3)}
                    checkpoint_save()
                    report("batch_failed", unit=key, reason=str(error)[:200])
                    raise OverviewRecoveryError(
                        f"Overview observations {start_index + 1}-{end_index} remained invalid after bounded "
                        f"adaptive attempts: {error}") from error
                except (ConfigurationError, TemporaryProviderError):
                    raise
                else:
                    record = _make_record(level, start_index, end_index,
                                          rows[start_index]["start"], rows[end_index - 1]["end"], digest)
                    state["units"][key] = {
                        "status": "complete", "level": level, "start_index": start_index,
                        "end_index": end_index, "start": record["start"], "end": record["end"],
                        "source_id": state["source_id"], "context_version": state["context_version"],
                        "source_fingerprint": state.get("source_fingerprint"),
                        "start_observation": start_index + 1, "end_observation": end_index,
                        "digest": digest, "attempts": previous_attempts + attempt + 1,
                        "updated": round(time(), 3)}
                    checkpoint_save()
                    report("batch_complete", unit=key, start_observation=start_index + 1,
                           end_observation=end_index)
                    return [record]

        def resolve_reduction(level, items):
            if len(items) == 1:
                return items
            start_index, end_index = items[0]["start_index"], items[-1]["end_index"]
            key = _unit_key(level, start_index, end_index)
            input_keys = [item["key"] for item in items]
            entry = state["units"].get(key)
            if isinstance(entry, dict) and entry.get("status") == "complete":
                if entry.get("inputs") == input_keys:
                    record = cached_unit(entry, level, start_index, end_index)
                    if record is not None:
                        recovery["resumed_units"] = recovery.get("resumed_units", 0) + 1
                        report("reduction_resumed", unit=key)
                        return [record]
            if isinstance(entry, dict) and entry.get("status") == "split":
                split_index = entry.get("split_index")
                if type(split_index) is int and 0 < split_index < len(items):
                    return (resolve_reduction(level, items[:split_index])
                            + resolve_reduction(level, items[split_index:]))
            correction = ""
            previous_attempts = entry.get("attempts", 0) if isinstance(entry, dict) else 0
            for attempt in range(2):
                ensure_running()
                prompt = (_reduction_prompt(items) + correction
                          + f" Covered range: observations {start_index + 1}-{end_index}.")
                try:
                    digest = request_segmented(
                        prompt, REDUCE, REDUCE_CHAPTER, start_index, end_index,
                        f"Overview reduction {start_index + 1}-{end_index}",
                        "overview_reduction" if attempt == 0 else "overview_reduction_retry",
                        REDUCTION_LIMIT)
                except StructuredOutputLimit as error:
                    if len(items) > 2:
                        split_index = len(items) // 2
                        state["units"][key] = {
                            "status": "split", "split_index": split_index, "inputs": input_keys,
                            "start_index": start_index, "end_index": end_index,
                            "attempts": previous_attempts + attempt + 1, "reason": str(error)[:300],
                            "updated": round(time(), 3)}
                        recovery["adaptive_splits"] = recovery.get("adaptive_splits", 0) + 1
                        checkpoint_save()
                        report("reduction_split", unit=key)
                        return (resolve_reduction(level, items[:split_index])
                                + resolve_reduction(level, items[split_index:]))
                    digest = _assemble_digest(items, start_index, end_index, REDUCE, REDUCE_CHAPTER)
                    digest = _validate_segmented(digest, REDUCE, REDUCE_CHAPTER, start_index, end_index,
                                                 "Overview reduction fallback")
                    record = _make_record(level, start_index, end_index,
                                          rows[start_index]["start"], rows[end_index - 1]["end"],
                                          digest, inputs=input_keys)
                    state["units"][key] = {
                        "status": "complete", "level": level, "start_index": start_index,
                        "end_index": end_index, "start": record["start"], "end": record["end"],
                        "source_id": state["source_id"], "context_version": state["context_version"],
                        "source_fingerprint": state.get("source_fingerprint"),
                        "start_observation": start_index + 1, "end_observation": end_index,
                        "inputs": input_keys, "digest": digest, "fallback": True,
                        "attempts": previous_attempts + attempt + 1, "updated": round(time(), 3)}
                    recovery["reduction_fallbacks"] = recovery.get("reduction_fallbacks", 0) + 1
                    checkpoint_save()
                    report("reduction_fallback", unit=key)
                    return [record]
                except InvalidModelOutput as error:
                    if attempt == 0:
                        recovery["validation_retries"] = recovery.get("validation_retries", 0) + 1
                        correction = (f" Correct the JSON contract failure: {error} "
                                      "Use concise fields and respect every list and character limit. ")
                        report("reduction_retry", unit=key, reason=str(error)[:200])
                        continue
                    if len(items) > 2:
                        split_index = len(items) // 2
                        state["units"][key] = {
                            "status": "split", "split_index": split_index, "inputs": input_keys,
                            "start_index": start_index, "end_index": end_index,
                            "attempts": previous_attempts + attempt + 1, "reason": str(error)[:300],
                            "updated": round(time(), 3)}
                        recovery["adaptive_splits"] = recovery.get("adaptive_splits", 0) + 1
                        checkpoint_save()
                        report("reduction_split", unit=key)
                        return (resolve_reduction(level, items[:split_index])
                                + resolve_reduction(level, items[split_index:]))
                    digest = _assemble_digest(items, start_index, end_index, REDUCE, REDUCE_CHAPTER)
                    digest = _validate_segmented(digest, REDUCE, REDUCE_CHAPTER, start_index, end_index,
                                                 "Overview reduction fallback")
                    record = _make_record(level, start_index, end_index,
                                          rows[start_index]["start"], rows[end_index - 1]["end"],
                                          digest, inputs=input_keys)
                    state["units"][key] = {
                        "status": "complete", "level": level, "start_index": start_index,
                        "end_index": end_index, "start": record["start"], "end": record["end"],
                        "source_id": state["source_id"], "context_version": state["context_version"],
                        "source_fingerprint": state.get("source_fingerprint"),
                        "start_observation": start_index + 1, "end_observation": end_index,
                        "inputs": input_keys, "digest": digest, "fallback": True,
                        "attempts": previous_attempts + attempt + 1, "updated": round(time(), 3)}
                    recovery["reduction_fallbacks"] = recovery.get("reduction_fallbacks", 0) + 1
                    checkpoint_save()
                    report("reduction_fallback", unit=key)
                    return [record]
                except (ConfigurationError, TemporaryProviderError):
                    raise
                else:
                    record = _make_record(level, start_index, end_index,
                                          rows[start_index]["start"], rows[end_index - 1]["end"],
                                          digest, inputs=input_keys)
                    state["units"][key] = {
                        "status": "complete", "level": level, "start_index": start_index,
                        "end_index": end_index, "start": record["start"], "end": record["end"],
                        "source_id": state["source_id"], "context_version": state["context_version"],
                        "source_fingerprint": state.get("source_fingerprint"),
                        "start_observation": start_index + 1, "end_observation": end_index,
                        "inputs": input_keys, "digest": digest,
                        "attempts": previous_attempts + attempt + 1, "updated": round(time(), 3)}
                    checkpoint_save()
                    report("reduction_complete", unit=key)
                    return [record]

        def deterministic_final(units, reason):
            recovery["final_fallbacks"] = recovery.get("final_fallbacks", 0) + 1
            report("final_fallback", reason=str(reason)[:200])
            fallback = _assemble_digest(units, 0, len(rows), OVERVIEW, CHAPTER)
            return validate_final_storage(fallback, len(rows))

        def resolve_final(units, depth=0):
            ensure_running()
            correction = ""
            for attempt in range(2):
                ensure_running()
                if attempt == 0 and depth == 0:
                    report("final_merge")
                try:
                    return request_final(
                        _final_units_prompt(units, len(rows)) + correction,
                        "overview_final" if attempt == 0 else "overview_final_retry")
                except StructuredOutputLimit as error:
                    last_error = error
                    break
                except InvalidModelOutput as error:
                    last_error = error
                    if attempt == 0:
                        recovery["validation_retries"] = recovery.get("validation_retries", 0) + 1
                        correction = (f" Correct the JSON contract failure: {error} "
                                      "Use concise fields and stay within all limits. ")
                        report("final_retry", reason=str(error)[:200])
                        continue
                    break
            if len(units) > 1 and depth < MAX_FINAL_ROUNDS:
                merge_level = max(unit["level"] for unit in units) + 1
                if merge_level > MAX_REDUCTION_LEVELS:
                    return deterministic_final(units, last_error)
                groups = _group_units(units)
                reduced = []
                for group in groups:
                    if len(group) == 1:
                        reduced.extend(group)
                    else:
                        reduced.extend(resolve_reduction(merge_level, group))
                if len(reduced) < len(units):
                    return resolve_final(reduced, depth + 1)
            return deterministic_final(units, last_error)

        units = []
        for start_index, end_index in state["base_plan"]:
            units.extend(resolve_batch(0, start_index, end_index))

        level = 1
        while _needs_reduction(units):
            if level > MAX_REDUCTION_LEVELS:
                raise OverviewRecoveryError(
                    "Overview reduction exceeded the bounded hierarchy depth for this recording.")
            groups = _group_units(units)
            reduced = []
            for group in groups:
                if len(group) == 1:
                    reduced.extend(group)
                else:
                    reduced.extend(resolve_reduction(level, group))
            if len(reduced) >= len(units) and level > 1:
                raise OverviewRecoveryError(
                    "Overview reduction made no progress after adaptive splitting.")
            if len(reduced) == len(units) and all(len(group) == 1 for group in groups):
                break
            units = reduced
            level += 1

        output = resolve_final(units)
        processing = profile.metrics() | {"overview_recovery": {
            "mode": "hierarchical", "base_batches": len(state["base_plan"]),
            "reduction_units": sum(1 for unit in state["units"].values()
                                   if isinstance(unit, dict) and unit.get("status") == "complete"
                                   and unit.get("level", 0) > 0),
            "adaptive_splits": recovery.get("adaptive_splits", 0),
            "validation_retries": recovery.get("validation_retries", 0),
            "resumed_units": recovery.get("resumed_units", 0),
            "reduction_fallbacks": recovery.get("reduction_fallbacks", 0),
            "final_fallbacks": recovery.get("final_fallbacks", 0),
        }}
        return persist_overview(store, source, rows, output, reasoner.settings.reasoner_model,
                                processing, perf_counter() - started)


def persist_overview(store, source, rows, output, model, processing, elapsed_seconds):
    if field := invalid_field(output, OVERVIEW):
        raise InvalidModelOutput(f"Overview failed validation at {field}.")
    ends = [chapter["end_observation"] for chapter in output["chapters"]]
    if not ends or ends[-1] != len(rows) or sorted(set(ends)) != ends or ends[0] < 1:
        raise InvalidModelOutput("Overview chapters did not partition the full recording.")

    def cited(number):
        if not 1 <= number <= len(rows):
            raise InvalidModelOutput("Overview cited an unknown observation.")
        return rows[number - 1]

    def moment(number):
        row = cited(number)
        body = row["body"]
        description = "; ".join(dict.fromkeys([*body.get("events", [])[:2], *body["state_changes"][:2]]))
        return reference(row) | {"description": description or body["progression"], "evidence": body.get("evidence", [])}

    chapters = []
    previous = 0
    for chapter in output.pop("chapters"):
        end = chapter.pop("end_observation")
        highlights = chapter.pop("highlights")
        highlights = [number for number in highlights if previous < number <= end]
        selected = rows[previous:end]
        chapters.append(chapter | dict(start=selected[0]["start"], end=selected[-1]["end"],
                                       observations=[reference(row) for row in selected],
                                       highlights=[moment(number) for number in dict.fromkeys(highlights)]))
        previous = end
    output["chapters"] = chapters
    output["notable"] = [moment(number) for number in sorted(set(output["notable"]))]
    questions = [dict(question=item["question"], **reference(cited(item["observation"])))
                 for item in output["questions"]]
    # Preserve model questions, and ensure late chapters are discoverable even if it picks early examples.
    for chapter in chapters[-4:]:
        if not any(chapter["start"] <= item["start"] < chapter["end"] for item in questions):
            mark = chapter["highlights"][0] if chapter["highlights"] else chapter["observations"][0]
            questions.append(dict(question=f"What happens in {chapter['title']}?",
                                  **{key: mark[key] for key in ("id", "start", "end")}))
    output["questions"] = questions
    output.update(observation_count=len(rows), model=model,
                  elapsed_seconds=round(elapsed_seconds, 3), processing=processing)
    summary = dict(title=output["title"], summary=output["overview"],
                   uncertainty=" ".join(output["uncertainties"]),
                   children=[row["id"] for row in rows], context_key=source["context_version"])
    store.save_overview(source["id"], source["context_version"], output, summary=summary)
    return output


def contextual_answer(store, reasoner, source, query, matches, allow_provider):
    import re
    from .config import ConfigurationError
    from .reasoner import ModelError
    from .retrieval import STOP_WORDS, tokens

    text = query.casefold()
    activities = re.search(r"\b(main|major|important|key)\s+(activities|events|episodes)\b", text)
    overall = re.search(r"\b(throughout|entire|whole|summary|summari[sz]e|overview)\b", text)
    reasoning = re.search(r"\b(why|compare|contrast|chronology|differences|sequence)\b"
                          r"|\bhow did .+ change\b|\bwhat happened (before|after)\b", text)
    if not (activities or overall or reasoning):
        return None
    saved = store.overview(source["id"], source["context_version"])
    if not saved and not reasoning:
        return None
    if saved and not reasoning:
        answer = " • ".join(saved["activities"]) if activities else saved["overview"]
        citations = [chapter["highlights"][0] if chapter["highlights"] else chapter["observations"][0]
                     for chapter in saved["chapters"]]
        return answer, citations, "structured_overview", ""
    if not allow_provider or not saved:
        return None
    try:
        reasoner.authorize(source, {"context"})
        rows = {row["id"]: row for row in store.observations(source["id"])
                if not row["body"].get("used_transcript")}
        terms = set(tokens(query)) - STOP_WORDS
        chapters = sorted(saved["chapters"], key=lambda chapter: -len(
            terms & set(tokens(chapter["title"] + " " + chapter["description"]))))[:5]
        chapters.sort(key=lambda chapter: chapter["start"])
        refs = [hit["id"] for hit in matches if hit["id"] in rows]
        refs.extend(hit["id"] for chapter in chapters for hit in chapter["highlights"][:2] if hit["id"] in rows)
        selected = [rows[ref] for ref in list(dict.fromkeys(refs))[:12]]
        if not selected:
            return None
        excerpts = [compact_observation(row, n) for n, row in enumerate(selected, 1)]
        outline = [{k: chapter[k] for k in ("title", "description", "start", "end")} for chapter in chapters]
        result = reasoner.infer(source,
            "Use only these indexed text excerpts. Cite supplied observation numbers. "
            "If a cause or relationship is not established, say so. Question: " + encode(query)
            + " Chapters: " + encode(outline) + " Observations: " + encode(excerpts),
            object_schema(dict(answer=short_text(1200), citations=array_of(INTEGER, 8), uncertainty=short_text(400))),
            limit=700, kind="context_question")
    except (ConfigurationError, ModelError):
        return None
    if not result["citations"] or any(not 1 <= n <= len(selected) for n in result["citations"]):
        return None
    return (result["answer"], [reference(selected[n - 1]) for n in dict.fromkeys(result["citations"])],
            "context_answer", result["uncertainty"])
