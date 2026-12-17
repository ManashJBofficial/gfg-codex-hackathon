"""Structured video understanding based exclusively on persisted text observations."""
from time import perf_counter

from .config import US, encode
from .reasoner import InvalidModelOutput, StructuredOutputLimit, array_of, object_schema, short_text, trim_lists
from .telemetry import Profile

INTEGER = {"type": "integer"}
CHAPTER = object_schema(dict(end_observation=INTEGER, title=short_text(100), description=short_text(550),
                             activities=array_of(short_text(145), 6), highlights=array_of(INTEGER, 5),
                             uncertainty=short_text(250)))
OVERVIEW = object_schema(dict(title=short_text(140), overview=short_text(2100),
                              activities=array_of(short_text(220), 9), chapters=array_of(CHAPTER, 16),
                              notable=array_of(INTEGER, 12), uncertainties=array_of(short_text(260), 8),
                              questions=array_of(object_schema(dict(question=short_text(160),
                                                                    observation=INTEGER)), 8)))


def compact_observation(row, number):
    body = row["body"]
    return [number, round(row["start"] / US, 1), round(row["end"] / US, 1),
            body["environment"], body["visible_entities"], body["activities"],
            body.get("events", []), body["state_changes"], body["progression"], body["uncertainty"]]


def reference(row):
    return dict(id=row["id"], start=row["start"], end=row["end"])


def normalize_overview(value):
    if not isinstance(value, dict):
        return value

    def number(value):
        return int(value) if isinstance(value, str) and value.isascii() and value.isdigit() else value

    def fields(item, schema):
        if not isinstance(item, dict):
            return item
        return {name: item[name] for name in schema["properties"] if name in item}

    value = fields(value, OVERVIEW)
    if isinstance(value.get("chapters"), list):
        chapters = []
        for item in value["chapters"]:
            if isinstance(item, dict):
                end = item.get("end_observation", item.get("end", item.get("last_observation")))
                chapter = fields(item, CHAPTER)
                chapter["end_observation"] = number(end)
                chapter.setdefault("activities", [])
                chapter.setdefault("uncertainty", "")
                chapter["highlights"] = [number(n) for n in chapter.get("highlights", [])]
                chapters.append(chapter)
            else:
                chapters.append(item)
        value["chapters"] = chapters
    if isinstance(value.get("notable"), list):
        value["notable"] = [number(n) for n in value["notable"]]
    if isinstance(value.get("questions"), list):
        questions = []
        for item in value["questions"]:
            if isinstance(item, dict) and "question" in item and "observation" in item:
                questions.append({"question": item["question"], "observation": number(item["observation"])})
        value["questions"] = questions
    return trim_lists(value, OVERVIEW, keep={"chapters"}) | (
        {"chapters": [trim_lists(chapter, CHAPTER) for chapter in value["chapters"]]}
        if isinstance(value.get("chapters"), list) else {})


def generate_overview(store, reasoner, source):
    started = perf_counter()
    reasoner.authorize(source, {"context"})
    rows = store.observations(source["id"])
    if not rows or any(row["body"].get("used_transcript") for row in rows):
        raise ValueError("A complete transcript-free observation set is needed for this overview.")
    if rows[0]["start"] != 0 or not source["duration"] - US < rows[-1]["end"] <= source["duration"] or any(
        left["end"] != right["start"] for left, right in zip(rows, rows[1:])
    ):
        raise ValueError("The active observations do not cover the full recording.")
    indexed = [compact_observation(row, number) for number, row in enumerate(rows, 1)]
    prompt = (
        "Write a coherent guide for someone who has never seen this video. Read all of the supplied observations. "
        "The JSON rows contain observation number, start/end in seconds, environment, entities, activities, events, "
        "state changes, progression and uncertainty. Use only these records as evidence. In the overview, cover "
        "the opening, middle and ending and name the major shifts in activity. Use about five sentences. Build 7–11 "
        "chronological chapters based on meaningful changes, not fixed duration. Use short descriptions and "
        "up to three activities per chapter. A chapter implicitly starts "
        "immediately after the previous chapter ends. Give each an inclusive end_observation number, and end the last "
        f"chapter at {len(rows)}. For highlights, include 2–4 observation numbers within each chapter. "
        "Choose at most 12 distinguishable events and changes for the global notable list, up to 9 overall "
        "activities, up to 8 uncertainties and up to 8 discovery questions tied to actual observations. Include "
        "significant late episodes even when earlier scenes repeat. "
        "Do not infer objectives, causal links, identities or outcomes unless the supplied text states them. "
        "Be explicit about uncertainty. This overview covers visual observations; omit claims about the "
        "availability or status of speech transcription. "
    )
    evidence = "Observation data: " + encode(indexed)
    profile = Profile()
    with profile.use():
        try:
            output = reasoner.infer(source, prompt + evidence, OVERVIEW, limit=4400,
                                    kind="structured_overview", normalize=normalize_overview)
        except StructuredOutputLimit:
            if reasoner.settings.provider != "deepseek":
                raise
            compact = ("Return only the JSON object. Use exactly seven chapters, one short description per chapter, "
                       "at most two activities and exactly two highlights per chapter where possible. "
                       "Keep the final chapter and its inclusive end_observation. ")
            try:
                output = reasoner.infer(source, prompt + compact + evidence, OVERVIEW, limit=7200,
                                        kind="structured_overview_retry", normalize=normalize_overview)
            except StructuredOutputLimit:
                brief = ("Return only a brief JSON object. Use an overview under 90 words, exactly five chapters, "
                         "chapter descriptions under 25 words, one activity and one highlight per chapter, at most "
                         "six notable items, four questions and three uncertainties. Keep the final chapter and its "
                         "inclusive end_observation. ")
                output = reasoner.infer(source, prompt + brief + evidence, OVERVIEW, limit=7200,
                                        kind="structured_overview_retry", normalize=normalize_overview)
        except InvalidModelOutput as error:
            correction = (f"Correct the JSON contract failure: {error} Respect every list limit stated above. ")
            output = reasoner.infer(source, prompt + correction + evidence, OVERVIEW, limit=4400,
                                    kind="structured_overview_retry", normalize=normalize_overview)
    return persist_overview(store, source, rows, output, reasoner.settings.reasoner_model,
                            profile.metrics(), perf_counter() - started)


def persist_overview(store, source, rows, output, model, processing, elapsed_seconds):
    from .reasoner import invalid_field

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
        answer = " · ".join(saved["activities"]) if activities else saved["overview"]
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
