from concurrent.futures import ThreadPoolExecutor
import logging
from time import perf_counter

from .config import US, encode, key
from .reasoner import InvalidModelOutput, array_of, choice, object_schema, short_text, trim_lists
from .semantic import encoder as semantic_encoder, observation_text
from .temporal_sampling import observation_frames
from .telemetry import Profile, stage
from .store import add_text, cache_semantic_evidence, db_asset, revise, save_frames, summary_text, unpack_body, update_source


def read_speech(store, source_id, start, end, limit=12):
    with store.connect() as db:
        return [dict(row) for row in db.execute(
            """SELECT id,start,end,text,track FROM transcript
               WHERE source=? AND start<? AND end>? ORDER BY start, track LIMIT ?""",
            (source_id, end, start, limit),
        )]


class Packet:
    def __init__(self, frames, speech):
        self.images = {f"F{n:02d}": frame for n, frame in enumerate(frames, 1)}
        self.speech = {f"T{n:02d}": row for n, row in enumerate(speech, 1)}

    def speech_text(self):
        return encode([dict(id=alias, seconds=round(row["start"] / US, 3), text=row["text"][:400])
                       for alias, row in self.speech.items()])

    def schema(self, limit=None):
        return array_of(choice([*self.images, *self.speech]), limit)

    def references(self, aliases):
        evidence = []
        for alias in dict.fromkeys(aliases):
            if alias in self.images:
                evidence.append({"kind": "frame", **self.images[alias].reference()})
            elif alias in self.speech:
                evidence.append({"kind": "transcript", **self.speech[alias]})
            else:
                raise InvalidModelOutput("Model cited an evidence ID outside its packet.")
        return evidence


SPEECH_DISABLED = "Speech was not indexed because no local speech model is configured; answers use visual evidence only."


def audio_pass(store, source, settings, stopped, *, progress=None):
    if source["audio_status"] in {"complete", "silent"}:
        return
    from .audio_index import transcribe

    try:
        transcribe(store, source, settings, stopped, progress=progress)
    except ValueError as error:
        from .speech_models import configured

        if configured(settings):
            raise
        store.update(source["id"], audio_status="disabled",
                     audio_error=SPEECH_DISABLED + " " + str(error))


def make_observation(reasoner, source, packet, start, end, *, retry=True):
    schema = object_schema(dict(
        visible_entities=array_of(short_text(36), 4), environment=short_text(105),
        activities=array_of(short_text(60), 3), state_changes=array_of(short_text(70), 3),
        events=array_of(short_text(85), 3),
        progression=short_text(145), evidence=packet.schema(3), uncertainty=short_text(105),
    ))
    prompt = (
        f"Describe this {start / US:.1f} to {end / US:.1f}s observation window from its ordered images. "
        "Use up to four visible_entities and up to three entries each in activities, state_changes, and events. "
        "Use an empty list when nothing is clear. "
        "Pay attention to changes in the scene or in on-screen overlays. Report changes only when "
        "the sequence shows them. Keep speech separate from visible action. Cite up to two "
        "representative frame IDs. Keep individual list entries under 30 characters. "
        "Use fewer than 16 words for progression and fewer than 10 words for uncertainty. "
        f"Speech excerpts, if any: {packet.speech_text()}"
    )
    for attempt in range(2 if retry else 1):
        try:
            result = reasoner.infer(source, prompt, schema, packet.images.items(), bool(packet.speech), limit=540,
                                    normalize=lambda value: trim_lists(value, schema))
            result["evidence"] = packet.references(result["evidence"])
            if not any(row["kind"] == "frame" for row in result["evidence"]):
                raise InvalidModelOutput("Observation needs a cited image from this window.")
            return result
        except InvalidModelOutput as error:
            if attempt or not retry:
                raise
            prompt += (f" Correct the JSON contract failure: {error} "
                       "Use terse phrases and at least one F reference. Leave unclear lists empty.")


def transcript_allowed(reasoner, source):
    from .config import ConfigurationError

    try:
        reasoner.authorize(source, {"transcripts"})
    except ConfigurationError:
        return False
    return True


def speech_for_model(store, reasoner, source, start, end):
    if not transcript_allowed(reasoner, source):
        return []
    return read_speech(store, source["id"], start, end)


def context_identity(settings, reasoner, source, *, include_transcripts=True):
    if include_transcripts:
        return key(settings.context_version, source["audio_status"], transcript_allowed(reasoner, source))
    # Visual-only observations do not depend on transcription status. Retain
    # already persisted versions that were keyed by the old audio status.
    legacy = {key(settings.context_version, status, False) for status in
              ("pending", "working", "partial", "complete", "silent", "disabled", "error")}
    if source["context_version"] in legacy:
        return source["context_version"]
    return key(settings.visual_context_version, "visual-only")


def build_summary(store, reasoner, source, children, level, root):
    source_id = source["id"]
    ids = [item["id"] for item in children]
    summary_id = key(source_id, source["fingerprint"], source["context_version"], level, *ids)
    with store.connect() as db:
        cached = db.execute("SELECT * FROM summary WHERE id=?", (summary_id,)).fetchone()
    if cached:
        if root and not cached["root"]:
            with store.connect() as db:
                db.execute("UPDATE summary SET root=(id=?) WHERE source=?", (summary_id, source_id))
        return unpack_body(cached)
    excerpt = []
    for n, item in enumerate(children, 1):
        body = {field: value for field, value in item["body"].items()
                if field not in {"evidence", "children", "perception", "processing", "context_key"}}
        excerpt.append(dict(section=f"S{n:02d}", seconds=item["start"] / US, description=body))
    profile = Profile()
    with profile.use():
        output = reasoner.infer(
            source,
            "Write a factual summary of these ordered observations. Add no new facts. "
            "Keep the title under 60 characters, the summary under 350 characters, "
            "and uncertainty under 100 characters. Attribute any speech to the transcript. "
            f"Observations: {encode(excerpt)}",
            object_schema(dict(title=short_text(65), summary=short_text(440), uncertainty=short_text(130))),
            transcript=any(item["body"].get("used_transcript") for item in children),
            limit=300,
        )
    output["summary"] = summary_text(output["summary"])
    if not output["summary"]:
        raise InvalidModelOutput("The model returned an empty summary.")
    output["children"] = ids
    output["context_key"] = source["context_version"]
    output["processing"] = profile.metrics()
    output["reasoning_provider"] = reasoner.settings.provider
    output["reasoning_model"] = reasoner.settings.reasoner_model
    output["used_transcript"] = any(item["body"].get("used_transcript") for item in children)
    start, end = children[0]["start"], children[-1]["end"]
    covered = sum(child.get("covered", child["end"] - child["start"]) for child in children)
    with store.connect() as db:
        if root:
            db.execute("UPDATE summary SET root=0 WHERE source=? AND root=1", (source_id,))
        db.execute("INSERT INTO summary VALUES (?,?,?,?,?,?,?,?)",
                   (summary_id, source_id, level, start, end, encode(output), root, covered))
    return dict(id=summary_id, start=start, end=end, body=output, covered=covered)


def observation_total(duration, step):
    return max(1, duration // step + int(duration % step >= min(US, max(1, step // 30))))


def observation_starts(duration, step, budget=0):
    total = observation_total(duration, step)
    if not budget or budget >= total:
        return range(0, total * step, step)
    return [(index * (total - 1) // max(1, budget - 1)) * step for index in range(budget)]


def context_pass(store, reasoner, source, settings, stopped, *, preview_limit=None,
                 full_run=False, report=None, available_end=None, stream_failures=None):
    if preview_limit is not None and not 1 <= preview_limit <= 3:
        raise ValueError("Context previews are limited to one through three windows.")
    if stopped():
        return
    if available_end is not None and (preview_limit or full_run):
        raise ValueError("Streaming observations cannot be combined with a preview or manual full run.")
    source_id = source["id"]
    version = context_identity(settings, reasoner, source, include_transcripts=False)
    if source["context_version"] != version:
        with store.connect() as db:
            db.execute("UPDATE summary SET root=0 WHERE source=? AND root=1", (source_id,))
            update_source(db, source_id, context_version=version, context_status="pending")
            revise(db, source_id)
    elif source["context_status"] == "complete":
        return []
    source = store.source(source_id)
    store.update(source_id, context_status="working", context_error=None)
    asset = db_asset(source)
    step = settings.observation_seconds * US
    known = {item["start"] for item in store.observations(source_id)}
    selected = observation_starts(asset.duration, step, 0 if preview_limit else settings.max_context_windows)
    total = (asset.duration + step - 1) // step
    pending = [start for start in selected if start not in known
               and (available_end is None or min(start + step, asset.duration) <= available_end)
               and (stream_failures is None or start not in stream_failures)]
    if preview_limit:
        pending = pending[:preview_limit]
    model_started = perf_counter()
    dense = semantic_encoder() if pending else None
    model_acquire_ms = round((perf_counter() - model_started) * 1000, 3)
    if (preview_limit or full_run) and pending and dense is None:
        raise RuntimeError("The local MiniLM snapshot is required for semantic indexing.")
    committed = []

    def observe(start):
        started = perf_counter()
        end = min(start + step, asset.duration)
        profile = Profile()
        decoded = {}
        with profile.use():
            frames = observation_frames(store, source, start, end, settings.context_frames,
                                        backend=settings.decode_backend, decoder_profile=decoded)
            if not frames:
                return None
            packet = Packet(frames, [])
            result = make_observation(reasoner, source, packet, start, end, retry=preview_limit is None)
        result.update(used_transcript=bool(packet.speech), reasoning_provider=settings.provider,
                      reasoning_model=settings.reasoner_model)
        return start, end, frames, result, started, profile, decoded

    workers = settings.context_workers if settings.cloud and not preview_limit else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(pending), workers):
            if stopped():
                return
            submitted = perf_counter()
            batch = pending[offset:offset + workers]
            failures = []
            interruption = None
            for window_start, future in zip(batch, [pool.submit(observe, start) for start in batch], strict=True):
                try:
                    item = future.result()
                    if item is None:
                        if full_run or stream_failures is not None:
                            failures.append((window_start, "No decodable evidence frames."))
                        continue
                except Exception as error:
                    from .reasoner import InvalidModelOutput

                    if stream_failures is not None and not isinstance(error, InvalidModelOutput):
                        if interruption is None:
                            interruption = error
                        continue
                    if not full_run and stream_failures is None:
                        raise
                    logging.getLogger(__name__).warning(
                        "Observation failed for %s at %.1fs", source_id, window_start / US, exc_info=True)
                    failures.append((window_start, str(error)))
                    continue
                start, end, frames, result, started, profile, decoded = item
                observation_id = key(source_id, asset.revision, version, start)
                text = observation_text(result)
                with profile.use(), stage("minilm_inference"):
                    vector = dense.encode([text])[0].tobytes() if dense else None
                with store.connect() as db:
                    with profile.use(), stage("sqlite_writes"):
                        save_frames(db, source, frames)
                        cache_semantic_evidence(db, frames)
                        add_text(db, "observation", source_id, observation_id, start, end, text)
                    result["processing"] = {
                        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
                        "embedded": vector is not None, "decoder": decoded,
                        "queue_ms": round((started - submitted) * 1000, 3),
                        "minilm_acquire_ms": model_acquire_ms if offset == 0 and not committed else 0,
                        **profile.metrics(),
                    }
                    db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                               (observation_id, source_id, start, end, encode(result), settings.reasoner_version, version))
                    if dense:
                        db.execute("INSERT INTO observation_embedding VALUES (?,?,?)",
                                   (observation_id, dense.id, vector))
                    revise(db, source_id)
                committed.append(dict(id=observation_id, start=start, end=end, body=result))
            if failures and stream_failures is not None:
                stream_failures.update(failures)
            elif failures:
                if report:
                    report(failures=len(failures))
                failed_at, message = failures[0]
                raise RuntimeError(f"Window at {failed_at / US:.1f}s failed: {message}")
            if interruption is not None:
                raise interruption
    if available_end is not None:
        return committed
    if preview_limit:
        if not stopped():
            store.update(source_id, context_status="partial", context_error=None)
        return committed
    children = store.observations(source_id)
    if not children:
        raise RuntimeError("The recording produced no context windows with decodable images.")
    if full_run and len(children) != total:
        raise RuntimeError("Some observation windows are pending. Resume before generating the summary.")
    if report:
        remaining = len(children)
        summary_total = 0
        while remaining > 1 or not summary_total:
            remaining = (remaining + 5) // 6
            summary_total += remaining
        report(phase="summarizing", summary_total=summary_total)
    summary_done = 0
    level = 0
    while not stopped():
        level += 1
        root = len(children) <= 6
        groups = []
        for offset in range(0, len(children), 6):
            if stopped():
                return
            group = children[offset:offset + 6]
            groups.append(build_summary(store, reasoner, source, group, level, int(root)))
            summary_done += 1
            if report:
                report(summary_done=summary_done)
        if root:
            complete = len(store.observations(source_id)) == total
            note = ("The context window budget leaves some intervals pending." if len(selected) < total
                    else "Some windows contain no decodable frames.")
            store.update(source_id, context_status="complete" if complete else "partial",
                         context_error=None if complete else note)
            break
        children = groups
