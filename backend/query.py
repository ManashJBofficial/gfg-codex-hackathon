from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import re
from pathlib import Path
from time import perf_counter

from .audio_index import speech_findings
from .multimodal import answer_speech_context, context_findings
from .config import ConfigurationError, PROMPTS, US, encode, key
from .context import Packet, speech_for_model
from .deadline import Budget, active_budget
from .reasoner_errors import QueryStopped
from .indexed_lookup import allows_visual_suggestions, indexed_findings
from .overview import contextual_answer
from .knowledge_answer import answer as knowledge_answer, QUOTE
from .media import assert_original, evidence_packet, marks
from .intent import Intent, compact_playback, interpret, relative_turn, requested_clock, scene_confirmation, scene_turn, searched_scope, visual_only
from .reasoner import InvalidModelOutput, ModelError, choice, object_schema, short_text
from .retrieval import ACTION_WORDS, PRECISE_VISUAL_VERSION, precise_visual_candidates, progressive_visual_candidates, retrieve, tokens
from .store import add_text, db_asset, revise, save_frames
from .telemetry import Profile, active, stage
from .temporal import FrameSampler, packet_times, phase_positions, transition_turn


def claim_text(query):
    return " ".join(query.casefold().split())


TRANSITION_TERMS = (ACTION_WORDS - {"player", "someone"}) | set(
    "enter enters entered entering leave leaves left leaving extinguish extinguished putout "
    "disappear disappears disappeared toggle toggles switched started starts start finish finishes "
    "finished close closes closed open opens opened change changes changed begin began begins "
    "remove removes removed place places placed exits exited exit approach approaches approached"
    .split()
)
SPEECH_TERMS = {"say", "says", "said", "mention", "mentions", "quote", "utter", "uttered", "spoken"}


def requested_multiple(query):
    words = set(tokens(query))
    return bool(words & {"multiple", "twice", "several"}) or any(
        phrase in claim_text(query) for phrase in ("more than once", "two moments", "both times")
    )


def distinct_occurrences(rows):
    distinct = []
    for row in rows:
        core = row.get("candidate", row)
        if all(core["end"] <= other.get("candidate", other)["start"]
               or core["start"] >= other.get("candidate", other)["end"] for other in distinct):
            distinct.append(row)
    return distinct


def finalize_investigation(response):
    """Publish only corroborated phase evidence and count distinct verified intervals."""
    def corroborated(row):
        if "before_us" not in row:
            return row
        evidence = [item for item in row["evidence"] if item.get("phase") != "during"]
        return row | {"evidence": evidence}

    response = response | {
        "clips": [corroborated(row) for row in response["clips"]],
        "checked": [corroborated(row) for row in response["checked"]],
    }
    if not requested_multiple(response["query"]) or response["verdict"] != "supported":
        return response
    distinct = distinct_occurrences(response["clips"])
    if len(distinct) < 2:
        return response | {
            "verdict": "insufficient", "clips": distinct, "partial": bool(distinct),
            "answer": "One distinct interval was verified. Additional occurrences remain unverified.",
        }
    if not set(tokens(response["query"])) & {"all", "each", "every"}:
        distinct = distinct[:2]
    return response | {"clips": distinct, "answer": f"{len(distinct)} distinct intervals were verified in the shortlist."}


def verification_schema(packet):
    images = choice(["unknown", *packet.images])
    return object_schema(dict(
        verdict=choice(["supported", "contradicted", "insufficient"]),
        basis=choice(["visible_state", "visible_change", "speech", "unclear"]),
        before=images, after=images, actor=short_text(35), target=short_text(40),
        observed_action=short_text(72), sequence=short_text(85), answer=short_text(150),
        evidence=packet.schema(3), uncertainty=short_text(100),
    ))


def corroborate_change(reasoner, source, packet, query, result, candidate, pixels=448):
    before = packet.images.get(result["before"])
    after = packet.images.get(result["after"])
    if (before is None or after is None or before.at >= after.at or before.image == after.image
            or not candidate["start"] <= after.at < candidate["end"]):
        return False
    aliases = [result["before"], result["after"]]
    prompt = (
        f"Compare these two views for the viewer's question: {encode(query)}. Independently describe "
        "what is visibly different in each picture as concrete objects or screen contents. "
        "A UI transition requires the relevant on-screen panel to change between views. "
        "A physical interaction needs contact or a visible result tied to the actor. Seeing an "
        "object is insufficient. For movement in first person, a change of viewpoint may show where "
        "the player moved. Set verdict to visible only for the requested start-to-end change. "
        "Use unclear if you need to assume anything. In change, state what these images confirm in "
        "one short sentence with no estimated timestamp. Keep each description under twelve words."
    )
    review = reasoner.infer(source, prompt, object_schema(dict(
        before=short_text(80), after=short_text(80), change=short_text(100),
        verdict=choice(["visible", "unclear"]),
    )), [(alias, packet.images[alias]) for alias in aliases], limit=150, kind="state-corroboration",
        pixels=pixels)
    if review["verdict"] != "visible" or not all(review[field].strip() for field in ("before", "after", "change")):
        return False
    result.update(basis="visible_change", answer=review["change"], observed_action=review["change"],
                  sequence=f"{review['before']} → {review['after']}")
    return True


def make_packet(store, reasoner, source, candidate, dense=False, count=10, transcripts=True):
    start = max(0, candidate["start"] - 2 * US)
    end = min(source["duration"], candidate["end"] + 2 * US)
    asset = db_asset(source)
    stream = source["video_stream"]
    if dense:
        segments = [(start, candidate["start"], 2),
                    (candidate["start"], candidate["end"], 8),
                    (candidate["end"], end, 2)]
        frames = [frame for left, right, count in segments if left < right
                  for frame in evidence_packet(asset, stream, left, right, count)]
    else:
        frames = evidence_packet(asset, stream, start, end, count)
    speech = speech_for_model(store, reasoner, source, start, end) if transcripts else []
    return Packet(frames, speech), start, end


def inspect_candidate(store, reasoner, settings, source, query, candidate, dense=False,
                      sampler=None, focus=None, intent=None, persist=True, transcripts=True):
    intent = intent or interpret(query, TRANSITION_TERMS, SPEECH_TERMS)
    config = settings.verification_config
    with stage("frame_decoding"):
        if settings.packet_strategy == "baseline":
            packet, start, end = make_packet(store, reasoner, source, candidate, dense, config["frames"], transcripts)
        else:
            left_context = 8 * US if intent.direction == "before" else 2 * US
            right_context = 8 * US if intent.direction == "after" else 2 * US
            start = max(0, candidate["start"] - left_context)
            end = min(source["duration"], candidate["end"] + right_context)
            sampler = sampler or FrameSampler(store, source)
            if settings.packet_strategy == "adaptive" and focus is None and (dense or
                    intent.kind == "action" and candidate.get("visual_proposal")):
                focus = sampler.focus(candidate["start"], candidate["end"])
            peak = candidate.get("peak_us")
            if intent.kind == "action" and focus is not None and peak is not None:
                focus = (focus + peak) // 2
            if intent.kind == "scene" and not dense:
                requested = marks(candidate["start"], candidate["end"], min(4, config["frames"]))
                if peak is not None and peak not in requested:
                    requested[min(range(len(requested)), key=lambda i: abs(requested[i] - peak))] = peak
            elif intent.kind == "relative":
                core = marks(candidate["start"], candidate["end"], 4)
                surrounding = (marks(start, candidate["start"], 3) if intent.direction == "before"
                               else marks(candidate["end"], end, 3))
                if peak is not None:
                    inside = min(range(len(core)), key=lambda i: abs(core[i] - peak))
                    core[inside] = peak
                    near = peak + (-US if intent.direction == "before" else US)
                    surrounding[0] = near
                requested = [target for target in core + surrounding if start <= target < end]
            else:
                requested = packet_times(candidate["start"], candidate["end"], start, end,
                                         min(12, config["frames"] + 2) if dense else config["frames"], focus,
                                         reserve_core=3 if candidate.get("visual_proposal") else 2)
            indexed_scene = (intent.kind == "scene" and not dense and candidate.get("visual_proposal")
                             and not re.search(r"\b(?:text|read|words?|letters?|label)\b", query, re.I))
            packet = Packet(sampler.select(requested, end, allow_indexed=indexed_scene),
                            speech_for_model(store, reasoner, source, start, end) if transcripts else [])
    if not packet.images:
        return dict(verdict="insufficient", uncertainty="No source frames decoded in this interval.",
                    evidence=[], start=start, end=end, candidate=candidate, model_generated=False)
    cache_key = key("verify", source["fingerprint"], claim_text(query),
                    candidate["start"], candidate["end"], settings.model_scope, PROMPTS, config,
                    PRECISE_VISUAL_VERSION, intent.kind, intent.direction,
                    *((scene_confirmation(query),) if intent.kind == "scene" and scene_confirmation(query) else ()),
                    [(f.id, f.image) for f in packet.images.values()],
                    list(packet.speech.values()))
    with store.connect() as db:
        cached = db.execute("SELECT body FROM verification WHERE key=?", (cache_key,)).fetchone()
    if cached and not (active() and active().directory):
        return json.loads(cached["body"]) | {"candidate": candidate, "verification_cached": True}

    words = set(tokens(query))
    speech_question = bool(words & SPEECH_TERMS)
    transition_question = bool(words & TRANSITION_TERMS) and not speech_question
    prompt = (
        f"Viewer question: {encode(query)}. Only verify the requested claim within "
        f"{candidate['start'] / US:.3f}s–{candidate['end'] / US:.3f}s. "
        "Describe what can be seen, including relevant on-screen panels. Images outside the interval "
        "supply context. A sighting never proves interaction. Speech and intention never prove actions. "
        "If an action is requested, supported means the action occurred on screen. For visible_change "
        "the before view must show the prior state and the after view the changed state. Both IDs "
        "must be different; the after image must be inside the interval. Use unknown for unused IDs. "
        "For visible_state cite a frame. For speech cite a transcript. Contradicted requires direct "
        "incompatible evidence. Use insufficient for unobserved action, unclear identity or absence "
        "from sampled frames. Use short phrases for actor, target, observed_action and sequence. "
        "Supply a brief answer and uncertainty. Leave out estimated timestamps. Cite up to three IDs. "
        f"Speech excerpts: {packet.speech_text()}"
    )
    phases = phase_positions(packet, candidate["start"], candidate["end"])
    is_baseline = settings.packet_strategy == "baseline"
    sampled = [{"kind": "frame", **frame.reference(), "phase": phases[alias]} for alias, frame in
               packet.images.items()]
    transition = not is_baseline and intent.kind == "action"
    try:
        if not is_baseline and intent.kind == "scene" and not dense:
            result = scene_turn(reasoner, source, packet, query, candidate, settings.image_pixels,
                                one_occurrence=requested_multiple(query))
            if result["verdict"] == "needs_motion":
                return inspect_candidate(store, reasoner, settings, source, query, candidate, True,
                                         sampler, focus, intent=Intent("action"), persist=persist,
                                         transcripts=transcripts)
        elif not is_baseline and intent.kind == "relative":
            result = relative_turn(reasoner, source, packet, query, candidate,
                                   settings.image_pixels, intent.direction)
        elif transition:
            result = transition_turn(reasoner, source, packet, query, candidate, settings.image_pixels)
        else:
            result = reasoner.infer(source, prompt, verification_schema(packet), packet.images.items(),
                                    bool(packet.speech), limit=480 if is_baseline else 260,
                                    pixels=settings.image_pixels,
                                    phases=phases if not is_baseline or settings.baseline_phase_labels else None,
                                    kind="baseline-verification" if is_baseline else "state-verification")
            result = validate_state(reasoner, source, packet, query, result, candidate, speech_question,
                                    transition_question, settings.image_pixels)
        if result["verdict"] == "supported" and not result["answer"].strip():
            raise InvalidModelOutput("The model did not answer the question.")
    except InvalidModelOutput as error:
        result = dict(verdict="insufficient", uncertainty=str(error), evidence=[],
                      model_generated=False, contract_failure=True)
    result.update(start=start, end=end, sampled_frames=sampled, verification_cached=False,
                  sampling=dict(sampler.last_stats) if settings.packet_strategy != "baseline" else {})
    result.setdefault("model_generated", True)
    if budget := active_budget.get():
        budget.check()
    if persist:
        with stage("database_writes"), store.connect() as db:
            save_frames(db, source, packet.images.values())
            db.execute("INSERT OR IGNORE INTO verification VALUES (?,?,?)",
                       (cache_key, source["id"], encode(result)))
    return result | {"candidate": candidate}


def validate_state(reasoner, source, packet, query, result, candidate, speech_question,
                   transition_question, pixels):
    with stage("structured_validation"):
        aliases = result["evidence"]
        if result["verdict"] == "supported":
            if speech_question and result["basis"] != "speech":
                result.update(verdict="insufficient", uncertainty="The cited evidence does not establish what was said.")
            elif transition_question or result["basis"] == "visible_change":
                if not corroborate_change(reasoner, source, packet, query, result, candidate, pixels):
                    result.update(verdict="insufficient", uncertainty="The cited views did not corroborate the requested change.")
                else:
                    aliases = [result["before"], result["after"], *aliases]
        result["evidence"] = packet.references(aliases)
        if result["verdict"] == "supported":
            kinds = {item["kind"] for item in result["evidence"]}
            required = "transcript" if result["basis"] == "speech" else "frame"
            if result["basis"] == "unclear" or required not in kinds:
                result.update(verdict="insufficient", uncertainty="The cited evidence does not match the claim.")
        in_core = any(
            candidate["start"] <= item["time"] < candidate["end"] if item["kind"] == "frame"
            else item["start"] < candidate["end"] and item["end"] > candidate["start"]
            for item in result["evidence"]
        )
        if result["verdict"] != "insufficient" and not in_core:
            raise InvalidModelOutput("No cited evidence falls within the candidate interval.")
    return result


def refine(store, reasoner, source, query, result, persist=True):
    candidate = result["candidate"]
    images = [row for row in result["evidence"] if row["kind"] == "frame"]
    if not images:
        speech = [row for row in result["evidence"] if row["kind"] == "transcript"]
        start, end = min(row["start"] for row in speech), max(row["end"] for row in speech)
        return dict(start=start, end=end, boundary={
            "basis": "transcript", "uncertainty": "Speech segment timestamps are approximate.",
            "onset": [start, start], "ending": [end, end]
        }, boundary_evidence=[])
    first, last = min(row["time"] for row in images), max(row["time"] for row in images)
    start = max(0, min(first, candidate["end"] - 1) - 2 * US)
    end = min(source["duration"], max(last, candidate["start"] + 1) + 2 * US)
    frames = evidence_packet(
        db_asset(source), source["video_stream"], start, end, 5,
        [(first - US, first + US), (last - US, last + US)],
    )
    packet = Packet(frames, [])
    result_fallback = dict(start=result["start"], end=result["end"], boundary={
        "basis": "sampled_interval", "onset": [None, first], "ending": [last, None],
        "uncertainty": "The clip includes context around cited frames. Semantic limits remain approximate.",
    }, boundary_evidence=[])
    if not packet.images:
        return result_fallback
    aliases = choice(["unknown", *packet.images])
    prompt = (
        "Find the earliest and latest frames visibly showing the supported answer, allowing unknown for "
        "unseen boundaries. The first and last available images are not automatically event boundaries. "
        f"Viewer question: {encode(query)}. Supported observation: {encode(result['observed_action'])}. "
        "For a continuing state or an event outside these frames, mark the corresponding boundary "
        "unknown. Distinguish evidence timestamps from semantic boundaries."
    )
    try:
        boundary = reasoner.infer(source, prompt,
                                  object_schema(dict(first=aliases, last=aliases, uncertainty=short_text(110))),
                                  packet.images.items(), limit=150)
    except ModelError:
        return result_fallback
    left = packet.images.get(boundary["first"])
    right = packet.images.get(boundary["last"])
    if ((left and right and left.at > right.at)
            or (left and left.at >= candidate["end"]) or (right and right.at < candidate["start"])):
        return result_fallback
    times = [frame.at for frame in frames]
    onset_lower = max((at for at in times if left and at < left.at), default=None)
    ending_upper = min((at for at in times if right and at > right.at), default=None)
    onset = [onset_lower, left.at] if left else [None, first]
    ending = [right.at, ending_upper] if right else [last, None]
    # Include the original cited moments in playback even when the refined packet disagrees.
    playback_start = min(start if onset[0] is None else onset[0], first)
    playback_end = max(end if ending[1] is None else ending[1], min(end, last + 350_000))
    if playback_end <= playback_start:
        return result_fallback
    references = [name for name in (boundary["first"], boundary["last"]) if name != "unknown"]
    if persist:
        with store.connect() as db:
            save_frames(db, source, frames)
    return dict(start=playback_start, end=playback_end, boundary={
        "basis": "model_refined" if references else "sampled_interval",
        "onset": onset, "ending": ending,
        "uncertainty": boundary["uncertainty"] or result_fallback["boundary"]["uncertainty"],
    }, boundary_evidence=packet.references(references))


def investigate(store, encoder, reasoner, settings, source_id, query, control=None, persist=True, transcripts=True,
                cancelled=None, investigate_visual=False, reason_over_text=False, suggest_visual=True):
    profile = active() or Profile()
    with profile.use():
        return run_investigation(store, encoder, reasoner, settings, source_id, query, control, profile, persist,
                                 transcripts, cancelled, investigate_visual, reason_over_text, suggest_visual)


def inspect_parallel(candidates, budget, workers, inspect, profile):
    pool = ThreadPoolExecutor(max_workers=workers)
    children = {}

    def run(candidate, child):
        with child.use(), budget.use():
            return inspect(candidate)

    rows = {}
    try:
        for index, candidate in enumerate(candidates):
            child = Profile()
            children[pool.submit(run, candidate, child)] = (index, child)
        pending = set(children)
        while pending:
            try:
                budget.check()
            except QueryStopped:
                break
            completed, pending = wait(pending, timeout=min(0.1, budget.remaining()), return_when=FIRST_COMPLETED)
            for future in completed:
                index, child = children[future]
                for key, ms in child.stages.items():
                    profile.stages[key] += ms
                profile.calls.extend(child.calls)
                try:
                    rows[index] = future.result()
                except QueryStopped:
                    pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return [rows[index] for index in sorted(rows)], len(rows) < len(children)


def indexed_response(query, source, intent, findings, suggestions, coverage, profile, started):
    best = findings[0] if findings else None
    if best:
        prefix = {"verified_event": "Verified event", "transcript": "Indexed speech",
                  "episode": "Indexed episode", "chapter": "Indexed chapter"}.get(best["kind"], "Indexed AI observation")
        if best.get("match") == "related":
            prefix = "Related indexed finding"
        answer = f"{prefix}: {best['answer']}"
    else:
        answer = "No relevant indexed finding was found."
        if suggestions:
            answer += " Visual similarity suggests intervals you can inspect separately."
    return dict(query=query, source=source["id"], filename=Path(source["path"]).name,
                playback=f"/api/sources/{source['id']}/media",
                verdict="indexed" if best else "insufficient", answer=answer, findings=findings,
                clips=[], checked=[], candidates=suggestions, cached=False, cache_mode="local_index",
                intent=intent.kind, can_investigate=True, elapsed_seconds=perf_counter() - started,
                profile=profile.metrics(),
                searched_scope=dict(mode="local_index", candidate_count=0, inspected_core_us=0,
                                    semantic_observed_us=coverage["observed_us"],
                                    source_duration_us=source["duration"]),
                coverage=f"Indexed context covers {coverage['observed_us'] / US:.1f} of "
                         f"{source['duration'] / US:.1f} seconds. No new visual verification was run.")


def run_investigation(store, encoder, reasoner, settings, source_id, query, control, profile, persist, transcripts,
                      cancelled=None, investigate_visual=False, reason_over_text=False, suggest_visual=True):
    started = perf_counter()
    source = store.source(source_id)
    config = settings.verification_config
    if settings.provider == "deepseek":
        config["query_thinking"] = settings.query_thinking
    with stage("query_interpretation"):
        words = set(tokens(query))
        intent = interpret(query, TRANSITION_TERMS, SPEECH_TERMS)
        anchor_time = requested_clock(query)
        exhaustive = bool(words & {"all", "each", "every", "repeated"}) or (
            "how many" in claim_text(query) or requested_multiple(query)
        )
    transcripts = transcripts and not visual_only(query)
    speech_query = bool(transcripts and (intent.kind == "speech" or words & {
        "speech", "conversation", "discuss", "discussed", "spoken", "talked", "transcript", "explained",
    }))
    if control is None and not investigate_visual:
        knowledge = knowledge_answer(store, reasoner, source, query, allow_provider=reason_over_text) if transcripts else None
        if knowledge and knowledge["mode"] != "context_limit":
            findings = knowledge.get("findings", [])
            citations = knowledge.get("citations", [])
            return dict(query=query, source=source_id, filename=Path(source["path"]).name,
                        verdict="indexed" if findings or citations else "insufficient", answer=knowledge["answer"],
                        findings=findings, citations=citations, uncertainty=knowledge.get("uncertainty", ""),
                        clips=[], checked=[], candidates=[], cached=knowledge["mode"] == "saved_answer",
                        cache_mode=knowledge["mode"], intent="context", retrieval_sources=knowledge["sources"],
                        profile=profile.metrics(), elapsed_seconds=perf_counter()-started,
                        coverage="Based on stored evidence. No original video was decoded.")
        matches = []
        session_question = bool(words & {"throughout", "overall", "entire", "overview", "summary"}
                                or (words & {"major", "important", "main"} and words & {"activities", "events"}))
        if transcripts and session_question and not words & {"visual", "visible", "silent"}:
            combined = store.multimodal(source_id, source["context_version"])
            if combined and combined.get("complete"):
                refs = [item["observations"][0] for item in combined["episodes"] if item["observations"]]
                return dict(query=query, source=source_id, filename=Path(source["path"]).name,
                            verdict="indexed", answer=combined["overview"], citations=refs,
                            uncertainty=combined.get("uncertainty", ""), clips=[], checked=[], candidates=[],
                            cached=True, cache_mode="structured_overview", intent="context",
                            profile=profile.metrics(), elapsed_seconds=perf_counter()-started,
                            coverage="Based on saved visual and speech context. No new media was inspected.")
        if speech_query and (QUOTE.search(query.casefold()) or words & {"say", "said", "mention", "spoken"}):
            with store.connect() as db:
                spoken = speech_findings(db, source_id, query)
            if spoken:
                response = indexed_response(query, source, intent, spoken, [],
                                            store.view(source_id)["coverage"], profile, started)
                if reason_over_text and words & {"why", "compare", "contrast", "summarize", "differences"}:
                    answer = answer_speech_context(store, reasoner, source, query, spoken)
                    if answer:
                        response.update(answer=answer["answer"], citations=answer["citations"],
                                        uncertainty=answer["uncertainty"], cache_mode="context_answer",
                                        intent="context", profile=profile.metrics(),
                                        elapsed_seconds=perf_counter()-started)
                return response
        if reason_over_text and words & {"compare", "contrast", "differences", "why", "sequence", "change", "chronology"}:
            with store.connect() as db:
                matches = indexed_findings(db, source, query, False)
        contextual = contextual_answer(store, reasoner, source, query, matches, reason_over_text)
        if contextual:
            answer, citations, mode, uncertainty = contextual
            return dict(query=query, source=source_id, filename=Path(source["path"]).name,
                        verdict="indexed" if citations else "insufficient", answer=answer,
                        citations=citations, uncertainty=uncertainty, clips=[], checked=[], candidates=[],
                        cached=mode == "structured_overview", cache_mode=mode, intent="context",
                        profile=profile.metrics(), elapsed_seconds=perf_counter() - started,
                        coverage="Based on saved observation text. No new video frames were inspected.")
    if intent.kind == "summary" and control is None:
        view = store.view(source_id)
        summary = view["summary"]
        if summary and not transcripts and summary["body"].get("used_transcript"):
            summary = None
        covered = view["coverage"]["observed_us"]
        return dict(query=query, source=source_id, filename=view["filename"],
                    verdict="supported" if summary else "insufficient",
                    answer=summary["body"]["summary"] if summary else "Semantic context has not finished.",
                    clips=[], checked=[], candidates=[], cached=True, cache_mode="indexed_summary",
                    intent="summary", model_config=config, profile=profile.metrics(),
                    elapsed_seconds=perf_counter() - started, summary_id=summary["id"] if summary else None,
                    coverage=f"Semantic context covers {covered / US:.1f} of {source['duration'] / US:.1f} seconds.",
                    searched_scope=dict(source_duration_us=source["duration"], semantic_observed_us=covered,
                                        context_status=source["context_status"]))
    if anchor_time is not None and re.match(r"^(describe|what (is happening|can (i|you) see))\b",
                                           query.strip(), re.IGNORECASE):
        observation = next((row for row in store.observations(source_id)
                            if row["start"] <= anchor_time < row["end"]
                            and (transcripts or not row["body"].get("used_transcript"))
                            and row["body"].get("evidence")), None)
        if observation:
            body = observation["body"]
            description = body.get("progression") or body.get("environment")
            if description:
                return dict(query=query, source=source_id, filename=Path(source["path"]).name,
                            verdict="supported", answer="Indexed observation: " + description,
                            evidence=body["evidence"], observation_model=observation["model"],
                            clips=[], checked=[], candidates=[], cached=True, cache_mode="indexed_observation",
                            model_config=config, profile=profile.metrics(), intent=intent.kind,
                            elapsed_seconds=perf_counter() - started,
                            coverage=f"Indexed observation from {observation['start'] / US:.1f} "
                                     f"to {observation['end'] / US:.1f} seconds.",
                            searched_scope=dict(source_duration_us=source["duration"],
                                                inspected_core_us=0, candidate_count=0))
    findings = []
    if control is None:
        with store.connect() as db:
            findings = indexed_findings(db, source, query, transcripts)
            if transcripts and not investigate_visual and anchor_time is None and intent.kind in {"scene", "action", "speech"}:
                # Transcript text locates discussion independently of visual evidence.
                spoken = speech_findings(db, source_id, query, limit=4, lexical_only=True)
                direct = [row for row in findings if row.get("match") == "direct"]
                related = [row for row in findings if row.get("match") != "direct"]
                findings = [*direct, *spoken, *related]
            if anchor_time is not None:
                findings = [finding for finding in findings if finding["start"] <= anchor_time < finding["end"]]
            if not investigate_visual:
                if not findings:
                    findings = context_findings(store, source, query, speech_query)
                    if anchor_time is not None:
                        findings = [hit for hit in findings if hit["start"] <= anchor_time < hit["end"]]
                suggestions = []
                if (suggest_visual and not findings and anchor_time is None and allows_visual_suggestions(query)
                        and source["encoder"] == encoder.identity):
                    with stage("visual_candidate_suggestions"):
                        if intent.kind in {"scene", "action", "relative"}:
                            suggestions, _ = precise_visual_candidates(db, source, encoder, query, intent=intent.kind)
                        else:
                            suggestions, _ = retrieve(db, source, encoder, query, transcripts, only_visual=True)
                    suggestions = suggestions[:4]
                return indexed_response(query, source, intent, findings, suggestions,
                                        store.view(source_id)["coverage"], profile, started)
    if intent.kind in {"scene", "action", "relative"}:
        transcripts = False  # A spoken mention cannot verify a visible claim.
    assert_original(source)
    if source["encoder"] != encoder.identity:
        raise ValueError("The visual encoder changed. Register this path again to refresh the index.")
    sid = key(source["fingerprint"], source["visual_version"], claim_text(query),
              settings.model_scope, PROMPTS, config, "phase3-grounding-v3", PRECISE_VISUAL_VERSION, intent.kind, intent.direction, transcripts,
              *((scene_confirmation(query),) if intent.kind == "scene" and scene_confirmation(query) else ()))
    if control is None:
        with store.connect() as db:
            cached = db.execute(
                "SELECT body,revision FROM investigation WHERE source=? AND key=?",
                (source_id, sid),
            ).fetchone()
            if cached:
                prior = finalize_investigation(json.loads(cached["body"]))
                exact = cached["revision"] == source["revision"]
                finding = (not exhaustive and prior.get("source_search_status") == source["status"] == "complete"
                           and prior.get("verdict") == "supported" and bool(prior.get("clips"))
                           and all(clip.get("basis") in {"visible_change", "visible_state"}
                                   for clip in prior["clips"]))
                if exact or finding:
                    assert_original(source)
                    return prior | {"cached": True, "cache_mode": "exact" if exact else "verified_finding",
                                    "findings": findings,
                                    "profile": profile.metrics(), "elapsed_seconds": perf_counter() - started}
            db.execute("BEGIN")
            revision = db.execute("SELECT revision FROM source WHERE id=?", (source_id,)).fetchone()["revision"]
            with stage("candidate_retrieval"):
                if anchor_time is not None:
                    if anchor_time >= source["duration"]:
                        raise ValueError("The requested clock time falls outside this recording.")
                    emphasis = dict(start=max(0, anchor_time - 4 * US),
                                    end=min(source["duration"], anchor_time + 4 * US), ranks={})
                    candidates, phrases = [emphasis], [query]
                else:
                    if intent.kind in {"scene", "action", "relative"}:
                        candidates, phrases = progressive_visual_candidates(db, source, encoder, query, intent=intent.kind)
                    else:
                        candidates, phrases = retrieve(db, source, encoder, query, transcripts)
    else:
        start, end = control
        if not 0 <= start < end <= source["duration"]:
            raise ValueError("Invalid diagnostic control interval.")
        candidates, phrases = [dict(start=start, end=end, ranks={})], [query]
        revision = source["revision"]
    retrieval_seconds = perf_counter() - started
    if not candidates:
        raise ValueError("No searchable visual evidence yet. Retry after the first chunk commits.")

    checked = []
    sampler = FrameSampler(store, source)
    is_scene = intent.kind == "scene" and settings.packet_strategy != "baseline"
    initial = 1 if is_scene else settings.initial_candidates
    maximum = settings.max_candidates
    parent_budget = active_budget.get()
    until = min(started + settings.query_seconds, parent_budget.until) if parent_budget else started + settings.query_seconds
    budget = Budget(until, cancelled) if settings.provider == "deepseek" else None
    unfinished = False
    if budget:
        try:
            reasoner.authorize(source, {"frames", "context"})
        except ConfigurationError:
            if not findings:
                raise
            response = indexed_response(query, source, intent, findings, [],
                                        store.view(source_id)["coverage"], profile, started)
            response["coverage"] += " Visual verification requires provider authorization."
            return response

        def inspect(candidate):
            return inspect_candidate(store, reasoner, settings, source, query, candidate,
                                     intent=intent, persist=persist, transcripts=transcripts)

        processed = 0
        while processed < min(maximum, len(candidates)):
            if not budget.remaining() or (cancelled and cancelled.is_set()):
                break
            width = min(settings.query_workers, maximum - processed, len(candidates) - processed)
            if not processed and not exhaustive:
                width = min(width, initial)
            rows, incomplete_wave = inspect_parallel(
                candidates[processed:processed + width], budget, width, inspect, profile)
            checked.extend(rows)
            unfinished |= incomplete_wave
            processed += width
            if checked and any(row["verdict"] == "supported" for row in checked):
                if not exhaustive or (requested_multiple(query) and not words & {"all", "each", "every"}
                                      and len(distinct_occurrences([row for row in checked
                                                                    if row["verdict"] == "supported"])) >= 2):
                    break
    else:
        for number, candidate in enumerate(candidates[:maximum]):
            if (number >= initial and not exhaustive
                    and any(row["verdict"] == "supported" for row in checked)):
                break
            checked.append(inspect_candidate(store, reasoner, settings, source, query, candidate, sampler=sampler,
                                             intent=intent, persist=persist, transcripts=transcripts))
            if (requested_multiple(query) and not words & {"all", "each", "every"}
                    and len(distinct_occurrences([row for row in checked if row["verdict"] == "supported"])) >= 2):
                break
    if intent.kind == "action" and not any(row["verdict"] == "supported" for row in checked):
        def could_retry(row):
            hint = row.get("transition_hint", {})
            return row["verdict"] == "insufficient" and (
                row["evidence"] or hint.get("after") not in {None, "unknown"}
            )

        ambiguous = next((row for row in checked if could_retry(row)), None)
        if ambiguous and (control is None or settings.packet_strategy == "adaptive"):
            target = ambiguous.get("transition_hint", {}).get("after")
            number = int(target[1:]) - 1 if target and target[1:].isdigit() else -1
            sampled = ambiguous["sampled_frames"]
            focus = sampled[number]["time"] if 0 <= number < len(sampled) else None
            from contextlib import nullcontext

            try:
                with budget.use(settings.query_thinking) if budget else nullcontext():
                    checked.append(inspect_candidate(store, reasoner, settings, source, query,
                                                     ambiguous["candidate"], True, sampler, focus,
                                                     intent=intent, persist=persist, transcripts=transcripts))
            except QueryStopped:
                unfinished = True

    supported = [row for row in checked if row["verdict"] == "supported"]
    clips = []
    for item in supported:
        if len(clips) >= (4 if exhaustive or settings.packet_strategy == "baseline" else 1):
            break
        with stage("boundary_refinement"):
            if "before_us" in item:
                before, after = item["before_us"], item["after_us"]
                if any(abs(clip.get("after_us", -10 * US) - after) < US for clip in clips):
                    continue
                bounds = dict(start=max(item["start"], before - 400_000),
                              end=min(item["end"], after + 600_000),
                              boundary=dict(basis="sampled_transition", onset=[before, after], ending=[None, None],
                                            uncertainty="The change occurs between these two observed states."),
                              boundary_evidence=[])
            elif not (bounds := compact_playback(item, source["duration"])):
                bounds = (dict(start=item["start"], end=item["end"], boundary_evidence=[])
                          if budget else refine(store, reasoner, source, query, item, persist=persist))
            clips.append(item | bounds)
    indexed = store.view(source_id)["coverage"]["indexed_us"]
    scope = searched_scope(checked, source, indexed)
    scope["mode"] = "clock_anchor" if anchor_time is not None else "ranked_retrieval"
    scope["shortlisted_intervals"] = min(maximum, len(candidates))
    scope["deadline_reached"] = bool(budget and not budget.remaining())
    scope["incomplete_inspection"] = unfinished
    scope["cancelled"] = bool(cancelled and cancelled.is_set())
    answer = clips[0]["answer"] if clips else (
        f"Insufficient evidence in {scope['candidate_count']} inspected intervals "
        f"covering {scope['inspected_core_us'] / US:.1f} seconds of candidate cores."
    )
    if findings and not clips:
        answer = "Indexed evidence remains available below. No additional visual confirmation was completed."
    if scope["deadline_reached"] or unfinished:
        answer += " The inspection time limit left some candidates unfinished."
    if scope["cancelled"]:
        answer += " The query was cancelled."
    assert_original(source)
    response = dict(
        query=query, answer=answer, source=source_id, filename=Path(source["path"]).name,
        verdict="supported" if supported else "indexed" if findings else "insufficient",
        clips=clips, findings=findings, can_investigate=False, model_config=config,
        profile=profile.metrics(), cache_mode="fresh", intent=intent.kind, searched_scope=scope,
        checked=checked, candidates=candidates, reformulations=phrases, cached=False,
        inspected_intervals=len({(row["candidate"]["start"], row["candidate"]["end"]) for row in checked}),
        retrieval_seconds=retrieval_seconds, elapsed_seconds=perf_counter() - started,
        coverage=(f"Visual index covers {indexed / US:.1f} of {source['duration'] / US:.1f} seconds. "
                  f"Inspected {scope['candidate_count']} candidate intervals using sampled frames. "
                  "Uninspected intervals and unsampled frames remain open."),
        source_search_status=source["status"], source_context_status=source["context_status"],
        index_revision=revision, diagnostic=control is not None,
    )
    response = finalize_investigation(response)
    if control is not None or not persist or scope["deadline_reached"] or scope["cancelled"] or unfinished:
        return response | {"elapsed_seconds": perf_counter() - started, "profile": profile.metrics()}
    with stage("database_writes"), store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        current_revision = db.execute("SELECT revision FROM source WHERE id=?", (source_id,)).fetchone()["revision"]
        added = False
        existing = db.execute("SELECT claim,start,end FROM event WHERE source=?", (source_id,)).fetchall()
        for event in response["clips"] if response["verdict"] == "supported" else ():
            if any(claim_text(row["claim"]) == claim_text(query)
                   and row["start"] < event["end"] and event["start"] < row["end"] for row in existing):
                continue
            event_id = key(source_id, source["fingerprint"], claim_text(query), settings.model_scope,
                           config, [row["id"] for row in event["evidence"]])
            created = db.execute("INSERT OR IGNORE INTO event VALUES (?,?,?,?,?,?,?)",
                                 (event_id, source_id, query, event["start"], event["end"],
                                  encode(event), settings.reasoner_version))
            if created.rowcount:
                add_text(db, "event", source_id, event_id, event["start"], event["end"],
                         " ".join((query, event["actor"], event["target"], event["observed_action"])))
                added = True
        if added:
            revise(db, source_id)
        compatible_revision = revision + int(added and current_revision == revision)
        db.execute(
            "INSERT OR REPLACE INTO investigation VALUES (?,?,?,?)",
            (source_id, sid, compatible_revision, encode(response)),
        )
    return response
