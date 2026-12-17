"""Bounded inspection of original frames for candidate visible reactions."""
import json
import re
from io import BytesIO

from av.error import FFmpegError
from PIL import Image, ImageChops, ImageStat

from .config import ConfigurationError, US, key
from .media import Frame, OriginalFrameMissing, frame_at_clock
from .original_frames import load_original_frame, load_original_frames
from .reasoner import InvalidModelOutput, ModelError, array_of, choice, conforms, object_schema, short_text
from .reasoner_errors import QueryStopped
from .telemetry import progress, stage

SIGNALS = re.compile(r"\b(?:laugh\w*|smil\w*|nod\w*|gasp\w*|reac\w*|grin\w*)\b", re.I)


def same_shot(left, right):
    if not 0 < right.at-left.at <= 2_100_000:
        return False
    with Image.open(BytesIO(left.jpeg)) as a, Image.open(BytesIO(right.jpeg)) as b:
        diff=ImageChops.difference(a.convert("RGB").resize((64,36)), b.convert("RGB").resize((64,36)))
        return sum(ImageStat.Stat(diff).mean)/3 < 27


def sample_original(source, row):
    return sample_originals(source, [row])[row["id"]]


def sample_originals(source, rows, **options):
    with stage("original_frame_decode"):
        decoded = load_original_frames(source, rows, **options)
    return {row["id"]: Frame(row["id"], row["time"], row["pts"], row["time_base"], row["image"],
                             decoded[row["id"]], row["flags"]) for row in rows if row["id"] in decoded}


VISUAL_REQUIREMENTS = ("presence", "attributes", "actor", "interaction", "action", "sequence")
ORDERED_REQUIREMENTS = {"interaction", "action", "sequence"}


def predicate_requirements(query, invoke):
    """Determine requirements from the question alone, before seeing any candidates."""
    schema = object_schema(dict(required=array_of(choice(VISUAL_REQUIREMENTS), len(VISUAL_REQUIREMENTS))))
    result = invoke(
        "Identify the requirements of one occurrence of this request. Return all required evidence types. "
        "presence means the object is visible; attributes means requested features; actor means a specific "
        "person, role or participant is the one performing the act; interaction means an actor operates or "
        "interacts with a target; action means behavior or state change; sequence means ordered subevents. "
        "For an actor operating an object require actor, interaction and action. Do not answer the question. "
        "Use object presence alone only for pure sightings. Request: " + json.dumps(query, ensure_ascii=False),
        schema, 180, "predicate_requirements")
    required = set(result["required"])
    if re.search(r"\b(?:person|player|operator|participant|speaker|driver|pilot|performer|someone)\b"
                 r".{0,45}\b(?:operat\w*|us(?:es?|ing|ed)|handle\w*|interact\w*|"
                 r"driv\w*|fl(?:y|ies|ying|ew)|controll?\w*)\b", query, re.I):
        required.add("interaction")
    # An explicit actor/target relationship cannot be reduced to a sighting by the planner.
    if "interaction" in required:
        required.update(("actor", "action"))
    return tuple(name for name in VISUAL_REQUIREMENTS if name in required)


def verify_occurrence_frames(store, reasoner, source, start, end, predicate, budget, *, required, on_inspected=None,
                             anchor_at=None):
    """Verify the original request against ordered original frames within one interval."""
    if not required:
        return None
    with budget.use():
        reasoner.authorize(source, {"context", "frames"})
        with store.connect() as db:
            indexed = db.execute("""SELECT id,time,pts,time_base,image,flags FROM frame
                WHERE source=? AND time>=? AND time<? AND flags&1<>0 ORDER BY time,id LIMIT 180""",
                (source["id"], start, end)).fetchall()
        distinct_times = {row["time"]: row for row in reversed(indexed)}
        indexed = [distinct_times[at] for at in sorted(distinct_times)]
        minimum = 2 if ORDERED_REQUIREMENTS.intersection(required) else 1
        if len(indexed) < minimum:
            return None
        steps = min(3 if anchor_at is not None and minimum == 1 else 5, len(indexed))
        picks = [indexed[i*(len(indexed)-1)//max(1, steps-1)] for i in range(steps)]
        if anchor_at is not None:
            nearest = min(indexed, key=lambda row: abs(row["time"] - anchor_at))
            if nearest not in picks:
                replace_at = min(range(len(picks)), key=lambda index: abs(picks[index]["time"] - anchor_at))
                picks[replace_at] = nearest
        frames = sample_originals(source, picks, gap_us=4*US, skip_unavailable=True, min_remaining=2)
        images = {f"F{i}": frames[row["id"]] for i, row in enumerate(picks, 1) if row["id"] in frames}
        if len(images) < minimum:
            return None
        criterion = object_schema(dict(state=choice(["supported", "contradicted", "unresolved"]),
                                       observation=short_text(250),
                                       refs=array_of(choice(list(images)), len(images))))
        schema = object_schema(dict(checks=object_schema(dict.fromkeys(VISUAL_REQUIREMENTS, criterion))))
        result = reasoner.infer(source,
            "These original frames show one candidate interval in chronological order. Verify one "
            "occurrence of the exact requested predicate. If it contains alternatives, say which full "
            "alternative is visible. A conjunction requires the requested conditions together. "
            "For actions, cite distinct frames showing the requested behavior, actor and target. "
            "An object sighting never establishes that someone operated, touched or used it. "
            "A nearby person, label, viewpoint or resemblance cannot establish actor identity. "
            "Mark each condition separately. Actor must identify the requested actor actually doing the act. "
            "Interaction must show the connection between that actor and target, not merely simultaneous presence. "
            "Use unresolved when an actor is hidden or a relationship cannot be established. For action, interaction "
            "and sequence supply at least two distinct ordered views showing the behavior or change. "
            "Write each positive observation as a concise visible fact about this one interval. "
            "Do not count occurrences, enumerate frames in the prose, or include their labels in the observation. "
            "Put the exact supporting frame IDs in refs. "
            "Required conditions: " + json.dumps(required) + ". Predicate: " + json.dumps(predicate, ensure_ascii=False),
            schema, images.items(), limit=650, pixels=560, kind="visual_occurrence_verification")
        budget.check()
    checks, observations, support = {}, {}, {}
    for name in VISUAL_REQUIREMENTS:
        item = result["checks"][name]
        refs = set(item["refs"])
        state = item["state"]
        observation = readable_visual_text(item["observation"], occurrence=True)
        if state == "contradicted" and (not refs or not refs <= images.keys()):
            state = "unresolved"
        if state == "supported":
            if (len(refs) < (2 if name in ORDERED_REQUIREMENTS else 1) or not refs <= images.keys()
                    or not observation):
                state = "unresolved"
            else:
                observations[name] = observation
        if state == "supported" and name == "sequence":
            times = [images[ref].at for ref in item["refs"]]
            if times != sorted(set(times)):
                state = "unresolved"
                observations.pop(name)
        checks[name] = state
        if state == "supported":
            support[name] = refs
    if "interaction" in required and checks["interaction"] == "supported":
        linked = support["interaction"]
        if not (linked & support.get("actor", set()) and linked & support.get("action", set())):
            checks["interaction"] = "unresolved"
    verified = all(checks[name] == "supported" for name in required)
    if verified:
        # Independently check what the recorded observations entail. A positive
        # criterion label cannot overrule a missing actor or action in its description.
        review_schema = object_schema(dict(states=object_schema(dict.fromkeys(
            required, choice(["supported", "contradicted", "unresolved"])))))
        try:
            with budget.use():
                review = reasoner.infer(source,
                    "Decide whether these frame observations establish each condition of the original request. "
                    "Use unresolved when the observations do not establish the requested actor, relationship, "
                    "action, appearance or sequence. Generic presence or motion is insufficient for an actor "
                    "doing something. Judge only what the supplied observations say; do not fill missing facts. "
                    "Request: " + json.dumps(predicate, ensure_ascii=False) + " Observations: "
                    + json.dumps({name: observations[name] for name in required}, ensure_ascii=False),
                    review_schema, limit=200, kind="visual_occurrence_claim_review")
                budget.check()
            checks.update(review["states"])
        except (ConfigurationError, ModelError, QueryStopped):
            if on_inspected is not None:
                raise
            checks.update((name, "unresolved") for name in required)
        verified = all(checks[name] == "supported" for name in required)
    if on_inspected is not None:
        on_inspected()
    if not observations:
        return None
    included = required if verified else tuple(name for name in observations if checks[name] == "supported")
    if not included:
        return None
    ref_ids = set().union(*(support[name] for name in included))
    cited = sorted((images[ref] for ref in ref_ids), key=lambda frame: frame.at)
    return dict(id=key("visual-occurrence", source["id"], predicate, [frame.id for frame in cited]),
                video_id=source["id"], start=cited[0].at, end=min(end, cited[-1].at+1),
                kind="sampled_frame_observation",
                answer=" ".join(dict.fromkeys(observations[name] for name in included if name in observations)),
                evidence=[dict(kind="frame", **frame.reference()) for frame in cited],
                occurrence_verified=verified, verification="ordered_original_frames",
                predicate_requirements={name: checks[name] for name in required})


def omit_unrequested_reading(description):
    """Keep visible context without endorsing unasked-for exact lettering."""
    quoted = r"""(?:"[^"]+"|“[^”]+”|'[^']+')"""
    result = re.sub(r"\s+(?:reading|titled|label(?:l)?ed|named|that says)\s+" + quoted,
                    "", description, flags=re.I)
    return result.strip()


FRAME_LABEL = r"\bF\d+\b"
FRAME_LIST = rf"(?:frames?\s+)?{FRAME_LABEL}(?:\s*(?:,\s*(?:and\s+)?|[/–—-]\s*|\s+and\s+)(?:frames?\s+)?{FRAME_LABEL})*"
OCCURRENCE_TALLY = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|multiple|several)"
                              r"\s+(?:(?:separate|distinct|different|ordered|visible)\s+)*"
                              r"(?:moments?|occurrences?|sightings?|instances?)\b", re.I)


def readable_visual_text(text, *, occurrence=False, timestamps=None):
    if timestamps:
        text = re.sub(FRAME_LABEL, lambda match: timestamps.get(match[0].upper().lstrip("F0"), match[0]),
                      text, flags=re.I)
    if occurrence:
        text = re.sub(r",\s*(?:providing|representing|counting as|showing)\s+[^.!?;]*", lambda match:
                      "" if OCCURRENCE_TALLY.search(match[0]) else match[0], text, flags=re.I)
        text = " ".join(sentence for sentence in re.split(r"(?<=[.!?])\s+", text)
                        if not OCCURRENCE_TALLY.search(sentence))
    # Remove evidence-label lists as a unit, including their introductory preposition.
    text = re.sub(rf"\s+(?:in|on|across|throughout|from)\s+(?:(?:the\s+)?(?:ordered|sampled)\s+)?{FRAME_LIST}",
                  "", text, flags=re.I)
    text = re.sub(rf"\(\s*{FRAME_LIST}\s*\)", "", text, flags=re.I)
    text = re.sub(rf"^(?:{FRAME_LIST}\s*[:–—-]\s*|(?:in|on)\s+{FRAME_LIST},?\s*)", "", text, flags=re.I)
    text = re.sub(rf"\b(?:later|earlier|ordered|sampled) frames?\s+{FRAME_LIST}", "the frames", text, flags=re.I)
    text = re.sub(rf"^{FRAME_LIST}(?=\s+(?:shows?|depicts?|contains?)\b)", "The image", text, flags=re.I)
    text = re.sub(FRAME_LIST, "", text, flags=re.I)
    text = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s{2,}", " ", text)).strip(" ,;:")
    return text[:1].upper() + text[1:] if text else ""


def inspect_clock_points(store, reasoner, source, points, query, budget, *, infer):
    """Inspect time-bound original views together. Indexed substitutes are explicitly labelled."""
    samples, rows = [], []
    for requested in points:
        if not 0 <= requested < source["duration"]:
            continue
        try:
            budget.check()
            with stage("original_frame_decode"):
                frame = frame_at_clock(source, requested, budget.check)
        except (FFmpegError, OSError, ValueError, QueryStopped):
            frame = None
        if frame is not None:
            samples.append(frame)
            ref = frame.reference()
            ref["image_url"] = (f"/api/sources/{source['id']}/original-frame/{frame.id}"
                                f"?time={frame.at}&pts={frame.pts}&time_base={frame.time_base}")
            jpeg = frame
        else:
            with store.connect() as db:
                old = db.execute("""SELECT f.*, i.jpeg FROM frame f JOIN image i ON i.hash=f.image
                                    WHERE f.source=? AND f.time BETWEEN ? AND ? AND f.flags<>0
                                    ORDER BY ABS(f.time-?),f.time LIMIT 1""",
                                 (source["id"], requested-700_000, requested+700_000, requested)).fetchone()
            if old is None:
                continue
            jpeg = Frame(old["id"], old["time"], old["pts"], old["time_base"], old["image"], old["jpeg"], old["flags"])
            ref = jpeg.reference()
        rows.append((dict(id=jpeg.id, video_id=source["id"], start=jpeg.at,
                          end=min(source["duration"], jpeg.at + 300_000), requested_at=requested,
                          indexed_substitute=frame is None, kind="frame_candidate",
                          answer="Original frame preview." if frame else "Nearby indexed frame preview.",
                          evidence=[dict(kind="frame", **ref)]), jpeg))

    compared, error = "", None
    if rows and infer:
        images = {f"F{index}": frame for index, (_, frame) in enumerate(rows, 1)}
        single = len(rows) == 1
        fields = ({"description": short_text(640)} if single else
                  {"views": object_schema({alias: short_text(320) for alias in images}),
                   "comparison": short_text(500)})
        instruction = (
            'Return {"description":"..."}. In at most two concise sentences, describe only the supplied still. '
            if single else "Describe each supplied still under its own key and summarize only visible differences. "
        )
        schema = object_schema(fields)
        try:
            with budget.use():
                progress("review")
                response = reasoner.infer(
                    source, instruction +
                    "Do not infer movement, speech or events between stills. Use empty text if unclear. "
                    "Use plain concrete nouns for visible objects. When the question asks about framing, setting, "
                    "or a general scene, include the shot scale (wide/group/close-up), all visible tabletop or "
                    "setting objects, and any visible studio or publication logo or title text as visible text "
                    "without treating it as a person's identity. "
                    "Do not put image aliases in user-facing descriptions. Question: " + query,
                    schema, images.items(), limit=650, pixels=768,
                    kind="source_clock_comparison" if len(rows) > 1 else "source_clock_frame")
                budget.check()
            if not isinstance(response, dict) or not conforms(response, schema):
                raise InvalidModelOutput("Model output failed the structured evidence contract at response.")
            for (row, _), alias in zip(rows, images, strict=True):
                value = response["description"] if single else response["views"][alias]
                if description := readable_visual_text(value):
                    row.update(kind="sampled_frame_observation", answer=description)
            if not single and len(rows) == len(points) and all(row["kind"] == "sampled_frame_observation" for row, _ in rows):
                timestamps = {str(i): f"{frame.at/US:.3f}s" for i, frame in enumerate(images.values(), 1)}
                compared = readable_visual_text(response["comparison"], timestamps=timestamps)
        except (ConfigurationError, ModelError, QueryStopped) as failure:
            error = failure
    return [row for row, _ in rows], samples, compared, error


def describe_clock_frame(store, reasoner, source, at, query, budget, *, single_slot=False):
    reasoner.authorize(source, {"context", "frames"})
    with store.connect() as db:
        row = db.execute("""SELECT id,time,pts,time_base,image,flags FROM frame
            WHERE source=? AND time BETWEEN ? AND ? ORDER BY ABS(time-?),time LIMIT 1""",
            (source["id"], at-700_000, at+700_000, at)).fetchone()
    if not row:
        return None
    with budget.use():
        text_query = bool(re.search(r"\b(?:text|labels?|tooltips?|legible|read|caption|inscription|on-screen title)\b", query, re.I))
        if text_query:
            with store.connect() as db:
                readings = [record[0] for record in db.execute("""SELECT text FROM screen_text
                    WHERE frame=? AND fingerprint=? ORDER BY samples DESC LIMIT 12""", (row["id"], source["fingerprint"]))]
            with stage("original_frame_decode"):
                native = load_original_frame(source, row, native=True).convert("RGB")
            full = native.copy()
            full.thumbnail((1120, 1120))
            w, h = native.size
            crop = native.crop((w//5, h//5, w*4//5, h*4//5))
            formatted = []
            for name, view in (("full frame", full), ("central detail from same frame", crop)):
                jpeg = BytesIO()
                view.save(jpeg, "JPEG", quality=93)
                formatted.append((name, Frame(row["id"], row["time"], row["pts"], row["time_base"],
                                              row["image"], jpeg.getvalue(), row["flags"])))
            frame = formatted[0][1]
            inputs = formatted
        else:
            frame = sample_original(source, row)
            inputs, readings = [("F1", frame)], []
        schema = object_schema(dict(description=short_text(480), uncertainty=short_text(220)))
        slot = (f"The image is from {frame.at/US:.2f} seconds and represents one slot in a comparison. "
                "Describe only this image. Leave the comparison to the application. Omit commentary about other times."
                if single_slot else "")
        result = reasoner.infer(source,
            "Answer directly in one or two short sentences. Include only the requested visible attributes. "
            "Use plain concrete nouns for visible objects. When asked about framing, setting, or a general scene, "
            "include the shot scale (wide/group/close-up), visible objects, and any visible studio or publication "
            "logo or title text as visible text without treating it as a person's identity. "
            "For a general scene comparison, describe objects and surroundings without quoting interface text. "
            "If a question specifically asks for text or a name, transcribe only clear lettering. "
            "An interface label cannot identify a nearby person or object unless visibly attached to it. "
            "Omit watermarks, overlays, clothing and gaze direction only when unrelated to the requested scene. "
            "Do not infer movement, identity, or off-screen events. "
            "If visible text conflicts with a local OCR suggestion, state that it is uncertain. "
            + slot + " Local OCR suggestions: " + json.dumps(readings, ensure_ascii=False) + ". Question: " + query,
            schema, inputs, limit=240, pixels=1120 if text_query else 704, kind="source_clock_frame")
    if not isinstance(result, dict) or not conforms(result, schema):
        raise InvalidModelOutput("Model output failed the structured evidence contract at response.")
    description = result["description"].strip()
    if single_slot and not text_query:
        description = omit_unrequested_reading(description)
    if not description:
        return None
    return dict(id=frame.id, video_id=source["id"], start=max(0,frame.at-250_000),
                end=min(source["duration"],frame.at+300_000), kind="sampled_frame_observation",
                answer=description, uncertainty=result["uncertainty"],
                evidence=[dict(kind="frame", **frame.reference())])


def compare_original_frames(store, reasoner, sources, rows, query, budget, *, identity=False):
    images, cited, members = [], [], []
    with budget.use():
        for sid, source in sources.items():
            budget.check()
            candidate=next((row for row in rows if row["video_id"]==sid
                            and 0 < row["end"]-row["start"] <= 40*US
                            and any(ref["kind"]=="frame" for ref in row["evidence"])),None)
            if candidate is None:
                continue
            reasoner.authorize(source, {"context","frames"})
            center = (candidate["start"]+candidate["end"])//2
            with store.connect() as db:
                refs = [ref["id"] for ref in candidate["evidence"] if ref["kind"] == "frame"]
                row=db.execute("""SELECT id,time,pts,time_base,flags,image FROM frame
                    WHERE source=? AND time>=? AND time<? AND (?=0 OR id IN (SELECT value FROM json_each(?)))
                    ORDER BY ABS(time-?),time LIMIT 1""",
                    (sid,candidate["start"],candidate["end"],int(identity),json.dumps(refs),center)).fetchone()
            if row is None:
                continue
            frame=sample_original(source,row)
            images.append((f"Recording-{list(sources).index(sid)+1}",frame))
            members.append(source)
            cited.append(dict(id=frame.id,video_id=sid,start=max(0,frame.at-300_000),
                end=min(source["duration"],frame.at+500_000),kind="sampled_frame_observation",
                answer=candidate["answer"],comparison_target=candidate.get("comparison_target"),
                evidence=[dict(kind="frame", **frame.reference())]))
            if identity and len(members) == 2:
                break
        if len(members)<2:
            return None
        fields = dict(comparable=choice([True,False],kind="boolean"))
        if identity:
            fields["identity_evidence"] = choice(["matching_distinctive_features", "conflicting_features", "insufficient"])
            fields["first_view"] = short_text(400)
            fields["second_view"] = short_text(400)
        else:
            fields["description"] = short_text(900)
        schema=object_schema(fields)
        result=reasoner.infer(members[0],
            "Each image is identified by recording order. Compare only what is actually visible "
            "in these exact examples. If any image fails to show the requested target, report comparable false. "
            "Describe the feature specified in the question for each image, then the difference. Omit unrelated observations. "
            "Use at most two short sentences. Describe the sampled displays without claiming either is the last frame. "
            + ("Compare distinctive landmarks, markings and surrounding layout across the two views. "
               "A shared category, visual style, color or resemblance cannot establish identity. When useful, "
               "Describe each recording's visible features separately in first_view and second_view. "
               "Leave identity unresolved. " if identity else "")
            + "Question: "+query, schema, images, additional_sources=members[1:],
            limit=320,pixels=576,kind="visual_cross_comparison")
    if result["comparable"] is not True:
        return None
    if not identity:
        return (result["description"], cited) if result["description"].strip() else None
    if not (result["first_view"].strip() and result["second_view"].strip()):
        return None
    assessment = {
        "matching_distinctive_features": "The AI reported matching distinctive features. Shared identity remains unverified.",
        "conflicting_features": "The AI reported conflicting features. The cited views do not establish a shared identity.",
        "insufficient": "The available views are insufficient to determine shared identity.",
    }[result["identity_evidence"]]
    descriptions = [result["first_view"], result["second_view"]]
    cited = [row | {"answer": description} for row, description in zip(cited, descriptions, strict=True)]
    return "\n\n".join(descriptions + [assessment]), cited


def verify_editorial_frames(store, reasoner, sources, rows, query, budget, *, observe_rejected=None):
    """Inspect ordered original frames strictly inside each proposed cut."""
    images, packets, members = [], {}, {}
    with budget.use():
        for index, row in enumerate(rows[:4], 1):
            if budget.remaining() < 8:
                break
            clip = row.get("recommended_clip")
            if not clip:
                continue
            sid = clip["video_id"]
            source = sources[sid]
            reasoner.authorize(source, {"context", "frames"})
            with store.connect() as db:
                indexed = db.execute("""SELECT id,time,pts,time_base,flags,image FROM frame
                    WHERE source=? AND time>=? AND time<? AND flags&1<>0 ORDER BY time LIMIT 180""",
                    (sid, clip["start"], clip["end"])).fetchall()
            if len(indexed) < 2:
                continue
            alias = f"C{index}"
            if row.get("terminal"):
                pair = [indexed[0], indexed[len(indexed)//2]]
            elif indexed[-1]["time"] - indexed[0]["time"] <= 4*US:
                pair = [indexed[0], indexed[-1]]
            else:
                middle = len(indexed)//2
                pair = [indexed[middle-1], indexed[middle]]
            if pair[-1]["time"] - pair[0]["time"] <= 4*US:
                try:
                    with stage("original_frame_decode"):
                        native = load_original_frames(source, pair, native=True, gap_us=4 * US)
                except OriginalFrameMissing:
                    continue
                frames = []
                for ref in pair:
                    if ref["id"] not in native:
                        continue
                    image = native[ref["id"]]
                    image.thumbnail((704, 704))
                    jpeg = BytesIO()
                    image.convert("RGB").save(jpeg, "JPEG", quality=90)
                    frames.append(Frame(ref["id"], ref["time"], ref["pts"], ref["time_base"], ref["image"],
                                        jpeg.getvalue(), ref["flags"]))
            else:
                decoded = sample_originals(source, pair)
                frames = [decoded[ref["id"]] for ref in pair]
            if len(frames) < 2:
                continue
            refs = [dict(kind="frame", **frame.reference()) for frame in frames]
            for step, frame in enumerate(frames, 1):
                images.append((f"{alias}-F{step}", frame))
            packets[alias] = (row, refs)
            members[sid] = source
        if not packets:
            return []
        first, *rest = members.values()
        schema = object_schema(dict(cuts=array_of(object_schema(dict(
            id=choice(list(packets)), relevant=choice([True, False], kind="boolean"),
            description=short_text(420))), len(packets))))
        result = reasoner.infer(first,
            "Each cut ID groups two chronological views from one proposed continuous clip. "
            "Return whether each cut directly shows a useful example of the requested subject. "
            "Describe what the views show, including visible changes when clear. Do not infer motion, causes, "
            "off-screen events, or identity from an overlay. Describe labels as interface text, never as names "
            "for nearby objects or people. Omit exact lettering unless requested. Reject topical-only matches. "
            "For a comparison, judge whether each cut supplies one side of the requested contrast, "
            "and name that side in its description. "
            "Use only each cut's own frames. Request: " + query,
            schema, images, additional_sources=rest, limit=600, pixels=560, kind="editorial_visual_verification")
    verified = []
    seen = set()
    for item in result["cuts"]:
        alias = item["id"]
        if alias in seen or not item["relevant"] or not item["description"].strip():
            if observe_rejected is not None:
                observe_rejected(packets[alias][0])
            continue
        seen.add(alias)
        row, refs = packets[alias]
        cut = row["recommended_clip"]
        evidence = dict(id=key("editorial-frames", *(r["id"] for r in refs)), video_id=cut["video_id"],
                        kind="sampled_frame_observation", start=cut["start"], end=cut["end"],
                        answer=item["description"], evidence=refs)
        verified.append(row | {"citations": [evidence], "evidence": refs, "clip_review": "in_cut_frames"})
    return verified


def check_comparison_landmark(store, reasoner, sources, rows, target, label, budget, *, label_only=False,
                              localized=False):
    """Inspect a limited neighborhood when an indexed description omits a visible landmark name."""
    from .grounded_evidence import normalized_claim

    images, members, frame_sources = {}, {}, {}
    named_rows = [row for row in rows if row.get("comparison_target") == target]
    ocr_rows = [row for row in named_rows if row["kind"] == "screen_text"]
    for sid, source in sources.items():
        candidates = [row for row in (ocr_rows or named_rows) if row["video_id"]==sid]
        if not candidates or budget.remaining()<4:
            continue
        try:
            reasoner.authorize(source, {"context","frames"})
        except ConfigurationError:
            continue
        candidate = candidates[0]
        first = candidate["start"]
        stride = min(30*US,max(10*US,candidate["end"]-first))
        if localized:
            if label is None:
                targets = [(first+candidate["end"])//2,
                           candidate["end"] + (candidate["end"]-first)//4]
            else:
                targets = [(row["start"]+row["end"])//2 for row in candidates[:2]]
        else:
            targets = ([ref["time"] for row in candidates[:2] for ref in row["evidence"] if ref["kind"] == "frame"]
                       if ocr_rows else [first+step*stride for step in range(6) if first+step*stride < source["duration"]])
        targets = list(dict.fromkeys(targets))
        with store.connect() as db:
            frames = [db.execute("""SELECT id,time,pts,time_base,flags,image FROM frame WHERE source=?
                AND time BETWEEN ? AND ? ORDER BY ABS(time-?),time LIMIT 1""",
                (sid,at-US,at+US,at)).fetchone() for at in targets]
        frames = [row for row in frames if row is not None]
        if not frames or budget.remaining() < 4:
            continue
        try:
            decoded = sample_originals(source, frames, skip_unavailable=True, budget=budget, min_remaining=4)
        except (OSError, ValueError):
            continue
        for row in frames:
            frame = decoded.get(row["id"])
            if frame is None:
                continue
            name=f"R{list(sources).index(sid)+1}-F{len(images)+1}"
            images[name],frame_sources[name]=frame,sid
            members[sid]=source
    if not images or budget.remaining()<2:
        return None
    fields=dict(frame=choice(["unknown",*images]))
    if label is not None:
        fields["onscreen_label"] = short_text(80)
    if not label_only:
        fields["description"] = short_text(240)
    schema=object_schema(fields)
    first,*rest=members.values()
    with budget.use():
        requirement = (f"Require the image to show the exact legible label {label!r}. "
                       "If so return its frame ID and transcribe that label exactly. " if label is not None else
                       "Require all requested visible attributes in the same image. "
                       "Do not infer the object from the setting or guess any exact title. ")
        result=reasoner.infer(first,
            f"Locate the visual target {target!r}. " + requirement
            + ("" if label_only else "Describe only the immediate setting in at most 220 characters. "
               "The application adds the exact requested label from its separate field. Omit secondary text. ")
            + "If the required evidence is missing, choose unknown.",
            schema,images.items(),additional_sources=rest,limit=220,pixels=640,kind="comparison_named_landmark")
    if (result["frame"]=="unknown" or (label is not None and normalized_claim(label)!=normalized_claim(result["onscreen_label"]))
            or (not label_only and not result["description"].strip())):
        return None
    frame=images[result["frame"]]
    sid=frame_sources[result["frame"]]
    return dict(id=frame.id,video_id=sid,start=max(0,frame.at-300_000),
                end=min(sources[sid]["duration"],frame.at+500_000),kind="sampled_frame_observation",
                answer=(f'The requested label “{result["onscreen_label"]}” is visible in the original frame.'
                        if label is not None else omit_unrequested_reading(result["description"])),
                reading=result.get("onscreen_label"),comparison_target=target,
                evidence=[dict(kind="frame", **frame.reference())])


def verify_reactions(store, reasoner, source, candidates, query, budget, *, include_speech=False):
    reasoner.authorize(source, {"context", "frames"})
    sid = source["id"]
    if include_speech:
        try:
            reasoner.authorize(source, {"transcripts"})
        except ConfigurationError:
            include_speech = False
    with store.connect() as db:
        rows = db.execute("""SELECT start,end,body FROM observation WHERE source=? AND context_key=? ORDER BY start""",
                          (sid, source["context_version"] or "")).fetchall()
    chosen = [(row["start"], row["end"]) for row in candidates]
    for row in rows:
        body = json.loads(row["body"])
        if body.get("used_transcript"):
            continue
        content = " ".join([body.get("progression", ""), *body.get("activities", []), *body.get("events", []),
                            *body.get("state_changes", [])])
        if SIGNALS.search(content):
            chosen.append((row["start"], row["end"]))
    verified, tried, diagnostics = [], [], []
    for start, end in chosen:
        if len(tried) >= 4 or len(verified) >= 2 or budget.remaining() < 2:
            break
        if any(max(start,a)<min(end,b) for a,b in tried):
            continue
        tried.append((start,end))
        try:
            with budget.use():
                with store.connect() as db:
                    frames = db.execute("""SELECT id,time,pts,time_base,image,flags FROM frame
                        WHERE source=? AND time>=? AND time<? AND flags&1<>0 ORDER BY time LIMIT 40""",
                        (sid, start, end)).fetchall()
                if len(frames)<2:
                    continue
                if len(frames)>4:
                    last=len(frames)-2
                    starts=sorted({last//3,last*2//3})
                    frames=[frames[i] for i in sorted({part for i in starts for part in (i,i+1)})]
                decoded = sample_originals(source, frames)
                images = {f"F{i+1}": decoded[row["id"]] for i, row in enumerate(frames)}
                usable=[(left,right) for left,right in zip(images,list(images)[1:]) if same_shot(images[left],images[right])]
                if not usable:
                    continue
                with store.connect() as db:
                    speech=[dict(row) for row in db.execute("""SELECT id,track,start,end,text FROM transcript
                        WHERE source=? AND start>=? AND end<=? ORDER BY start LIMIT 12""",
                        (sid,max(0,start-5*US),end))] if include_speech else []
                # Do not use adjacency across the gap between alternate sampling neighborhoods.
                usable = usable[:2]
                selected_names = {name for pair in usable for name in pair}
                chronology=[dict(id=pair[0]+"-"+pair[1],start=images[pair[0]].at,end=images[pair[1]].at)
                            for pair in usable]
                pairs={x["id"]:pair for x,pair in zip(chronology,usable)}
                schema=object_schema(dict(pair=choice(["unknown",*pairs]),description=short_text(220),
                    type=choice(["none","expression","possible_reaction","contextual_reaction"]),
                    speech=choice(["unknown",*(x["id"] for x in speech)])))
                result=reasoner.infer(source,
                    "Find a change by the same identifiable participant in one of the allowed adjacent pairs. "
                    "Describe only visible behavior. A smile is not audible laughter. A reaction requires the "
                    "listener to visibly respond rather than just be shown smiling. Contextual reaction requires "
                    "the speaker and listener both visible in the same shot, clear continuity, and a synchronized "
                    "speech excerpt providing the conversational context. Do not claim causation. "
                    f"Query: {query}. Adjacent pairs (microseconds): {json.dumps(chronology)}. "
                    f"Optional synchronized speech (microseconds): {json.dumps(speech,ensure_ascii=False)}.",
                    schema,((name,frame) for name,frame in images.items() if name in selected_names),
                    transcript=bool(speech),limit=250,pixels=448,kind="visible_reaction")
                if result["pair"]=="unknown" or result["type"]=="none" or not result["description"].strip():
                    continue
                matched=pairs[result["pair"]]
                evidence=[{"kind":"frame",**images[ref].reference()} for ref in matched]
                first,last=evidence[0]["time"], evidence[1]["time"]
                spoken=next((row for row in speech if row["id"]==result["speech"]
                             and row["start"]<=last and row["end"]>=first-2*US),None)
                contextual=result["type"]=="contextual_reaction" and spoken is not None
                left=max(start,first-300_000)
                right=min(end,last+500_000)
                if contextual:
                    evidence.append(spoken | {"kind":"transcript"})
                    left=min(left,spoken["start"])
                    right=max(right,spoken["end"])
                verified.append(dict(id=key("reaction",sid,first,last), video_id=sid,
                    start=left,end=right,kind="verified_event" if contextual else "reaction_candidate",
                    reaction_grounding="contextual_reaction" if contextual else (
                        "expression" if result["type"]=="expression" else "possible_reaction"),
                    answer=result["description"],evidence=evidence,
                    uncertainty="Synchronized evidence supports a visible change during speech; cause is unverified."
                        if contextual else "Sampled original frames suggest a visible change; the context is unverified."))
        except (ConfigurationError, ModelError, QueryStopped, OSError, ValueError) as error:
            diagnostics.append(str(error))
    return verified, diagnostics, len(tried)
