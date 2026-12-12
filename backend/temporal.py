"""Original-PTS sampling and evidence validation for ordered visual claims."""
import re
from contextlib import closing

from .config import US, encode
from .context import Packet
from .deadline import active_budget
from .media import CHANGE, Frame, frame_record, frames
from .reasoner import InvalidModelOutput, choice, object_schema, short_text
from .store import db_asset


def packet_times(start, end, left, right, count, focus=None, *, reserve_core=2):
    """Reserve context and distribute the remaining budget across the candidate core."""
    context = []
    if left < start:
        context.append((left + start) // 2)
    if end < right:
        context.append((end + right) // 2)
    budget = count - len(context)
    dense = []
    if focus is not None and budget >= 5:
        dense = [max(start, focus - 300_000), min(end - 1, focus + 120_000),
                 min(end - 1, focus + 450_000)]
    dense = dense[:max(0, budget - reserve_core)]
    count_core = budget - len(dense)
    # Sample both ends of the core without relying on a frame exactly at its exclusive endpoint.
    core = [start + (end - start) * (2 * index + 1) // (2 * count_core)
            for index in range(count_core)]
    return sorted(set(context + core + dense))


def phase_positions(packet, start, end):
    return {alias: ("before" if frame.at < start else "after" if frame.at >= end else "during")
            for alias, frame in packet.images.items()}


class FrameSampler:
    """Reuse committed original JPEGs and frames decoded for overlapping query intervals."""
    def __init__(self, store, source):
        self.store = store
        self.source = source
        self.asset = db_asset(source)
        self.exact = {}
        self.last_stats = {}

    def focus(self, start, end):
        with self.store.connect() as db:
            times = [row[0] for row in db.execute(
                "SELECT time FROM frame WHERE source=? AND time>=? AND time<? AND flags & ? ORDER BY time",
                (self.source["id"], start, end, CHANGE),
            )]
        if not times:
            return start + 2 * (end - start) // 3
        # Prefer a sustained group of changes over an isolated brightness flash.
        packed = sorted(times, key=lambda t: (
            -sum(abs(t - other) <= 600_000 for other in times),
            abs(t - (start + 2 * (end - start) // 3)),
        ))
        return packed[0]

    def select(self, targets, end, *, allow_indexed=False):
        self.last_stats = dict(targets=len(set(targets)), cached_targets=0, decode_passes=0,
                               decoded_frames_yielded=0, new_jpegs=0, decode_device="cpu")
        if not targets:
            return []
        missing = sorted(target for target in set(targets) if target not in self.exact)
        if missing and allow_indexed:
            with self.store.connect() as db:
                indexed = db.execute("""SELECT f.*, COALESCE(e.jpeg,i.jpeg) AS jpeg
                    FROM frame f JOIN image i ON i.hash=f.image
                    LEFT JOIN semantic_evidence e ON e.frame=f.id
                    WHERE f.source=? AND f.flags>0 AND time BETWEEN ? AND ? AND time<?
                    ORDER BY f.time""", (self.source["id"], min(missing)-250_000,
                                          max(missing)+250_000, end)).fetchall()
            times = [row["time"] for row in indexed]
            from bisect import bisect_left

            for target in missing:
                i = bisect_left(times, target)
                nearby = indexed[max(0,i-1):i+1]
                row = min(nearby, key=lambda item: abs(item["time"]-target), default=None)
                if row is not None and abs(row["time"]-target) <= 250_000:
                    self.exact[target] = Frame(row["id"], row["time"], row["pts"], row["time_base"],
                                               row["image"], row["jpeg"], row["flags"])
        if missing:
            with self.store.connect() as db:
                for row in db.execute(
                    """SELECT frame.*, image.jpeg FROM frame JOIN image ON image.hash=frame.image
                       WHERE source=? AND time>=? AND time<=? AND image.is_thumbnail=0""",
                    (self.source["id"], min(missing) - 1, max(missing)),
                ):
                    if row["time"] in missing:
                        self.exact[row["time"]] = Frame(row["id"], row["time"], row["pts"],
                                                        row["time_base"], row["image"], row["jpeg"], row["flags"])
        self.last_stats["cached_targets"] = sum(time in self.exact for time in set(targets))
        pending = iter(target for target in missing if target not in self.exact)
        target = next(pending, None)
        if target is not None:
            self.last_stats["decode_passes"] += 1
            budget = active_budget.get()
            with closing(frames(self.asset, target, end, self.source["video_stream"], threads=2)) as stream:
                for at, decoded in stream:
                    self.last_stats["decoded_frames_yielded"] += 1
                    if budget:
                        budget.check()
                    if at < target:
                        continue
                    frame = frame_record(self.asset, at, decoded)
                    self.last_stats["new_jpegs"] += 1
                    self.exact.setdefault(at, frame)
                    while target is not None and target <= at:
                        self.exact[target] = frame
                        target = next(pending, None)
                    if target is None:
                        break
        chosen = {self.exact[time].id: self.exact[time] for time in targets
                  if time in self.exact and self.exact[time].at < end}
        return sorted(chosen.values(), key=lambda frame: frame.at)


def validate_pair(packet, candidate, before, after, during="unknown"):
    earlier, later = packet.images.get(before), packet.images.get(after)
    if (not earlier or not later or earlier.at >= later.at or earlier.image == later.image
            or not candidate["start"] <= later.at < candidate["end"]):
        raise InvalidModelOutput("A change needs distinct ordered source views and an in-interval result.")
    middle = packet.images.get(during)
    if during != "unknown" and (not middle or not earlier.at < middle.at < later.at):
        raise InvalidModelOutput("The during image is outside the cited state-change bracket.")
    return earlier, later


def visible_caption(value):
    words = re.findall(r"[^\W_]+", value.casefold())
    return (len(words) >= 2 and value.strip().casefold() not in {
        "not shown", "not visible", "unknown state", "unclear state", "not seen"
    })


def transition_turn(reasoner, source, packet, query, candidate, pixels):
    aliases = choice(["unknown", *packet.images])
    phases = phase_positions(packet, candidate["start"], candidate["end"])
    core = [alias for alias, phase in phases.items() if phase == "during"]
    earlier_choices = [alias for alias, frame in packet.images.items()
                       if core and frame.at < packet.images[core[-1]].at]
    request = (
        f"Check the requested visible action and its direction: {encode(query)}. "
        "Image time and temporal labels describe position only. Identify the same target across an "
        "earlier and a later image. Describe its visible state in each with concrete nouns. "
        "For first-person movement, compare where the camera is relative to the same place or threshold. "
        "For screen changes, compare actual screen contents. An off-camera object has an unknown state. "
        "Presence, a different camera angle by itself, and spoken intent are insufficient. "
        "Use supports_requested when the images show the exact requested direction, "
        "shows_opposite when they show its explicit inverse, or unclear.  Cite earlier and later images and optionally a middle image that "
        "shows the action. Prefer the closest clear earlier and later states around the change. "
        "Choose unknown when a reference is unavailable. The later image must be "
        f"inside {candidate['start'] / US:.3f}–{candidate['end'] / US:.3f}s. "
        f"Only these later IDs are eligible: {', '.join(core)}. The prior and later fields are captions, "
        "such as a concrete view of the target. Put frame IDs only in before, during and after."
    )
    model = reasoner.infer(source, request, object_schema(dict(
        outcome=choice(["supports_requested", "shows_opposite", "unclear"]),
        before=choice(["unknown", *earlier_choices]), after=choice(["unknown", *core]), during=aliases,
        prior=short_text(220), later=short_text(220), target=short_text(110),
    )), packet.images.items(), limit=190, pixels=pixels, phases=phases,
        kind="transition-proposal")
    if model["outcome"] == "unclear":
        return dict(verdict="insufficient", basis="unclear", evidence=[], transition_hint=model,
                    uncertainty="The sampled views do not establish the requested action and direction.")
    try:
        earlier, later = validate_pair(packet, candidate, model["before"], model["after"])
    except InvalidModelOutput as error:
        return dict(verdict="insufficient", basis="unclear", evidence=[], transition_hint=model,
                    uncertainty=str(error), rejected_reference=True)
    picked = [model["before"], model["after"]]
    evidence = packet.references(picked)
    check_prompt = (
        f"Do the ordered pictures establish this exact visible action and direction? {encode(query)}. "
        "Give the visible earlier and later states first. Both must be directly visible and about "
        "the same actor, viewpoint or target. An unshown state is unknown. Never infer contact, "
        "entry, exit, a completed change, or a keystroke from the mere presence of an object. "
        "Choose supports_requested if the pictures show the exact request. Choose shows_opposite "
        "only for its explicit inverse, otherwise unclear. Use a short answer with no timestamp."
    )
    review = reasoner.infer(source, check_prompt, object_schema(dict(
        prior=short_text(220), later=short_text(220),
        outcome=choice(["supports_requested", "shows_opposite", "unclear"]), answer=short_text(240),
    )), [(alias, packet.images[alias]) for alias in picked], limit=175, pixels=pixels,
        phases={picked[0]: "earlier", picked[1]: "later"}, kind="transition-corroboration")
    states = [review["prior"].strip(), review["later"].strip()]
    same_state = states[0].casefold() == states[1].casefold()
    if (review["outcome"] != model["outcome"] or not all(map(visible_caption, states)) or same_state):
        return dict(verdict="insufficient", basis="unclear", evidence=evidence, transition_hint=model,
                    uncertainty="The independent comparison did not corroborate the requested change.")
    evidence[0]["phase"] = "before"
    evidence[1]["phase"] = "after"
    sequence = f"{states[0]} → {states[1]}"
    answer = review["answer"] if visible_caption(review["answer"]) else sequence
    return dict(verdict="supported" if model["outcome"] == "supports_requested" else "contradicted",
                basis="visible_change", evidence=evidence, target=model["target"], actor="",
                answer=answer, observed_action=answer, sequence=sequence,
                before_us=earlier.at, after_us=later.at, transition_hint=model,
                uncertainty="The action is bracketed by sampled views.")

