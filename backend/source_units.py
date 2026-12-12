"""Source-contiguous candidate units derived from native utterances."""
from bisect import bisect_right
import re

from .config import US, key
from .grounded_evidence import salient_words

NARRATIVE = re.compile(r"\b(?:remember|when i|we used to|i thought|for the first time|i was|we were|at first)\b",re.I)
TURN = re.compile(r"\b(?:so then|but then|eventually|therefore|turned out|ended up|because|after that)\b",re.I)
SENTENCE = re.compile(r"[.!?][\"')]*$")


def utterance_units(db, sid):
    """Group ordered, nearby speech. Track continuity does not identify the speaker."""
    rows = db.execute("""SELECT id,track,start,end,text FROM transcript
                         WHERE source=? AND end>start ORDER BY track,start,end,id""",(sid,))
    group = []
    for raw in rows:
        row = dict(raw)
        if group:
            last = group[-1]
            gap = row["start"]-last["end"]
            shared = salient_words(last["text"]) & salient_words(row["text"])
            # Stop at a new track, a long pause, or a completed sentence followed by a topic break.
            boundary = (row["track"] != last["track"] or gap > 4*US or gap < -2*US
                        or row["end"]-group[0]["start"] > 58*US or len(group)>=9
                        or (len(group)>=3 and gap > US and SENTENCE.search(last["text"].strip()) and not shared))
            if boundary:
                yield from build_unit(sid,group)
                group = []
        group.append(row)
    yield from build_unit(sid,group)


def build_unit(sid, group):
    if len(group)<2:
        return
    start,end=group[0]["start"],max(row["end"] for row in group)
    if not 6*US <= end-start <= 58*US:
        return
    text=" ".join(row["text"].strip() for row in group)
    terms=salient_words(text)
    if len(terms)<7:
        return
    refs=[row | {"kind":"transcript"} for row in group]
    narrative=bool(NARRATIVE.search(text))
    turning=bool(TURN.search(text))
    # These are structural positions, not inferred narrative claims.
    mid=max(range(len(refs)),key=lambda i: (bool(TURN.search(refs[i]["text"])),
                                           len(salient_words(refs[i]["text"]))))
    beats=[("opening",refs[0]),("central_excerpt",refs[mid]),("closing",refs[-1])]
    yield dict(id=key("utterance-unit-v1",sid,*(row["id"] for row in refs)),video_id=sid,start=start,end=end,
               kind="source_utterances",answer=text,evidence=refs,narrative=narrative,
               story_score=2*narrative+turning+min(len(terms),30)/30,
               source_beats=[dict(role=role,id=ref["id"],start=ref["start"],end=ref["end"],text=ref["text"])
                             for role,ref in beats])


def visual_units(db, source, observations):
    """Expose distinct saved change boundaries with native frames on either side."""
    sid=source["id"]
    if not observations:
        return
    anchors=db.execute("""SELECT id,time FROM frame WHERE source=? AND flags&2<>0
                        ORDER BY time,id""",(sid,)).fetchall()
    occupied=set()
    observations=sorted(observations,key=lambda item:item["start"])
    starts=[row["start"] for row in observations]
    for change in anchors:
        t=change["time"]
        index=bisect_right(starts,t)-1
        context=observations[index] if index>=0 and t<observations[index]["end"] and observations[index].get("context") else None
        if not context or context["id"] in occupied:
            continue
        before=db.execute("""SELECT id,time FROM frame WHERE source=? AND time>=? AND time<?
                              ORDER BY time DESC LIMIT 1""",(sid,max(0,t-2*US),t)).fetchone()
        after=db.execute("""SELECT id,time FROM frame WHERE source=? AND time>? AND time<?
                             ORDER BY time LIMIT 1""",(sid,t,min(source["duration"],t+2*US))).fetchone()
        if before is None or after is None:
            continue
        occupied.add(context["id"])
        picked=(before,change,after)
        yield dict(id=key("visual-change-v1",sid,*(item["id"] for item in picked)),video_id=sid,
                   start=before["time"],end=min(source["duration"],after["time"]+250_000),
                   kind="visual_change_candidate",answer="Indexed change candidate: "+context["context"],
                   evidence=[dict(item) | {"kind":"frame"} for item in picked],
                   uncertainty="A sampled visual transition suggests a candidate. Playback is needed to confirm the action.")
