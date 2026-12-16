from bisect import bisect_left, bisect_right
from collections import defaultdict
from difflib import get_close_matches
import re

import numpy as np

from .telemetry import progress, stage

from .config import US
from .semantic import encoder as semantic_encoder

WINDOW = 8 * US
STRIDE = 4 * US
RRF_K = 60
CANDIDATES = 12
PRECISE_VISUAL_VERSION = "precise-visual-v2"
STOP_WORDS = set((
    "a an the of in on at by from to and or for it me i we did do does can could was were is are "
    "there what when where which who how any show find see seen visible footage video clip moment "
    "when whether happen occurs about this that into with during please"
).split())
ACTION_WORDS = set((
    "attack attacks attacked attacking fight fights fighting fought battle battled kill killed "
    "shoot shoots shooting shot chase chases chasing chased hit hitting break breaks breaking "
    "open opens opened opening close closes closing throw throws threw run ran runs running "
    "hold holds holding held jump jumps jumping jumped walk walks walked walking player someone"
).split())


def tokens(phrase):
    return re.findall(r"[^\W_]+", phrase.casefold(), re.UNICODE)


def token_variants(words):
    """Equivalent joined/split forms for numeric and alphabetic expressions.

    Search indexes retain raw tokens such as ``7xp`` while a query may write
    ``7 xp`` (or vice versa). Add both forms without rewriting stored evidence.
    """
    words = list(words)
    variants = set(words)
    for left, right in zip(words, words[1:]):
        if (left.isdigit() and right.isalpha()) or (left.isalpha() and right.isdigit()):
            variants.add(left + right)
    for word in words:
        match = re.fullmatch(r"(\d+)([a-z]+)|([a-z]+)(\d+)", word)
        if match:
            variants.update(part for part in match.groups() if part)
    return variants


def reformulate(query):
    words = [word for word in tokens(query) if word not in STOP_WORDS]
    corrected = []
    for word in words:
        close = get_close_matches(word, ACTION_WORDS, n=1, cutoff=0.88) if len(word) >= 5 and word not in ACTION_WORDS else []
        corrected.append(close[0] if close else word)
    entities = [word for word in words if word not in ACTION_WORDS]
    phrases = [query, " ".join(words), " ".join(corrected)]
    if entities and entities != words:
        phrases.append(" ".join(entities))
    return list(dict.fromkeys(phrase for phrase in phrases if phrase))


def windows(duration):
    count = max(0, (duration - WINDOW + STRIDE - 1) // STRIDE)
    return [(start, min(start + WINDOW, duration)) for start in range(0, (count + 1) * STRIDE, STRIDE)]


class Timeline:
    def __init__(self, duration):
        self.windows = windows(duration)
        self.starts = [start for start, _ in self.windows]
        self.ends = [end for _, end in self.windows]

    def overlapping(self, start, end):
        return range(bisect_right(self.ends, start), bisect_left(self.starts, end))


def visual_ranks(rows, encoder, phrases, timeline, peaks=None):
    if not rows:
        return {}
    vectors = np.stack([
        np.frombuffer(row["vector"], dtype="<f2" if row["dtype"] == "f16" else "<f4")
        .astype(np.float32, copy=False) for row in rows
    ])
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    with stage("embedding_generation"):
        text_vectors = encoder.text(phrases)
    similarities = vectors @ text_vectors.T
    matrix = np.full((len(timeline.windows), len(phrases)), -np.inf)
    peak_scores = {}
    for row, scores in zip(rows, similarities, strict=True):
        for candidate in timeline.overlapping(row["time"], row["time"] + 1):
            matrix[candidate] = np.maximum(matrix[candidate], scores)
            if peaks is not None:
                support = float(scores[:min(2, len(scores))].mean())
                if support > peak_scores.get(candidate, -np.inf):
                    peaks[candidate] = row["time"]
                    peak_scores[candidate] = support
    ranks = {}
    for scores in matrix.T:
        sorted_indices = np.argsort(-scores, kind="stable")
        previous = None
        for rank, index in enumerate(sorted_indices, 1):
            score = scores[index]
            if not np.isfinite(score):
                break
            if score != previous:
                best_rank = rank
                previous = score
            index = int(index)
            ranks[index] = min(ranks.get(index, best_rank), best_rank)
    return ranks


def lexical_ranks(db, source, phrases, timeline, channel, transcripts=True):
    best = {}
    for phrase in phrases:
        raw = list(dict.fromkeys(word for word in tokens(phrase) if word not in STOP_WORDS))
        words = list(dict.fromkeys(raw + [word for word in sorted(token_variants(raw))
                                          if word not in STOP_WORDS]))[:24]
        if not words:
            continue
        terms = " AND " if channel == "keyword" else " OR "
        expression = terms.join(f'"{word}"' for word in words)
        kind = None if channel == "keyword" else channel
        hits = db.execute(
            """SELECT start,end FROM search
               WHERE search MATCH ? AND source=? AND kind<>'retired' AND (? IS NULL OR kind=?)
                 AND (kind<>'observation' OR ref IN (
                   SELECT o.id FROM observation o JOIN source s ON s.id=o.source
                   WHERE o.source=? AND o.context_key=COALESCE(s.context_version, '')
                   AND (? OR COALESCE(json_extract(o.body, '$.used_transcript'), 0)=0)))
                 AND (? OR kind<>'transcript')
               ORDER BY bm25(search), start, ref LIMIT 160""",
            (expression, source, kind, kind, source, transcripts, transcripts),
        )
        ranks = {}
        for rank, hit in enumerate(hits, 1):
            for index in timeline.overlapping(hit["start"], hit["end"]):
                ranks.setdefault(index, rank)
        for index, rank in ranks.items():
            best[index] = min(best.get(index, rank), rank)
    return best


def redundant(start, end, ranks, previous):
    overlap = min(end, previous["end"]) - max(start, previous["start"])
    return (3 * overlap >= 2 * min(end - start, previous["end"] - previous["start"])
            and ranks == previous["ranks"])


def fuse(channels, timeline, limit=CANDIDATES):
    ranks = defaultdict(dict)
    for channel, hits in channels.items():
        for interval, rank in hits.items():
            ranks[interval][channel] = rank
    sorted_hits = sorted(ranks.items(), key=lambda match: (
        -sum(1 / (RRF_K + r) for r in match[1].values()), match[0]
    ))
    if timeline.ends and timeline.ends[-1] >= 600 * US:
        return diverse_long_rank(sorted_hits, ranks, channels, timeline, limit)
    result = []
    for index, contributing in sorted_hits:
        start, end = timeline.windows[index]
        if any(redundant(start, end, contributing, row) for row in result):
            continue
        result.append(dict(start=start, end=end, ranks=contributing))
        if len(result) == limit:
            break
    visual = channels.get("visual", {})
    visual_only = {index: rank for index, rank in visual.items()
                   if rank <= limit and set(ranks[index]) == {"visual"}}
    if visual_only and not any(set(hit["ranks"]) == {"visual"} for hit in result):
        for index in sorted(visual_only, key=visual_only.get):
            start, end = timeline.windows[index]
            earlier = result[:limit - 1]
            if not any(redundant(start, end, ranks[index], row) for row in earlier):
                result = earlier + [dict(start=start, end=end, ranks=ranks[index])]
                break
    return result


def diverse_long_rank(fused, ranks, channels, timeline, limit):
    """Alternate ranked visual and fused evidence while suppressing nearby duplicates."""
    visual = sorted(channels.get("visual", {}), key=lambda index: (channels["visual"][index], index))
    fused_indices = [index for index, _ in fused]
    result = []
    queues = (iter(visual), iter(fused_indices))
    exhausted = set()
    while len(result) < limit and len(exhausted) < len(queues):
        for q, candidates in enumerate(queues):
            if len(result) >= limit:
                break
            for index in candidates:
                start, end = timeline.windows[index]
                if any(abs(start - row["start"]) < 20 * US for row in result):
                    continue
                result.append(dict(start=start, end=end, ranks=ranks[index]))
                break
            else:
                exhausted.add(q)
    return result


def semantic_ranks(db, source, phrases, timeline, transcripts):
    rows = db.execute("""SELECT o.start,o.end,b.model,b.vector FROM observation_embedding b
        JOIN observation o ON o.id=b.observation WHERE o.source=? AND o.context_key=?
        AND (? OR COALESCE(json_extract(o.body, '$.used_transcript'), 0)=0)""",
        (source["id"], source["context_version"], transcripts)).fetchall()
    dense = semantic_encoder() if rows else None
    if not dense:
        return {}
    matching = [row for row in rows if row["model"] == dense.id]
    if not matching:
        return {}
    vectors = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in matching])
    with stage("semantic_query_embedding"):
        queries = dense.encode(phrases, query=True)
    scores = (vectors @ queries.T).max(axis=1)
    ranked = {}
    for rank, index in enumerate(np.argsort(-scores, kind="stable"), 1):
        hit = matching[index]
        for win in timeline.overlapping(hit["start"], hit["end"]):
            ranked.setdefault(win, rank)
    return ranked


def retrieve(db, source, encoder, query, transcripts=True, *, only_visual=False):
    source_id = source["id"]
    with stage("query_interpretation"):
        phrases = reformulate(query)
    timeline = Timeline(source["duration"])
    progress("visual")
    rows = db.execute(
        """SELECT frame.time, embedding.vector, embedding.dtype FROM frame
           JOIN embedding ON frame.image=embedding.image AND embedding.model=?
           WHERE frame.source=? AND frame.flags>0 ORDER BY frame.time""",
        (source["encoder"], source_id),
    ).fetchall()
    channels = {"visual": visual_ranks(rows, encoder, phrases, timeline)}
    with stage("candidate_ranking"):
        if only_visual:
            return fuse(channels, timeline), phrases
        for channel in ("observation", "transcript", "keyword", "event"):
            channels[channel] = lexical_ranks(db, source_id, phrases, timeline, channel, transcripts)
        channels["semantic"] = semantic_ranks(db, source, phrases, timeline, transcripts)
        return fuse(channels, timeline), phrases


def visual_prompts(query):
    # Keep the whole relationship alongside short cues. Relative questions retrieve the named anchor.
    short = re.sub(r"^.*?\b(?:immediately )?(?:before|after) (?:the )?(?:view of |shot of )?", "", query,
                   flags=re.I)
    short = re.sub(r"^\s*(?:where|when|what)\b(?:\s+(?:can|could|do|does|did|is|are|was|were|"
                   r"there|i|we|you|see|find|view|shown|visible))*\s*", "", short, flags=re.I)
    short = re.sub(r"^\s*(?:show(?: me)?|find|locate)\s+(?:multiple moments where\s+)?", "", short, flags=re.I)
    short = short.rstrip(" ?.!").strip()
    cues = [part.strip() for part in re.split(r"\s+(?:in|inside|with|and|from)\s+", short)
            if len(set(tokens(part)) - STOP_WORDS) >= 2]
    if re.search(r"\b(?:from above|overhead|aerial)\b", short, re.I):
        subject = re.sub(r"\b(?:from above|in daylight|overhead|aerial)\b", "", short, flags=re.I).strip()
        cues.append("aerial view of " + subject)
    return list(dict.fromkeys(part for part in (query, short, *cues) if part))[:6]


def precise_visual_candidates(db, source, encoder, query, *, intent="scene", limit=CANDIDATES, observe_channels=None):
    progress("visual")
    """Rank visual windows with saved frame, visual observation and verified-event priors."""
    phrases = visual_prompts(query)
    timeline = Timeline(source["duration"])
    sid = source["id"]
    with stage("visual_index_read"):
        frames = db.execute("""SELECT f.time,b.vector,b.dtype FROM frame f JOIN embedding b
            ON f.image=b.image AND b.model=? WHERE f.source=? AND f.flags>0 ORDER BY f.time""",
            (source["encoder"], sid)).fetchall()
    peaks = {}
    visual = visual_ranks(frames, encoder, phrases, timeline, peaks)
    text_phrases = list(dict.fromkeys([*reformulate(query), *phrases]))
    observations = lexical_ranks(db, sid, text_phrases, timeline, "observation", False)
    semantic = semantic_ranks(db, source, text_phrases, timeline, False)
    events = lexical_ranks(db, sid, text_phrases, timeline, "event", False)
    keywords = lexical_ranks(db, sid, text_phrases, timeline, "keyword", False)
    from .screen_text import screen_matches_db

    on_screen = {}
    ocr = {}
    for rank, item in enumerate(screen_matches_db(db, sid, query), 1):
        stamp = item["evidence"][0]["time"]
        windows = [i for i in timeline.overlapping(stamp, stamp+1) if i in visual]
        if windows:
            best = min(windows, key=lambda i: (abs(peaks[i]-stamp),i))
            ocr.setdefault(best,rank)
            on_screen.setdefault(best,stamp)
    channels = dict(visual=visual, observation=observations, semantic=semantic, event=events, keyword=keywords, ocr=ocr)
    if observe_channels is not None:
        observe_channels(timeline, channels)
    weights = (dict(visual=.45, observation=.70, semantic=2.25, event=1.45, keyword=.80)
               if intent == "action" else
               dict(visual=1.8, observation=.65, semantic=1.1, event=1.3, keyword=.75))
    weights["ocr"] = 2.4
    ranks = [{name: values[index] for name, values in channels.items() if index in values}
             for index in range(len(timeline.windows))]
    scores = [sum(weights[name] / (9 + rank) for name, rank in row.items()) for row in ranks]
    if not visual:
        return [], phrases
    ordered = sorted(visual, key=lambda i: (-scores[i], i))
    from .indexed_lookup import indexed_findings

    # Keep an entrance proposal for a strong coarse observation independently of its frame peak.
    direct = indexed_findings(db, source, query, False)
    text_entries = []
    for row in direct:
        if row["kind"] == "verified_event":
            time = next((ref["time"] for ref in row["evidence"]
                         if ref.get("kind") == "frame" and row["start"] <= ref["time"] < row["end"]), row["start"])
        else:
            time = row["start"]
        options = [i for i in timeline.overlapping(time, time+1) if i in visual]
        if options:
            text_entries.append(max(options, key=lambda i: (scores[i], timeline.starts[i])))
    visual_order = sorted(visual, key=lambda i: (visual[i], -scores[i], i))
    selected = []

    def take(order, amount, spacing):
        for i in order:
            if amount == 0:
                break
            if any(abs(timeline.starts[i] - timeline.starts[j]) < spacing for j in selected):
                continue
            selected.append(i)
            amount -= 1

    # Reserve a few frame-only proposals for brief material missing from the text index.
    take(sorted(ocr, key=ocr.get), min(limit, 2), 7 * US)
    take(ordered, min(limit - len(selected), 2), 12 * US)
    take(text_entries, min(limit - len(selected), 3), 7 * US)
    take(visual_order, min(limit - len(selected), max(1, limit // 3)), 8 * US)
    take(ordered, min(limit - len(selected), 2), 12 * US)
    neighborhoods = {j for i in selected[:4] for j in (i-2, i-1, i+1, i+2) if j in visual}
    take(sorted(neighborhoods, key=lambda i: (-scores[i], i)), min(2, limit - len(selected)), 5 * US)
    take(ordered, limit - len(selected), 7 * US)
    result = [dict(start=timeline.starts[i], end=timeline.ends[i], ranks=ranks[i],
                   peak_us=on_screen.get(i,peaks[i]), visual_proposal=True) for i in selected]
    return result, phrases


def narrow_visual_pool(pool, limit=12):
    """Keep independent primary-evidence leads ahead of overlapping hypotheses."""
    lanes = ("ocr", "keyword", "semantic", "visual", "event", "observation")
    chosen = []

    def distinct(row):
        return not any(max(0,min(row["end"],old["end"])-max(row["start"],old["start"])) >=
                       .75*min(row["end"]-row["start"],old["end"]-old["start"])
                       for old in chosen)

    # One strong proposal per lane prevents high-volume weaker channels taking every early verifier slot.
    for lane in lanes:
        candidate=next((row for row in sorted(pool,key=lambda row:row["ranks"].get(lane,10**9))
                        if row["ranks"].get(lane,10**9)<=12 and distinct(row)),None)
        if candidate:
            chosen.append(candidate)
        if len(chosen)>=limit:
            return chosen
    for row in pool:
        if distinct(row):
            chosen.append(row)
            if len(chosen)>=limit:
                break
    return chosen


def progressive_visual_candidates(db, source, encoder, query, *, intent="scene"):
    front,phrases=precise_visual_candidates(db,source,encoder,query,intent=intent)
    broad,_=precise_visual_candidates(db,source,encoder,query,intent=intent,limit=50)
    verified_front=front[:4]
    starts={row["start"] for row in verified_front}
    reserve=[row for row in narrow_visual_pool(broad,12)
             if all(abs(row["start"]-at)>=WINDOW for at in starts)]
    return verified_front+reserve[:2]+front[4:],phrases

