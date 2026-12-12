"""Explicit clip-length constraints and bounded speech-backed discovery windows.

All times are microseconds. This path does not turn a duration into a clock,
modify existing short-form defaults, or infer an audiovisual event from ASR.
"""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict, dataclass
import re

US = 1_000_000
NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(), range(21))) | {'thirty': 30, 'forty': 40, 'sixty': 60}
N = r'(?:\d+(?:\.\d+)?|' + '|'.join(NUMBERS) + r')'
U = r'(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)'
AMOUNT = rf'(?P<n>{N})\s*[- ]?\s*(?P<u>{U})\b'
CLIP = r'\b(?:clips?|shorts?|excerpts?|highlights?|segments?|discussions?)\b'
REQUEST = r'\b(?:find|give|recommend|suggest|pick|select|choose|propose|show|want|need)\b'
REGION = re.compile(rf'\b(?:in|within|from|during|of)\s+(?:the\s+)?(?P<part>first|initial|last|final)\s+{AMOUNT}', re.I)
BETWEEN_CLOCKS = re.compile(r'\b(?:between|from)\s+(\d{1,3}:\d{2}(?::\d{2})?)\s+(?:and|to)\s+(\d{1,3}:\d{2}(?::\d{2})?)\b')
RANGE = re.compile(rf'\b(?:between\s+)?(?P<a>{N})\s*(?P<au>{U})?\s*(?:-|–|to|and)\s*(?P<b>{N})\s*(?P<bu>{U})\b', re.I)
COUNT = re.compile(rf'\b(?P<n>{N}|a|an)\s+(?:(?!{U}\b)[\w-]+\s+){{0,5}}(?:clips?|shorts?|excerpts?|highlights?|segments?|discussions?)\b', re.I)
# Count matching is done on text with the duration and its qualifiers masked.


def number(value):
    return float(NUMBERS[value]) if value in NUMBERS else float(value)


def micros(n, u):
    return round(number(n) * {'s': 1, 'm': 60, 'h': 3600}[u[0]] * US)


def clock(value):
    parts = list(map(int, value.split(':')))
    if any(n >= 60 for n in parts[1:]):
        return None
    total = 0
    for n in parts:
        total = total * 60 + n
    return total * US


@dataclass(frozen=True)
class ClipDuration:
    count: int
    minimum_us: int
    maximum_us: int | None
    preferred_us: int
    region_part: str = ''
    region_span_us: int = 0
    region_start_us: int | None = None
    region_end_us: int | None = None
    anchor_us: int | None = None
    start_at_us: int | None = None
    error: str = ''

    def bounds(self, duration):
        lo, hi = 0, duration
        if self.region_part == 'first':
            hi = min(hi, self.region_span_us)
        elif self.region_part == 'last':
            lo = max(0, hi - self.region_span_us)
        if self.region_start_us is not None:
            lo = max(lo, self.region_start_us)
            hi = min(hi, self.region_end_us)
        return lo, hi

    def accepts(self, start, end, duration):
        lo, hi = self.bounds(duration)
        length = end - start
        return (not self.error and lo <= start < end <= hi and length >= self.minimum_us
                and (self.maximum_us is None or length <= self.maximum_us)
                and (self.anchor_us is None or start <= self.anchor_us < end)
                and (self.start_at_us is None or start == self.start_at_us))

    def public(self):
        return asdict(self)


def parse_clip_duration(query):
    text = ' '.join(query.casefold().split())
    if not re.search(CLIP, text) or not re.search(REQUEST, text):
        return None
    # Mask scope expressions before interpreting lengths; scope is never a duration.
    region = REGION.search(text)
    interval = BETWEEN_CLOCKS.search(text)
    part = ''
    span = 0
    start = end = None
    error = ''
    masked = text
    for m in (region, interval):
        if m:
            masked = masked[:m.start()] + ' ' * (m.end()-m.start()) + masked[m.end():]
    if region:
        part = 'first' if region['part'] in {'first','initial'} else 'last'
        span = micros(region['n'], region['u'])
    if interval:
        start, end = clock(interval[1]), clock(interval[2])
        if start is None or end is None or start >= end:
            error = 'Invalid clip search interval.'
            start = end = None
    # Explicit clock anchors are preserved; a duration such as "around 5 minutes long" is not one.
    anchor = start_at = None
    clock_match = re.search(r'\b(?:at|around|near|about)\s+(\d{1,3}:\d{2}(?::\d{2})?)\b', masked)
    if clock_match:
        anchor = clock(clock_match[1])
        if re.search(r'\b(?:start(?:ing)?|begin(?:ning)?)\s*$', masked[:clock_match.start()]):
            start_at = anchor
        if anchor is None:
            error = 'Invalid clip timestamp.'
        masked = masked[:clock_match.start()] + ' '*(clock_match.end()-clock_match.start()) + masked[clock_match.end():]
    lo = hi = preferred = None
    consumed = []
    range_match = RANGE.search(masked)
    # A bare "between minute X and Y" can mean a search region, not a length.
    if range_match and not (re.search(r'\b(?:long|in length|duration|each|lasting)\b', masked)
                            or re.search(r'\b(?:clips?|segments?|excerpts?|highlights?|discussions?)\s+of\s*$', masked[:range_match.start()])):
        range_match = None
    if range_match:
        lo = micros(range_match['a'], range_match['au'] or range_match['bu'])
        hi = micros(range_match['b'], range_match['bu'])
        preferred = (lo+hi)//2
        consumed.append(range_match.span())
    else:
        for m in re.finditer(AMOUNT, masked):
            before = masked[:m.start()].rstrip()
            after = masked[m.end():].lstrip()
            # Require a length cue or a duration directly modifying the requested clip.
            prefix = re.search(r'\b(?:at least|minimum(?: of)?|no less than|more than|over|at most|maximum(?: of)?|no (?:more|longer) than|under|less than|up to|exactly|around|about|approximately|roughly)\s*$', before)
            suffix = re.match(r'^(?:long\b|in length\b|(?:at (?:least|most)|minimum|maximum)\b|(?:[\w-]+\s+){0,2}(?:clips?|shorts?|excerpts?|highlights?|segments?|discussions?)\b)', after)
            direct = bool(re.search(r'\b(?:clips?|shorts?|excerpts?|highlights?|segments?|discussions?)(?:\s+(?:of|lasting|for|with a duration of))?$', before))
            qualifier = prefix[0].strip() if prefix else ''
            is_bound = qualifier not in {'','around','about','approximately','roughly'}
            if not (suffix or direct or is_bound):
                continue
            value = micros(m['n'],m['u'])
            tail = after[:50]
            lower = bool(re.match(r'^(?:long\s+|in length\s+)?(?:minimum|at least)\b',tail) or qualifier.startswith(('at least','minimum','no less','more than','over')))
            upper = bool(re.match(r'^(?:long\s+|in length\s+)?(?:maximum|at most)\b',tail) or qualifier.startswith(('at most','maximum','no more','no longer','under','less than','up to')))
            if lower:
                lo = max(lo or 0, value + (1 if qualifier in {'more than','over'} else 0))
            elif upper:
                limit = value - (1 if qualifier in {'under','less than'} else 0)
                hi = limit if hi is None else min(hi,limit)
            elif qualifier == 'exactly':
                lo = hi = preferred = value
            else:
                preferred = value
            consumed.append((prefix.start() if prefix else m.start(), m.end()))
    if not consumed:
        return None
    if len(list(REGION.finditer(text))) > 1 or len(list(BETWEEN_CLOCKS.finditer(text))) > 1:
        error = 'Multiple clip search regions need separate requests.'
    for a,b in consumed:
        masked = masked[:a]+' '*(b-a)+masked[b:]
    # A second, unconsumed numeric time expression may be a timestamp anchor.
    numeric_anchor = re.search(rf"\b(?:at|around|near|about)\s+{AMOUNT}", masked)
    if numeric_anchor:
        at = micros(numeric_anchor['n'], numeric_anchor['u'])
        if anchor is not None and anchor != at:
            error = 'Multiple distinct clip anchors are not supported.'
        anchor = at
        if re.search(r'\b(?:start(?:ing)?|begin(?:ning)?)\s*$', masked[:numeric_anchor.start()]):
            start_at = at
        masked = masked[:numeric_anchor.start()]+' '*(numeric_anchor.end()-numeric_anchor.start())+masked[numeric_anchor.end():]
    # Keep count independent of quantities describing durations or search regions.
    count_match = COUNT.search(' '.join(masked.split()))
    count = 1
    if count_match:
        v = count_match['n']
        count = 1 if v in {'a','an'} else int(number(v))
    # Unqualified requested lengths are approximate (+/- 10%). Explicit bounds are strict.
    if preferred is not None and lo is None and hi is None:
        lo, hi = round(preferred*.9), round(preferred*1.1)
    if preferred is None:
        preferred = lo if lo is not None else min(hi, 60*US)
    if lo is None:
        lo = 1
    if hi is not None and lo > hi or lo <= 0 or preferred <= 0 or not 1 <= count <= 6:
        error = 'Clip duration bounds or count are invalid (1–6 clips per request).'
    if preferred < lo:
        preferred = lo
    if hi is not None:
        preferred = min(preferred,hi)
    if preferred > 24*3600*US:
        error = 'Requested duration exceeds the supported search limit.'
    return ClipDuration(count, lo, hi, preferred, part, span, start, end, anchor, start_at, error)


def window_rows(store, sources, spec, query, budget, limit=12, *, allow_overlap=False,
                episode_boundaries=None):
    """Rank continuous ASR windows, not synthetic concatenations or padded shorts.

    Use one track per source (most indexed words). Candidate coherence is a heuristic;
    the existing editorial reviewer must confirm relevance and standalone usefulness.
    """
    from .config import key
    from .conversation_relevance import question_topics
    from .grounded_evidence import salient_words
    from .source_units import SENTENCE, NARRATIVE, TURN
    if spec.error:
        return []
    topic_match = re.search(r'\b(?:about|regarding|concerning|on the topic of)\s+(.+)', query, re.I)
    terms = question_topics(topic_match[1], prefer_subjects=True) if topic_match else set()
    all_candidates = []
    with store.connect() as db:
        for sid, source in sources.items():
            budget.check()
            lo, hi = spec.bounds(source['duration'])
            if hi-lo < spec.minimum_us:
                continue
            tracks = defaultdict(list)
            for row in db.execute('''SELECT id,track,start,end,text FROM transcript
                    WHERE source=? AND start>=? AND end<=? AND end>start
                    ORDER BY track,start,end,id''',(sid,lo,hi)):
                tracks[row['track']].append(dict(row))
            if not tracks:
                continue
            lines = max(tracks.values(), key=lambda lane:sum(len(r['text'].split()) for r in lane))
            if not lines:
                continue
            # Monotone end values allow binary-searching duration bounds. Skip overlapping ASR tails.
            cleaned = []
            for line in lines:
                if not cleaned or line['end'] > cleaned[-1]['end']:
                    cleaned.append(line)
            lines = cleaned
            ends = [r['end'] for r in lines]
            words = [salient_words(r['text']) for r in lines]
            for i, first in enumerate(lines):
                if i % 64 == 0:
                    budget.check()
                lower = bisect_left(ends, first['start']+spec.minimum_us, i)
                target = bisect_left(ends, first['start']+spec.preferred_us, i)
                candidates = {lower, max(lower,target-1), target, target+1}
                boundaries = episode_boundaries.get(sid, ()) if episode_boundaries is not None else ()
                if episode_boundaries is not None:
                    upper = bisect_left(ends, first["start"] + (spec.maximum_us or hi-lo) + 1, i)
                    candidates.update((upper-1, (lower+upper)//2))
                    for boundary in boundaries:
                        if first["start"]+spec.minimum_us <= boundary <= first["start"]+(spec.maximum_us or hi-lo):
                            candidates.add(bisect_left(ends, boundary, i)-1)
                for j in sorted(candidates):
                    if j >= len(lines) or j < i:
                        continue
                    last = lines[j]
                    if not spec.accepts(first['start'], last['end'], source['duration']):
                        continue
                    window = lines[i:j+1]
                    # Bound local work and packets; never pretend truncated ASR is the entire cut.
                    if len(window)>500 or sum(len(r['text']) for r in window)>20_000:
                        continue
                    duration = last['end']-first['start']
                    covered = 0
                    edge = first['start']
                    for r in window:
                        covered += max(0, r['end']-max(edge,r['start']))
                        edge = max(edge,r['end'])
                    if covered < .40*duration or any(b['start']-a['end'] > 30*US for a,b in zip(window,window[1:])):
                        continue
                    overlap = len(terms & set().union(*words[i:j+1])) if terms else 0
                    if terms and not overlap:
                        continue
                    before = i==0 or SENTENCE.search(lines[i-1]['text'].strip()) or first['start']-lines[i-1]['end']>US
                    after = bool(SENTENCE.search(last['text'].strip())) or j==len(lines)-1
                    text = ' '.join(r['text'] for r in window)
                    score = (4*overlap/max(1,len(terms)) + float(bool(before)) + float(after)
                             + min(covered/duration,1) + .5*bool(NARRATIVE.search(text)) + .5*bool(TURN.search(text))
                             - abs(duration-spec.preferred_us)/max(1,spec.preferred_us))
                    if boundaries:
                        score += .75*any(abs(first["start"]-edge) <= 8*US for edge in boundaries)
                        score += .75*any(abs(last["end"]-edge) <= 8*US for edge in boundaries)
                    mid = max(range(i,j+1),key=lambda k: (len(terms & words[k]),len(words[k])))
                    chosen = list({r['id']:r for r in (first,lines[mid],last)}.values())
                    refs = [r | {'kind':'transcript'} for r in chosen]
                    row = dict(id=key('duration-window-v1',sid,first['id'],last['id']),video_id=sid,
                               start=first['start'],end=last['end'],kind='source_utterances',
                               answer=' / '.join(r['text'] for r in chosen), evidence=refs,
                               editorial=True, title='Indexed discussion candidate',
                               clip_track=first['track'], duration_window=True, score=score)
                    all_candidates.append(row)
    if episode_boundaries is not None:
        return episode_candidate_pool(all_candidates, limit, max(1, spec.preferred_us//2))
    selected = []
    for row in sorted(all_candidates,key=lambda r:(-r['score'],r['video_id'],r['start'])):
        if not allow_overlap and any(row['video_id']==old['video_id'] and max(row['start'],old['start'])<min(row['end'],old['end']) for old in selected):
            continue
        selected.append(row)
        if len(selected)>=limit:
            break
    return selected


def episode_candidate_pool(candidates, limit, bucket_us):
    """Reserve alternative native boundaries across the timeline before sequence optimization."""
    lanes = defaultdict(list)
    for row in sorted(candidates, key=lambda r: (-r["score"], r["video_id"], r["start"], r["end"])):
        lane = lanes[row["video_id"], row["start"]//bucket_us]
        duration = (row["end"]-row["start"])//max(1, bucket_us//3)
        swap = next((old for old in lane if
                     (old["end"]-old["start"])//max(1, bucket_us//3) == duration), None)
        if swap is None:
            lane.append(row)
    selected = []
    while lanes and len(selected) < limit:
        for key in list(lanes):
            selected.append(lanes[key].pop(0))
            if not lanes[key]:
                del lanes[key]
            if len(selected) == limit:
                break
    return selected
