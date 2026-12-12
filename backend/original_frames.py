"""Process-local reuse of exact original evidence. Callers retain authorization."""

from collections import OrderedDict, defaultdict
from threading import Lock

from av.error import FFmpegError
from PIL import Image

from .config import US
from .deadline import active_budget
from .media import OriginalFrameMissing, assert_original, original_evidence, original_evidence_batch
from .telemetry import active


class OriginalFrameCache:
    def __init__(self, byte_limit=64 * 1024 * 1024, entry_limit=24):
        self.byte_limit, self.entry_limit = byte_limit, entry_limit
        self.bytes = 0
        self.items = OrderedDict()
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            value = self.items.get(key)
            if value is not None:
                self.items.move_to_end(key)
            return value

    def put(self, key, value):
        size = len(value) if isinstance(value, bytes) else len(value[2])
        if size > self.byte_limit or self.entry_limit <= 0:
            return
        with self.lock:
            prior = self.items.pop(key, None)
            if prior is not None:
                self.bytes -= prior[1]
            while self.items and (self.bytes + size > self.byte_limit or len(self.items) >= self.entry_limit):
                _, (_, expired_size) = self.items.popitem(last=False)
                self.bytes -= expired_size
            self.items[key] = (value, size)
            self.bytes += size


CACHE = OriginalFrameCache()


def cache_key(source, ref, native):
    return (source["id"], source["fingerprint"], source["path"], source["size"], source["mtime_ns"],
            source["video_stream"], source["origin"], ref["id"], ref["time"], ref["pts"], ref["time_base"],
            ref.get("image"), ref.get("flags", 0), "native" if native else "evidence-jpeg")


def nearby_groups(references, gap_us):
    batch = []
    for ref in sorted(references, key=lambda row: row["time"]):
        if batch and (len(batch) == 8 or ref["time"] - batch[-1]["time"] > gap_us
                      or ref["time"] - batch[0]["time"] > 4 * US):
            yield batch
            batch = []
        batch.append(ref)
    if batch:
        yield batch


def load_original_frames(source, references, *, native=False, gap_us=1_200_000, skip_unavailable=False,
                         cache=None, budget=None, min_remaining=0):
    """Recover exact originals, with per-frame seeks for missing grouped results."""
    cache = CACHE if cache is None else cache
    budget = budget or active_budget.get()
    check = budget.check if budget else None
    if check:
        check()
    assert_original(source)
    refs = {row["id"]: dict(row) for row in references}
    profile = active()
    stats = profile.original_frames if profile else defaultdict(int)
    stats["requested"] += len(refs)
    result, misses, additions = {}, [], []
    for ref in refs.values():
        key = cache_key(source, ref, native)
        cached = cache.get(key)
        if cached is None:
            misses.append(ref)
        else:
            value, _ = cached
            result[ref["id"]] = Image.frombytes(*value) if native else value
            stats["cache_hits"] += 1
    for batch in nearby_groups(misses, gap_us):
        if check:
            check()
            if budget.remaining() < min_remaining:
                break
        found = {}
        if len(batch) > 1:
            try:
                stats["grouped_decode_attempts"] += 1
                found = original_evidence_batch(source, batch, native=native, check=check)
            except (OSError, ValueError, FFmpegError):
                # Revalidate each reference through the exact single-frame path.
                pass
        for ref in batch:
            if check:
                check()
            frame_id = ref["id"]
            value = found.get(frame_id)
            if value is None:
                if budget and budget.remaining() < min_remaining:
                    continue
                try:
                    stats["single_decode_attempts"] += 1
                    value = original_evidence(source, ref, native=native, check=check)
                except (OSError, ValueError, FFmpegError):
                    if skip_unavailable:
                        continue
                    raise
            result[frame_id] = value
            if native:
                additions.append((cache_key(source, ref, native), (value.mode, value.size, value.tobytes())))
            else:
                additions.append((cache_key(source, ref, native), value))
    if check:
        check()
    assert_original(source)
    for key, value in additions:
        cache.put(key, value)
    stats["returned"] += len(result)
    return result


def load_original_frame(source, reference, **options):
    result = load_original_frames(source, [reference], **options)
    if reference["id"] not in result:
        raise OriginalFrameMissing("The exact original evidence timestamp could not be decoded.")
    return result[reference["id"]]
