"""Small local previews on the source clock. These images are not evidence records."""
from contextlib import closing
from threading import BoundedSemaphore

from .media import assert_original, frames, resized_jpeg
from .original_frames import OriginalFrameCache
from .store import db_asset


PREVIEWS = OriginalFrameCache(byte_limit=4 * 1024 * 1024, entry_limit=128)
DECODERS = BoundedSemaphore(2)
NEARBY = 350_000


def playback_thumbnail(store, source, at):
    """Reuse a close indexed image, otherwise decode only around the requested instant."""
    with store.connect() as db:
        row = db.execute(
            """SELECT image.jpeg FROM frame JOIN image ON image.hash=frame.image
               WHERE frame.source=? AND frame.time BETWEEN ? AND ?
               ORDER BY abs(frame.time-?), frame.time LIMIT 1""",
            (source["id"], at - NEARBY, at + NEARBY, at),
        ).fetchone()
    if row is not None:
        return row["jpeg"]

    assert_original(source)
    asset = db_asset(source)
    cache_key = (asset.id, asset.revision, source["path"], source["mtime_ns"], source["size"],
                 source["video_stream"], asset.origin, at, 320)
    if cached := PREVIEWS.get(cache_key):
        return cached[0]
    with DECODERS:
        if cached := PREVIEWS.get(cache_key):
            return cached[0]
        # Retain the closest preceding frame and stop at the first frame at/after the target.
        closest = None
        with closing(frames(asset, max(0, at - 1_000_000), at + 1_000_001,
                            source["video_stream"], threads=1)) as decoded:
            for stamp, frame in decoded:
                if closest is None or abs(stamp - at) < abs(closest[0] - at):
                    closest = stamp, frame
                if stamp >= at:
                    break
        if closest is None:
            return None
        jpeg = resized_jpeg(closest[1].to_image(), 320)
        assert_original(source)
        PREVIEWS.put(cache_key, jpeg)
        return jpeg
