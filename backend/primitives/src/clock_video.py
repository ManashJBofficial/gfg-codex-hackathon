"""Bounded original-PTS video sampling with explicit frame threading."""
from fractions import Fraction
import av
import numpy as np

from .clock_audio import timed
from .media import US, timestamp


def features(at, frame, previous):
    # The source luma in the H.264 native plane is converted only for sampled frames.
    small = frame.reformat(width=96, height=54, format="gray").to_ndarray()
    return gray_features(frame.pts, str(frame.time_base), small, previous), small


def gray_features(pts, time_base, small, previous):
    delta = None
    if previous is not None:
        difference = np.abs(small.astype(np.int16) - previous)
        delta = float(np.max(difference.reshape(6, 9, 8, 12).mean(axis=(1, 3)))) / 255
    return {"pts": pts, "time_base": time_base, "change": delta}


def frames(asset, start, end, stream_index, threads, profile=None, *, include_preroll=False):
    with timed(profile, "video_open", av.open, asset.path) as container:
        stream = container.streams[stream_index]
        stream.codec_context.thread_count = threads
        stream.codec_context.thread_type = "FRAME"
        if start:
            absolute = Fraction(start + asset.origin, US)
            timed(profile, "video_seek", container.seek, int(absolute // stream.time_base),
                  stream=stream, backward=True)
        decoder = iter(container.decode(stream))
        previous = None
        while True:
            frame = timed(profile, "video_decode", next, decoder, None)
            if frame is None:
                break
            at = timed(profile, "video_clock", timestamp, frame, asset)
            if at is None:
                continue
            if previous is not None and at < previous:
                raise ValueError("Non-monotonic video presentation time")
            previous = at
            if at >= end:
                break
            if at >= start or include_preroll:
                yield at, frame


def video_windows(asset, windows, stream, step, threads=2, profile=None):
    """Reuse decoding across adjacent chunks and reopen at a skipped checkpoint."""
    pending = iter(windows)
    current = next(pending, None)
    if current is None:
        return
    iterator = None
    try:
        while current:
            start, end = current
            pre = max(0, start - step)
            if iterator is None:
                iterator = frames(asset, pre, asset.duration, stream, threads, profile)
                sample = next(iterator, None)
                previous_gray = None
                previous_at = None
                next_at = pre
            if previous_at is None or previous_at < pre:
                previous_gray = None
            rows = []
            while sample is not None and sample[0] < end:
                at, frame = sample
                if at >= next_at:
                    next_at = start + ((at - start) // step + 1) * step
                    data, previous_gray = timed(profile, "video_resize_features", features,
                                                at, frame, previous_gray)
                    previous_at = at
                    if at >= start:
                        rows.append((at, data))
                sample = next(iterator, None)
            yield start, end, rows
            subsequent = next(pending, None)
            if (subsequent and (subsequent[0] != end or (end - start) % step)) or subsequent is None:
                iterator.close()
                iterator = None
            current = subsequent
    finally:
        if iterator is not None:
            iterator.close()
