"""Read local media with original presentation timestamps."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess

import av
import numpy as np

US = 1_000_000
RATE = 16_000

def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()

def file_hash(path):
    with open(path, "rb") as source:
        return file_digest(source, "sha256").hexdigest()

def micros(seconds):
    return round(Fraction(str(seconds)) * US)

@dataclass(frozen=True)
class Asset:
    id: str
    revision: str
    path: str
    origin: int
    duration: int
    streams: list

def probe(path, asset_key=None, *, timeout=None):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Source must be a local media file")
    before = path.stat()
    revision = file_hash(path)
    info = json.loads(subprocess.check_output([
        os.getenv("ASKYOURFOOTAGE_FFPROBE_EXE", "ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json",
        str(path)
    ], stdin=subprocess.DEVNULL, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source changed during probe")
    metadata = info["format"]
    origin = micros(metadata.get("start_time", 0))
    duration = micros(metadata["duration"])
    # FFmpeg Matroska muxes can report the absolute end as format duration.
    # Use the tagged ends only for this identifiable positive-origin case.
    if origin > 0 and "matroska" in metadata["format_name"].split(","):
        tagged = []
        for stream in info["streams"]:
            clock = stream.get("tags", {}).get("DURATION")
            if clock and len(clock.split(":")) == 3:
                h, m, s = clock.split(":")
                tagged.append((int(h) * 3600 + int(m) * 60) * US + micros(s))
        if tagged and max(tagged) == duration and duration > origin:
            duration -= origin
    return Asset(digest(["asset", asset_key]) if asset_key else revision,
                 revision, str(path), origin, duration, info["streams"])

def timestamp(frame, asset):
    if frame.pts is None or not frame.time_base:
        return None
    return round(frame.pts * frame.time_base * US) - asset.origin

def decoded_video(asset, start, end, stream_index):
    with av.open(asset.path) as container:
        stream = container.streams[stream_index]
        stream.codec_context.thread_count = 2
        absolute = Fraction(start + asset.origin, US)
        if start:
            container.seek(int(absolute // stream.time_base), stream=stream, backward=True)
        previous = None
        for frame in container.decode(stream):
            at = timestamp(frame, asset)
            if at is None:
                continue
            if previous is not None and at < previous:
                raise ValueError("Non-monotonic video presentation time")
            previous = at
            if at >= end:
                break
            if at >= start:
                yield at, frame

def video_samples(asset, start, end, stream_index, step):
    sample_start = max(0, start - step)
    next_at = sample_start
    previous = None
    for at, frame in decoded_video(asset, sample_start, end, stream_index):
        if at < next_at:
            continue
        next_at = start + ((at - start) // step + 1) * step
        small = frame.reformat(width=96, height=54, format="gray").to_ndarray()
        delta = None
        if previous is not None:
            difference = np.abs(small.astype(np.int16) - previous)
            delta = float(np.max(difference.reshape(6, 9, 8, 12).mean(axis=(1, 3)))) / 255
        previous = small
        if at >= start:
            yield at, {"pts": frame.pts, "time_base": str(frame.time_base), "change": delta}

def audio_window(asset, start, end, stream_index):
    size = round(Fraction((end - start) * RATE, US))
    signal = np.zeros(size, dtype=np.float32)
    present = np.zeros(size, dtype=bool)
    with av.open(asset.path) as container:
        stream = container.streams[stream_index]
        # Preroll keeps codec and resampler edges away from the requested interval.
        absolute = Fraction(max(0, start - US) + asset.origin, US)
        if start > US:
            container.seek(int(absolute // stream.time_base), stream=stream, backward=True)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
        previous_end = None
        next_sample = None
        tolerance = 2 * round(stream.time_base * US)

        def place(output):
            nonlocal next_sample
            at = timestamp(output, asset)
            if at is None:
                return
            offset = round(Fraction((at - start) * RATE, US))
            values = output.to_ndarray()[0]
            # Coarse container time bases quantize PCM packet timestamps.
            if next_sample is not None and abs(offset - next_sample) * US <= tolerance * RATE:
                offset = next_sample
            next_sample = offset + len(values)
            left = max(0, offset)
            right = min(size, offset + len(values))
            if right > left:
                signal[left:right] = values[left - offset:right - offset]
                present[left:right] = True

        for frame in container.decode(stream):
            at = timestamp(frame, asset)
            if at is None:
                continue
            if at >= end + 100_000:
                break
            if previous_end is not None and abs(at - previous_end) > max(tolerance, 100):
                for output in resampler.resample(None):
                    place(output)
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
                next_sample = None
            previous_end = at + round(Fraction(frame.samples * US, frame.sample_rate))
            for output in resampler.resample(frame):
                place(output)
        for output in resampler.resample(None):
            place(output)
    return signal, present
