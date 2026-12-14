from contextlib import closing
from dataclasses import dataclass
import logging
from hashlib import sha256
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
from subprocess import TimeoutExpired

from .config import US, key, load_research
from .telemetry import active, stage

load_research()

from src.clock_video import features, frames
from src.media import probe


ANCHOR = 1
CHANGE = 2
CHANGE_NEIGHBOR = 4
ACCELERATED = 8
EVIDENCE_WIDTH = 960


@dataclass(frozen=True)
class Frame:
    id: str
    at: int
    pts: int
    time_base: str
    image: str
    jpeg: bytes
    flags: int
    ocr: tuple | None = None

    def reference(self):
        return dict(id=self.id, time=self.at, pts=self.pts, time_base=self.time_base,
                    image_url=f"/api/evidence/{self.id}")


def register_metadata(path):
    path = Path(path).expanduser()
    if not path.is_absolute() or path.anchor.startswith(("\\\\", "//")):
        raise ValueError("Enter an absolute local video path.")
    resolved = path.resolve(strict=True)
    if resolved.anchor.startswith(("\\\\", "//")) or not resolved.is_file():
        raise ValueError("Choose a regular recording on a local drive.")
    before = resolved.stat()
    try:
        asset = probe(resolved, os.path.normcase(str(resolved)), timeout=30)
    except TimeoutExpired:
        raise ValueError("Reading the recording metadata timed out. Try again or check the file.") from None
    except (KeyError, ArithmeticError):
        raise ValueError("The recording is missing required stream or duration metadata.") from None
    after = resolved.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("The video changed during registration. Try again.")
    streams = [row for row in asset.streams if row["codec_type"] == "video"
               and not row.get("disposition", {}).get("attached_pic")]
    if not streams or asset.duration <= 0:
        raise ValueError("Choose a video with a decodable visual stream and positive duration.")
    return asset, streams[0]["index"], after


def assert_original(source):
    path = Path(source["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (source["size"], source["mtime_ns"]):
        raise ValueError("The original video changed. Restore the registered recording or import the replacement from a distinct path.")
    return path


def frame_record(asset, at, frame, flags=0, prepare_ocr=None):
    image = frame.to_image() if frame.width <= EVIDENCE_WIDTH else frame.reformat(
        width=EVIDENCE_WIDTH, height=max(1, round(frame.height * EVIDENCE_WIDTH / frame.width))
    ).to_image()
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=88)
    jpeg = buffer.getvalue()
    base = str(frame.time_base)
    return Frame(key(asset.id, asset.revision, frame.pts, base), at, frame.pts, base,
                 sha256(jpeg).hexdigest(), jpeg, flags,
                 prepare_ocr(at, frame) if prepare_ocr else None)


def marks(start, end, count):
    return [start + (end - start) * i // count for i in range(count)]


def decode_samples(asset, stream, start, step, backend, *, decoder_report=None):
    if backend != "cpu":
        import av
        from .hardware import samples

        last = None
        try:
            for at, frame in samples(asset, start, asset.duration, stream, step):
                last = at
                yield at, frame, ACCELERATED
            if last is not None:
                return
            raise RuntimeError("NVDEC produced no sampled frames.")
        except (OSError, ValueError, RuntimeError, av.error.FFmpegError) as error:
            if backend == "nvdec":
                raise
            if decoder_report is not None:
                decoder_report["runtime_fallback"] = str(error)
            logging.getLogger(__name__).info("Using software video decoding: %s", error)
            if last is not None:
                start = last + 1
    for at, frame in frames(asset, start, asset.duration, stream, threads=2):
        yield at, frame, 0


def sample_chunks(asset, stream, start, chunk_us, step_us, threshold, backend="cpu", *, decoder_report=None,
                  prepare_ocr=None):
    """Decode adjacent chunks once. Commit original PTS and sampling flags per chunk."""
    previous_gray = None
    previous_probe = None
    add_neighbor = False
    left = start
    right = min(left + chunk_us, asset.duration)
    anchor = left
    next_probe = max(0, ((start - 1) // step_us) * step_us)
    samples = {}
    for at, frame, provenance in decode_samples(asset, stream, next_probe, step_us, backend,
                                                decoder_report=decoder_report):
        while at >= right:
            yield left, right, [frame_record(asset, t, item, flags, prepare_ocr)
                                for t, item, flags in sorted(samples.values(), key=lambda x: x[0])]
            samples = {}
            left = right
            right = min(left + chunk_us, asset.duration)
            anchor = left
        flags = 0
        if at >= anchor:
            flags |= ANCHOR
            anchor = left + ((at - left) // US + 1) * US
        if at >= next_probe:
            next_probe = (at // step_us + 1) * step_us
            data, previous_gray = features(at, frame, previous_gray)
            if add_neighbor:
                flags |= CHANGE_NEIGHBOR
            add_neighbor = data["change"] is not None and data["change"] >= threshold
            if add_neighbor:
                flags |= CHANGE
                if previous_probe is not None:
                    t, prior, prior_provenance = previous_probe
                    prior_flags = samples.get(prior.pts, (None, None, 0))[2]
                    samples[prior.pts] = (t, prior, prior_flags | CHANGE_NEIGHBOR | prior_provenance)
            previous_probe = (at, frame, provenance)
        if flags and at >= left:
            old_flags = samples.get(frame.pts, (None, None, 0))[2]
            samples[frame.pts] = (at, frame, old_flags | flags | provenance)
    while left < asset.duration:
        yield left, right, [frame_record(asset, t, item, flags, prepare_ocr)
                            for t, item, flags in sorted(samples.values(), key=lambda x: x[0])]
        samples = {}
        left = right
        right = min(left + chunk_us, asset.duration)


def evidence_packet(asset, stream, start, end, count, focused=None):
    """Select actual decoded frames at or after ordered target times."""
    targets = marks(start, end, count)
    if focused:
        for left, right in focused:
            left, right = max(start, left), min(end, right)
            if left < right:
                targets.extend(marks(left, right, 3))
    return timed_packet(asset, stream, start, end, targets)


def timed_packet(asset, stream, start, end, targets, *, decoder_profile=None):
    pending = iter(sorted(set(targets)))
    target = next(pending, None)
    selected = []
    for at, frame in frames(asset, start, end, stream, threads=2, profile=decoder_profile):
        if target is not None and at >= target:
            with stage("frame_jpeg_encoding"):
                selected.append(frame_record(asset, at, frame))
            while target is not None and at >= target:
                target = next(pending, None)
        if target is None:
            break
    return list({frame.id: frame for frame in selected}.values())


def frame_at_clock(source, at, check):
    """Find the original frame whose presentation covers the requested time."""
    from .store import db_asset

    assert_original(source)
    asset = db_asset(source)
    chosen = None
    with closing(frames(asset, at, min(asset.duration, at + US), source["video_stream"],
                        threads=2, include_preroll=True)) as decoded:
        for time, frame in decoded:
            check()
            if time <= at or chosen is None:
                chosen = time, frame
            if time >= at:
                break
        if chosen is not None:
            result = frame_record(asset, *chosen)
            assert_original(source)
            return result
    return None


@lru_cache(maxsize=256)
def render_for_model(jpeg, pixels=448):
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as image:
        if max(image.size) <= pixels:
            return jpeg
        return resized_jpeg(image, pixels)


def resized_jpeg(image, pixels):
    copy = image.copy()
    copy.thumbnail((pixels, pixels))
    buffer = BytesIO()
    copy.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def thumbnail(jpeg):
    return render_for_model(jpeg, 320)


class OriginalFrameMissing(ValueError):
    """The registered source did not yield the requested native frame."""


def original_evidence(source, reference, *, native=False, check=None):
    """Decode the cited native PTS from the registered original, refusing any substitute."""
    from .store import db_asset

    assert_original(source)
    at = reference["time"]
    asset = db_asset(source)
    profile = active()
    with closing(frames(asset, max(0, at - 5_000), min(asset.duration, at + 5_001),
                        source["video_stream"], threads=2,
                        profile=profile.original_frame_decoder if profile else None)) as decoded:
        for timestamp, frame in decoded:
            if check:
                check()
            if frame.pts == reference["pts"] and str(frame.time_base) == reference["time_base"]:
                record = checked_original_frame(asset, timestamp, frame, reference)
                assert_original(source)
                return frame.to_image() if native else record.jpeg
    raise OriginalFrameMissing("The exact original evidence timestamp could not be decoded.")


def checked_original_frame(asset, timestamp, frame, reference):
    record = frame_record(asset, timestamp, frame)
    expected = reference.get("image")
    if record.id != reference["id"] or (expected and not reference.get("flags", 0) & ACCELERATED
                                      and record.image != expected):
        raise ValueError("The decoded original frame no longer matches the indexed evidence.")
    return record


def original_evidence_batch(source, references, *, native=True, check=None):
    """Decode a bounded interval once and return only exact indexed originals."""
    from .store import db_asset

    ordered = sorted(references,key=lambda row:row["time"])
    if not ordered:
        return {}
    first,last=ordered[0]["time"],ordered[-1]["time"]
    if len(ordered)>64 or last-first>30*US:
        raise ValueError("Native evidence batch exceeds the bounded decode window.")
    assert_original(source)
    asset=db_asset(source)
    pending={(row["pts"],row["time_base"]):row for row in ordered}
    images = {}
    profile = active()
    with closing(frames(asset, max(0, first - 5_000), min(asset.duration, last + 5_001),
                        source["video_stream"], threads=2,
                        profile=profile.original_frame_decoder if profile else None)) as decoded:
        for stamp, frame in decoded:
            if check:
                check()
            key = (frame.pts, str(frame.time_base))
            row = pending.get(key)
            if row and row["time"] - 5_000 <= stamp <= row["time"] + 5_000:
                record = checked_original_frame(asset, stamp, frame, row)
                images[row["id"]] = frame.to_image() if native else record.jpeg
                del pending[key]
                if not pending:
                    break
    assert_original(source)
    return images
