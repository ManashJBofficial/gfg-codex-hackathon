"""On-demand H.264/AAC HLS previews for originals WebView2 cannot decode directly."""
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import subprocess
from threading import BoundedSemaphore, Lock
from uuid import uuid4

from . import paths
from .config import US


SEGMENT_US = 4 * US
SEGMENT_SECONDS = 4
MINIMUM_TRAILING_US = 500_000
PREVIEW_HEIGHT = 720
CACHE_VERSION = "hls-v1"
FFMPEG_TIMEOUT_SECONDS = 120
_LOCK_GUARD = Lock()
_LOCKS = {}
_DECODERS = BoundedSemaphore(2)
_LOG = logging.getLogger(__name__)


class PreviewError(RuntimeError):
    pass


def _streams(source):
    value = source.get("streams") or []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


def _video(source):
    in_use = source.get("video_stream")
    streams = _streams(source)
    return (next((row for row in streams if row.get("index") == in_use and row.get("codec_type") == "video"), None)
            or next((row for row in streams if row.get("codec_type") == "video"
                     and not (row.get("disposition") or {}).get("attached_pic")), None))


def _audio(source):
    streams = [row for row in _streams(source) if row.get("codec_type") == "audio"]
    return next((row for row in streams if (row.get("disposition") or {}).get("default")),
                streams[0] if streams else None)


def _layout(source):
    """Fixed four-second segments, folding a tiny trailing tail into the last one."""
    duration = max(1, int(source.get("duration") or 0))
    count = max(1, (duration + SEGMENT_US - 1) // SEGMENT_US)
    if count > 1 and duration - (count - 1) * SEGMENT_US < MINIMUM_TRAILING_US:
        count -= 1
    segments = []
    for index in range(count):
        start = index * SEGMENT_US
        end = duration if index == count - 1 else min(duration, start + SEGMENT_US)
        segments.append((start, max(1, end - start)))
    return segments


def segment_count(source):
    return len(_layout(source))


def preview_playlist(source):
    video = _video(source)
    if video is None:
        raise PreviewError("The recording has no previewable video stream.")
    segments = _layout(source)
    target = max(SEGMENT_SECONDS, math.ceil(max(duration for _, duration in segments) / US))
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{target}",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        "#EXT-X-INDEPENDENT-SEGMENTS",
    ]
    for index, (_, duration) in enumerate(segments):
        lines.extend((f"#EXTINF:{duration / US:.6f},", f"seg/{index}"))
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


def _cache_folder(source, video, audio):
    descriptor = json.dumps({
        "version": CACHE_VERSION,
        "id": source.get("id"),
        "fingerprint": source.get("fingerprint"),
        "mtime_ns": source.get("mtime_ns"),
        "size": source.get("size"),
        "video": video.get("index"),
        "audio": audio.get("index") if audio else None,
        "segment_seconds": SEGMENT_SECONDS,
        "height": PREVIEW_HEIGHT,
    }, sort_keys=True)
    return paths.data_root() / "media" / "preview" / sha256(descriptor.encode()).hexdigest()[:32]


def _video_filters(video):
    filters = []
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if width > 0 and height > PREVIEW_HEIGHT:
        scaled_height = PREVIEW_HEIGHT
        scaled_width = max(2, round(width * scaled_height / height / 2) * 2)
        filters.append(f"scale={scaled_width}:{scaled_height}")
    try:
        numerator, denominator = (float(value) for value in str(
            video.get("avg_frame_rate") or video.get("r_frame_rate") or "").split("/", 1))
        if denominator > 0 and numerator / denominator > 24:
            filters.append("fps=24")
    except (ValueError, ZeroDivisionError):
        pass
    filters.append("format=yuv420p")
    return ",".join(filters)


def _ffmpeg_command(source, path, start_us, duration_us, video, audio, destination):
    origin = int(source.get("origin") or 0)
    start = (origin + start_us) / US
    duration = duration_us / US
    command = [
        os.getenv("ASKYOURFOOTAGE_FFMPEG_EXE") or "ffmpeg",
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(path),
        "-map", f"0:{video['index']}",
    ]
    if audio is not None:
        command += ["-map", f"0:{audio['index']}"]
    command += [
        "-sn", "-dn", "-map_metadata", "-1",
        "-vf", _video_filters(video),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-g", "48", "-keyint_min", "48", "-sc_threshold", "0",
    ]
    if audio is not None:
        command += ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-ar", "48000"]
    else:
        command += ["-an"]
    command += [
        "-f", "mpegts", "-muxdelay", "0", "-muxpreload", "0",
        "-output_ts_offset", f"{start_us / US:.6f}", str(destination),
    ]
    return command


def preview_segment(source, path, index):
    video = _video(source)
    if video is None:
        raise PreviewError("The recording has no previewable video stream.")
    segments = _layout(source)
    if index < 0 or index >= len(segments):
        raise IndexError(index)
    start_us, duration_us = segments[index]
    audio = _audio(source)
    folder = _cache_folder(source, video, audio)
    destination = folder / f"{index:06d}.ts"
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK_GUARD:
        lock = _LOCKS.setdefault(str(destination), Lock())
    with lock:
        if destination.is_file() and destination.stat().st_size > 0:
            return destination
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            with _DECODERS:
                completed = subprocess.run(
                    _ffmpeg_command(source, path, start_us, duration_us, video, audio, temporary),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", timeout=FFMPEG_TIMEOUT_SECONDS,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            if completed.returncode or not temporary.is_file() or temporary.stat().st_size == 0:
                _LOG.warning("Preview segment generation failed for source %s segment %s: %s",
                             source.get("id"), index, (completed.stderr or "").strip()[:500])
                raise PreviewError("A compatible preview segment could not be generated.")
            os.replace(temporary, destination)
        except subprocess.TimeoutExpired:
            _LOG.warning("Preview segment generation timed out for source %s segment %s", source.get("id"), index)
            raise PreviewError("Compatible preview generation timed out.") from None
        except OSError as error:
            _LOG.warning("Preview segment generation could not run for source %s: %s", source.get("id"), error)
            raise PreviewError("Compatible preview generation is unavailable.") from error
        finally:
            temporary.unlink(missing_ok=True)
    return destination
