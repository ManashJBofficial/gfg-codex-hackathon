"""Sparse source-clock NVDEC sampler adapted from test2's NUT transport."""
from fractions import Fraction
from io import BytesIO
import subprocess
from tempfile import TemporaryFile

import av

from .config import DATA_ROOT, US
from src.hardware_video import NonseekableInput
from src.media import timestamp


def nvdec_incompatibility(asset, source, step):
    if source["codec_name"] not in {"hevc", "h264"}:
        return f"Unsupported NVDEC sampler codec: {source['codec_name']} (expected H.264 or HEVC)."
    if source["pix_fmt"] not in {"yuv420p", "nv12"}:
        return f"Unsupported NVDEC sampler pixel format: {source['pix_fmt']}."
    if asset.origin:
        return "NVDEC sampler requires a zero-origin source clock."
    if US % step:
        return "NVDEC sampler requires an aligned probe grid."
    return None


def samples(asset, start, end, stream, step, *, exact_pts=None):
    source = next(row for row in asset.streams if row["index"] == stream)
    reason = nvdec_incompatibility(asset, source, step)
    if reason:
        raise ValueError(reason)
    width = min(960, source["width"])
    height = max(2, round(source["height"] * width / source["width"] / 2) * 2)
    base = Fraction(source["time_base"])
    seconds = step / US
    select = f"select='isnan(prev_selected_t)+gt(floor(t/{seconds}),floor(prev_selected_t/{seconds}))'"
    if exact_pts:
        ticks = '+'.join(f'eq(pts,{value})' for value in sorted(exact_pts))
        select = f"settb=expr={base},select='{ticks}'"
    filters = f"{select},scale_cuda={width}:{height}:format=nv12,hwdownload,format=nv12"
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-copyts",
               "-ss", f"{start / US:.6f}", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
               "-i", asset.path, "-to", f"{end / US:.6f}", "-map", f"0:{stream}", "-an", "-sn",
               "-vf", filters, "-fps_mode", "passthrough", "-enc_time_base", str(base), "-pix_fmt", "nv12",
               "-threads:v", "1", "-c:v", "rawvideo", "-avoid_negative_ts", "disabled", "-f", "nut", "pipe:1"]
    if exact_pts:
        # The evidence path only transports a handful of frames. Capture them before
        # asking PyAV to probe the sparse stream, and hard-stop stalled GPU decoders.
        command[-1:-1] = ["-frames:v", str(len(exact_pts))]
        try:
            completed = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL,
                                       timeout=8, check=True,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("NVDEC evidence extraction exceeded eight seconds.") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError("NVDEC evidence extraction failed: " +
                               error.stderr[:300].decode(errors="replace")) from error
        with av.open(BytesIO(completed.stdout), format="nut") as container:
            yield from _native_frames(container, asset, start, end, base)
        return

    temporary = DATA_ROOT / "cache"
    temporary.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=temporary) as errors, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            with av.open(NonseekableInput(process.stdout), format="nut") as container:
                yield from _native_frames(container, asset, start, end, base)
            if process.wait(timeout=5):
                errors.seek(0)
                raise RuntimeError("NVDEC failed: " + errors.read(400).decode(errors="replace"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def _native_frames(container, asset, start, end, base):
    for frame in container.decode(video=0):
        native = None if frame.pts is None else frame.pts * frame.time_base / base
        if native is None or native.denominator != 1:
            raise RuntimeError("NVDEC changed the native presentation clock.")
        at = timestamp(frame, asset)
        if start <= at < end:
            frame.pts = int(native)
            frame.time_base = base
            yield at, frame
