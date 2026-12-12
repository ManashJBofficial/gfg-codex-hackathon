"""Optional HEVC/H.264 CUDA frame sampling with source PTS carried by NUT."""
from contextlib import closing
from fractions import Fraction
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

import av

from .clock_video import gray_features
from .media import US, timestamp

ROOT = Path(__file__).resolve().parents[3]


class NonseekableInput:
    def __init__(self, stream):
        self.stream=stream

    def read(self, size):
        return self.stream.read(size)

    def readable(self):
        return True

    def seekable(self):
        return False


def frames(asset,start,end,stream,step, *, native=True, image_size=None):
    source=next(s for s in asset.streams if s["index"]==stream)
    if asset.origin!=0 or start%US or step%US or not step:
        raise ValueError("CUDA sampling requires zero-origin media with whole-second grids")
    if source["pix_fmt"] not in {"yuv420p","nv12"} or source["codec_name"] not in {"hevc","h264"}:
        raise ValueError("CUDA sampling currently supports 8-bit H.264/HEVC")
    time_base=Fraction(source["time_base"])
    seconds=step//US
    video_filter=(f"select='isnan(prev_selected_t)+gte(floor((t-{start//US})/{seconds}),"
                  f"floor((prev_selected_t-{start//US})/{seconds})+1)',"
                  "hwdownload,format=nv12")
    if image_size:
        if not native or not all(16 <= n <= 1024 and n % 2 == 0 for n in image_size):
            raise ValueError('Invalid sampled image size')
        video_filter+=f',scale={image_size[0]}:{image_size[1]}'
    if not native:
        video_filter+=",scale=96:54,format=gray"
    command=["ffmpeg","-hide_banner","-nostdin","-v","error","-copyts","-ss",f"{start/US:.6f}",
             "-hwaccel","cuda","-hwaccel_output_format","cuda","-i",asset.path,"-to",f"{end/US:.6f}",
             "-map",f"0:{stream}","-an","-sn","-vf",video_filter,"-fps_mode","passthrough",
             "-enc_time_base",str(time_base),"-pix_fmt","yuv420p" if native else "gray","-threads:v","1","-c:v","rawvideo",
             "-avoid_negative_ts","disabled","-f","nut","pipe:1"]
    cache = Path(os.getenv(
        "VIDEO_PRIMITIVES_TEMP",
        str(ROOT / "runtime" / "cache" / "primitives"),
    ))
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=cache) as errors:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors,stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            with av.open(NonseekableInput(process.stdout),format="nut") as result:
                for frame in result.decode(video=0):
                    if frame.pts is None:
                        raise ValueError("CUDA samples lack source timestamps")
                    original=frame.pts*frame.time_base/time_base
                    if original.denominator!=1:
                        raise ValueError("CUDA sampling changed the source time base")
                    at=timestamp(frame,asset)
                    if start<=at<end:
                        gray=frame.reformat(format="rgb24") if image_size else (frame.reformat(width=96,height=54,format="gray") if native else frame)
                        yield at,int(original),str(time_base),gray.to_ndarray()
            if process.wait(timeout=10):
                errors.seek(0)
                raise RuntimeError("CUDA video sampling failed: "+errors.read(1000).decode(errors="replace"))
        except (av.error.FFmpegError,OSError) as exc:
            errors.seek(0)
            raise RuntimeError("Could not decode CUDA sampler output: "+errors.read(1000).decode(errors="replace")) from exc
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            process.stdout.close()


def video_windows(asset,windows,stream,step, *, native=True):
    """Decode a contiguous checkpoint run once and hold one selected frame at a time."""
    first=0
    while first<len(windows):
        last=first+1
        while last<len(windows) and windows[last-1][1]==windows[last][0] and (
                windows[last-1][1]-windows[first][0])%step==0:
            last+=1
        start,end=windows[first][0],windows[last-1][1]
        pre=max(0,start-step)
        previous=None
        with closing(frames(asset,pre,end,stream,step,native=native)) as iterator:
            item=next(iterator,None)
            for a,b in windows[first:last]:
                rows=[]
                while item is not None and item[0]<b:
                    at,pts,time_base,small=item
                    data=gray_features(pts,time_base,small,previous)
                    previous=small
                    if at>=a:
                        rows.append((at,data))
                    item=next(iterator,None)
                if not rows and b-a>=step:
                    raise ValueError("CUDA sampler returned an empty covered window")
                yield a,b,rows
        first=last
