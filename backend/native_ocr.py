"""Optional native OCR within the existing visual chunk checkpoint."""
from base64 import b64encode
from io import BytesIO
import json
from queue import Empty, Full, Queue
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired
from threading import Event, Thread
from time import perf_counter

import numpy as np
from PIL import Image

from .config import ROOT, US
from .screen_text import normalize

OCR_VERSION = "windows.media.ocr:native-stream-v1"


class NativeOCR:
    def __init__(self, mode, report):
        self.mode = mode
        self.report = report
        self.results = Queue(maxsize=1)
        self.requests = Queue(maxsize=1)
        self.finished = Event()
        self.process = None
        self.thread = None
        self.writer = None
        self.last_checked = -US
        self.last_sample = -8*US
        self.previous = None
        self.report.update(mode=mode, sampled=0, recognized=0, skipped=0, inference_seconds=0.0,
                           preparation_seconds=0.0, state="pending")

    def __enter__(self):
        try:
            self.process = Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                  str(ROOT/"scripts/windows_ocr_pipe.ps1")],
                                 stdin=PIPE, stdout=PIPE, stderr=DEVNULL, encoding="utf-8", text=True)
        except OSError as error:
            self.disable(error)
            return self
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()
        self.writer = Thread(target=self.write,daemon=True)
        self.writer.start()
        self.report["state"] = "running"
        return self

    def read(self):
        for line in self.process.stdout:
            try:
                self.results.put(json.loads(line), timeout=2)
            except (ValueError, Full):
                return

    def write(self):
        while not self.finished.is_set():
            try:
                request = self.requests.get(timeout=.25)
            except Empty:
                continue
            try:
                self.process.stdin.write(request)
                self.process.stdin.flush()
            except (OSError, ValueError):
                return

    def disable(self, error):
        self.report.update(state="unavailable", error=str(error))
        self.close()

    def close(self):
        self.finished.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        for thread in (self.thread,self.writer):
            if thread:
                thread.join(timeout=2)
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()

    def __exit__(self, *_):
        if self.report["state"] == "running":
            self.report["state"] = "complete"
        self.close()

    def prepare(self, at, video_frame):
        if self.report["state"] != "running" or at-self.last_checked < US:
            return None
        self.last_checked = at
        began = perf_counter()
        if self.mode == "adaptive":
            proxy = video_frame.reformat(width=384,height=216).to_image().convert("L")
            current = np.asarray(proxy, dtype=np.int16)
            if self.previous is not None and at-self.last_sample < 8*US:
                delta = np.abs(current-self.previous).reshape(18,12,24,16).mean(axis=(1,3))
                if float(delta.max()) < 2.5:
                    self.report["skipped"] += 1
                    self.report["preparation_seconds"] += perf_counter()-began
                    return None
            self.previous = current
        image = video_frame.to_image()
        image.thumbnail((1920,1080), Image.Resampling.LANCZOS)
        from PIL import ImageOps

        width,height=image.size
        x,y=round(width*.22),round(height*.24)
        crop=image.crop((x,y,round(width*.78),round(height*.58)))
        contrast=ImageOps.grayscale(crop.resize((round(crop.width*1.75),round(crop.height*1.75)),Image.Resampling.LANCZOS))
        payloads=[]
        for variant,part,rect in (("full",image,(0,0,1,1)),
                ("detail",contrast,(x/width,y/height,crop.width/width,crop.height/height))):
            out=BytesIO()
            part.save(out,"JPEG",quality=94)
            left,top,rw,rh=rect
            payloads.append((variant,left,top,rw/part.width,rh/part.height,out.getvalue()))
        self.last_sample = at
        self.report["preparation_seconds"] += perf_counter()-began
        return tuple(payloads)

    def recognize(self, frames, stopped):
        if self.report["state"] != "running":
            return []
        reports = []
        for frame in frames:
            if frame.ocr is None or stopped():
                continue
            readings=[]
            began=perf_counter()
            for variant,left,top,sx,sy,data in frame.ocr:
                try:
                    self.requests.put(json.dumps(dict(image=b64encode(data).decode("ascii")))+"\n",timeout=1)
                    result=self.results.get(timeout=12)
                    if "error" in result:
                        raise ValueError(result["error"])
                except (OSError,ValueError,Empty,Full) as error:
                    self.disable("OCR worker did not reply." if isinstance(error,(Empty,Full)) else error)
                    break
                readings.append((variant,left,top,sx,sy,result["lines"]))
            self.report["inference_seconds"] += perf_counter()-began
            if readings:
                self.report["sampled"] += 1
                self.report["recognized"] += any(bool(row[-1]) for row in readings)
                reports.append((frame,readings))
            if self.report["state"] != "running":
                break
        return reports


def save_native_ocr(db, source, reports):
    for frame,readings in reports:
        unique=set()
        for variant,left,top,sx,sy,lines in readings:
            save_native_reading(db,source,frame,variant,left,top,sx,sy,lines,unique)


def save_native_reading(db,source,frame,variant,left,top,sx,sy,lines,unique):
    for index,line in enumerate(lines):
        text=line["text"][:360]
        term=normalize(text)
        if len(term)<4:
            continue
        words=[dict(text=word["text"],bbox=[left+x*sx,top+y*sy,w*sx,h*sy])
               for word in line["words"] for x,y,w,h in [word["bbox"]]]
        db.execute("""INSERT OR REPLACE INTO screen_text_sample VALUES(?,?,?,?,?,?,?,?,NULL)""",
                   (frame.id,OCR_VERSION,variant,source["fingerprint"],index,text,term,json.dumps(words)))
        if term in unique:
            continue
        unique.add(term)
        previous=db.execute("""SELECT st.frame,st.samples FROM screen_text st JOIN frame f ON f.id=st.frame
            WHERE f.source=? AND st.fingerprint=? AND st.normalized=? AND f.time BETWEEN ? AND ?
            ORDER BY f.time DESC LIMIT 1""",(source["id"],source["fingerprint"],term,frame.at-8*US,frame.at-1)).fetchone()
        if previous:
            db.execute("UPDATE screen_text SET samples=? WHERE frame=? AND normalized=?",
                       (previous["samples"]+1,previous["frame"],term))
        else:
            db.execute("INSERT OR IGNORE INTO screen_text VALUES(?,?,?,?,?,1)",
                       (frame.id,source["fingerprint"],text,term,OCR_VERSION))
