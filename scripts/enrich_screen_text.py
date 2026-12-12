"""Incrementally enrich an isolated reliability index with local Windows OCR."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image, ImageOps

from backend.config import ROOT, US
from backend.media import original_evidence, original_evidence_batch
from backend.screen_text import normalize
from backend.store import Store
from scripts.video_reliability_http import WORK


def scan(store, source, start, end, step):
    with store.connect() as db:
        frames = [dict(item) for item in db.execute("""SELECT id,time,pts,time_base,image,flags FROM frame
            WHERE source=? AND time>=? AND time<? AND flags&1<>0 ORDER BY time""",
            (source["id"], start, end))]
    chosen = {}
    for frame in frames:
        chosen.setdefault((frame["time"]-start)//step,frame)
    return list(chosen.values())


def save_rows(db, results, source, frames):
    appearances = defaultdict(list)
    count = 0
    for result in sorted(results,key=lambda item:frames[item["id"]]["time"]):
        frame = frames[result["id"]]
        for text in set(result["lines"]):
            term=normalize(text)
            if len(term)>=4 and any(c.isalpha() for c in term):
                appearances[term].append((frame["time"],frame["id"],text[:360]))
    for term, occurrences in appearances.items():
        groups = []
        for stamp, fid, text in occurrences:
            if groups and stamp - groups[-1][-1][0] <= 16*US:
                groups[-1].append((stamp,fid,text))
            else:
                groups.append([(stamp,fid,text)])
        for group in groups:
            _,fid,text = group[len(group)//2]
            db.execute("""INSERT INTO screen_text VALUES(?,?,?,?,?,?) ON CONFLICT(frame,normalized)
                DO UPDATE SET samples=max(samples,excluded.samples)""",
                (fid,source["fingerprint"],text,term,"windows.media.ocr:profile",len({x[1] for x in group})))
            count+=1
    return count


def enrich(db_path, selector, start, end, step, *, cached=False, passes=3, report_only=False, batch_native=False):
    store=Store(db_path)
    with store.connect() as db:
        sources=[dict(row) for row in db.execute("SELECT * FROM source") if selector.casefold() in row["path"].casefold()]
    if len(sources)!=1:
        raise ValueError("Select exactly one recording by a unique path fragment.")
    source=sources[0]
    requested=scan(store,source,round(start*US),round(end*US),round(step*US))
    results, failures, reports, started = [], [], [], perf_counter()
    with store.connect() as db:
        cached_images = {row["image"]: db.execute("SELECT jpeg FROM image WHERE hash=?", (row["image"],)).fetchone()[0]
                         for row in requested} if cached else {}
    with TemporaryDirectory(dir=WORK,prefix="ocr-") as tmp:
        folder=Path(tmp)

        native_images={}

        def prepare(row):
            try:
                started = perf_counter()
                if cached:
                    with Image.open(BytesIO(cached_images[row["image"]])) as saved:
                        image=saved.convert("RGB")
                elif batch_native:
                    if row["id"] not in native_images:
                        raise ValueError("The native PTS was not present in the bounded decode pass.")
                    image=native_images[row["id"]]
                else:
                    image=original_evidence(source,row,native=True)
                loaded = perf_counter()
                width,height=image.size
                variants=[("full",image,[0,0,1,1])]
                if passes == 3:
                    left,top=round(width*.22),round(height*.24)
                    center=image.crop((left,top,round(width*.78),round(height*.58)))
                    gray=ImageOps.grayscale(center.resize((round(center.width*1.75),round(center.height*1.75)),
                                                           Image.Resampling.LANCZOS))
                    transform=[left/width,top/height,center.width/width,center.height/height]
                    variants += [("crop",gray,transform),("threshold",gray.point(lambda color:255 if color>=205 else 0),transform)]
                prepared = perf_counter()
                items=[]
                for key,version,(left,top,width_ratio,height_ratio) in variants:
                    path=folder/f"{row['id']}-{key}.png"
                    if cached and key == "full":
                        path=path.with_suffix(".jpg")
                        path.write_bytes(cached_images[row["image"]])
                    else:
                        version.save(path)
                    items.append(dict(id=row["id"],path=str(path),variant=key,
                        transform=[left,top,width_ratio/version.width,height_ratio/version.height]))
                items[0].update(load_ms=(loaded-started)*1000,preprocess_ms=(prepared-loaded)*1000,
                                stage_ms=(perf_counter()-prepared)*1000, width=width, height=height)
                return items
            except (ValueError,OSError) as exc:
                return [{"error":str(exc),"id":row["id"]}]

        with ThreadPoolExecutor(max_workers=2) as pool:
            groups = defaultdict(list)
            for index,row in enumerate(requested):
                lane = (row["time"]-requested[0]["time"])//(24*US) if batch_native else index//64
                groups[lane].append(row)
            # Stage only a bounded number of native PIL images at once.
            for group in groups.values():
                if batch_native:
                    start_decode=perf_counter()
                    native_images=original_evidence_batch(source,group)
                    reports.append(dict(batch_decode_ms=(perf_counter()-start_decode)*1000))
                items=[item for variants in pool.map(prepare,group) for item in variants]
                failures.extend(x for x in items if "error" in x)
                manifest=folder/"input.json"
                manifest.write_text(json.dumps([x for x in items if "path" in x],ensure_ascii=False),encoding="utf-8")
                done=subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",
                    str(ROOT/"scripts/windows_ocr.ps1"),str(manifest)],capture_output=True,check=True,
                    encoding="utf-8",timeout=240)
                output=[json.loads(line) for line in done.stdout.splitlines() if line.strip()]
                reports.extend(output[:1])
                results.extend(output[1:])
                for item in items:
                    if "load_ms" in item:
                        reports.append({name:item[name] for name in ("load_ms","preprocess_ms","stage_ms","width","height")})
                for item in items:
                    if "path" in item:
                        Path(item["path"]).unlink()
    db_started = perf_counter()
    count = 0
    if not report_only:
        with store.connect() as db:
            count=save_rows(db,results,source,{x["id"]:x for x in requested})
            for result in results:
                engine="windows.media.ocr:2:"+("cached" if cached else "native")
                left,top,sx,sy=result["transform"]
                for n,line in enumerate(result["detail"]):
                    text=line["text"]
                    words=[dict(text=word["text"],bbox=[left+x*sx,top+y*sy,bw*sx,bh*sy])
                           for word in line["words"] for x,y,bw,bh in [word["bbox"]]]
                    db.execute("INSERT OR REPLACE INTO screen_text_sample VALUES(?,?,?,?,?,?,?,?,NULL)",
                               (result["id"],engine,result["variant"],source["fingerprint"],n,text,normalize(text),json.dumps(words)))
            if count:
                db.execute("UPDATE source SET revision=revision+1 WHERE id=?",(source["id"],))
    elapsed=perf_counter()-started
    timing={key:round(sum(row.get(key,0) for row in reports+results),2)
            for key in ("init_ms","load_ms","batch_decode_ms","preprocess_ms","stage_ms","decode_ms","ocr_ms")}
    timing["dedup_and_database_ms"]=round((perf_counter()-db_started)*1000,2)
    return dict(requested_frames=len(requested),ocr_frames=len({item["id"] for item in results}),
                ocr_passes=len(results),failed_frames=len(failures),
                deduplicated_lines=count,wall_seconds=round(elapsed,3),timing=timing,
                dimensions=[list(pair) for pair in sorted({(x["width"],x["height"]) for x in reports if "width" in x})],
                recognized=[dict(time=next(row["time"] for row in requested if row["id"]==result["id"]),
                                 variant=result["variant"],lines=result["lines"]) for result in results],errors=failures[:5])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database",type=Path)
    parser.add_argument("source")
    parser.add_argument("--start",type=float,default=0)
    parser.add_argument("--end",type=float,required=True)
    parser.add_argument("--step",type=float,default=10)
    parser.add_argument("--cached",action="store_true")
    parser.add_argument("--passes",type=int,choices=(1,3),default=3)
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--batch-native",action="store_true")
    args=parser.parse_args()
    path=args.database.resolve(strict=True)
    if (args.cached and args.batch_native) or not path.is_relative_to(WORK) or args.step<1 or args.end<=args.start or args.start<0:
        parser.error("Use an isolated reliability copy and a valid sampling interval of at least one second.")
    result=enrich(path,args.source,args.start,args.end,args.step,cached=args.cached,passes=args.passes,report_only=args.report_only,batch_native=args.batch_native)
    print(json.dumps(result,indent=2))
