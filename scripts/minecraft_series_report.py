"""Summarize the isolated series milestone without issuing provider requests."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from hashlib import sha256
import json
import struct
import sqlite3
from contextlib import closing
from collections import Counter

from backend.config import DATA_ROOT, ROOT

WORK = DATA_ROOT / "minecraft-series"


def read_json(name, default):
    path=WORK/name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def journal(name):
    path=WORK/name
    if not path.exists():
        return []
    lines=path.read_text(encoding="utf-8").splitlines()
    rows=[]
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # A concurrently appended trailing record may still be in flight.
    return rows


def protected_index_hashes(path, sid):
    """Compare immutable evidence and embeddings without exposing their content."""
    queries = {
        "source_identity": "SELECT id,fingerprint,size,mtime_ns,duration,video_stream,visual_version,encoder,context_version FROM source WHERE id=?",
        "frames": "SELECT * FROM frame WHERE source=? ORDER BY id",
        "images": "SELECT i.* FROM image i WHERE EXISTS(SELECT 1 FROM frame f WHERE f.image=i.hash AND f.source=?) ORDER BY i.hash",
        "visual_embeddings": "SELECT e.* FROM embedding e WHERE EXISTS(SELECT 1 FROM frame f WHERE f.image=e.image AND f.source=?) ORDER BY e.image,e.model",
        "speech_checkpoints": "SELECT * FROM speech_checkpoint WHERE source=? ORDER BY track,start",
        "transcripts": "SELECT * FROM transcript WHERE source=? ORDER BY id",
        "speech_embeddings": "SELECT e.* FROM transcript_embedding e JOIN transcript t ON t.id=e.transcript WHERE t.source=? ORDER BY e.transcript,e.model",
        "observations": "SELECT * FROM observation WHERE source=? ORDER BY id",
        "observation_embeddings": "SELECT e.* FROM observation_embedding e JOIN observation o ON o.id=e.observation WHERE o.source=? ORDER BY e.observation,e.model",
        "overview": "SELECT * FROM overview WHERE source=? ORDER BY context_key",
        "multimodal": "SELECT * FROM multimodal WHERE source=? ORDER BY context_key",
    }
    signatures = {}
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for name, statement in queries.items():
            digest = sha256()
            count = 0
            for row in db.execute(statement, (sid,)):
                count += 1
                for value in row:
                    data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
                    digest.update(b"B" if isinstance(value, bytes) else b"J")
                    digest.update(struct.pack(">Q",len(data)))
                    digest.update(data)
            signatures[name] = dict(rows=count, sha256=digest.hexdigest())
    return signatures


def report():
    manifest=read_json("workspace.json",{})
    source=manifest["day8"]
    with closing(sqlite3.connect((WORK/"series.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        source_rows=[dict(r) for r in db.execute("""SELECT s.id,s.status,s.audio_status,s.context_status,s.duration,
            j.state,j.error,j.retries,j.retry_at FROM project_video m JOIN source s ON s.id=m.source
            LEFT JOIN ingestion_job j ON j.source=s.id WHERE m.project=? ORDER BY m.position""",(manifest["project"],))]
        visuals=dict(db.execute("""SELECT count(*) AS frames,
            COALESCE(sum(CASE WHEN flags&8 THEN 1 ELSE 0 END),0) AS nvdec_frames FROM frame WHERE source=?""",
            (source,)).fetchone())
        tracks=[dict(r) for r in db.execute("""SELECT track,count(*) AS windows,group_concat(DISTINCT
            json_extract(details,'$.device')) AS devices,sum(json_extract(details,'$.inference_seconds')) AS inference_seconds
            FROM speech_checkpoint WHERE source=? GROUP BY track""",(source,))]
        speech_metrics, speech_decisions = Counter(), Counter()
        for status, raw in db.execute("SELECT status,details FROM speech_checkpoint WHERE source=?", (source,)):
            details = json.loads(raw)
            speech_metrics.update({name: value for name, value in details.items() if name.endswith("_seconds")})
            speech_decisions[status] += 1
        same_day7={table:db.execute(f"SELECT count(*) FROM {table} WHERE source=?",(manifest["day7"],)).fetchone()[0]
                   for table in manifest["day7_counts"]}
        fusion=db.execute("SELECT body FROM multimodal WHERE source=?",(source,)).fetchone()
        if fusion:
            data=json.loads(fusion[0]); fusion=dict(episodes=len(data.get("episodes",[])),total=data.get("total"),
                pending=data.get("pending"),failures=len(data.get("failures",[])),complete=data.get("complete"))
        else:
            fusion=None
    samples=journal("progress.jsonl")
    events=journal("stage-events.jsonl")
    stages={}
    for event in events:
        item=stages.setdefault(event["stage"],dict(state=event["state"],seconds=0,active=None))
        if item["active"] is not None and event["state"]!="running":
            item["seconds"]+=event["at"]-item["active"]
            item["active"]=None
        if event["state"]=="running" and item["active"] is None:
            item["active"]=event["at"]
        item.update(state=event["state"],last_at=event["at"],reason=event["reason"])
    last=samples[-1] if samples else {}
    for item in stages.values():
        if (opened:=item.pop("active")) is not None and last:
            item["seconds"]+=max(0,last["at"]-opened)
        item["seconds"]=round(item["seconds"],2)
    usage=read_json("provider-ledger.json",[])
    sum_usage=lambda field:sum((v.get("usage") or {}).get(field,0) or 0 for v in usage)
    prompt=sum_usage("prompt_tokens")
    completion=sum_usage("completion_tokens")
    estimate_peak=(prompt*.30+completion*1.20)/1_000_000
    cache_hits=sum_usage("prompt_cache_hit_tokens")
    estimate_peak_cached=((prompt-cache_hits)*.30+cache_hits*.006+completion*1.20)/1_000_000
    gpu_samples=[]
    for line in samples:
        try:
            mem, util, decoder=map(int,line.get("gpu_memory_utilization_decoder","").split(","))
        except (ValueError,TypeError):
            continue
        gpu_samples.append((mem,util,decoder))
    end=stages.get("knowledge",{}).get("last_at") if source_rows[1]["state"]=="complete" else last.get("at")
    wall=round(end-events[0]["at"],2) if events and end else None
    last_audio=next((sample["audio_progress"] for sample in reversed(samples) if sample.get("audio_progress")),None)
    return dict(manifest=manifest,source_states=source_rows,day7_checkpoint_counts_unchanged=same_day7==manifest["day7_counts"],
        coverage=last.get("coverage"),fusion=fusion,stages=stages,wall_seconds=wall,visual_devices=visuals,
        speech_devices=tracks,speech_checkpoint_metrics=dict(speech_metrics),speech_decisions=dict(speech_decisions),
        gpu_samples=len(gpu_samples),gpu_peak_mib=max((r[0] for r in gpu_samples),default=None),
        gpu_peak_busy_pct=max((r[1] for r in gpu_samples),default=None),
        nvdec_peak_busy_pct=max((r[2] for r in gpu_samples),default=None),
        peak_process_rss_bytes=max((r["process_rss_bytes"] for r in samples if "process_rss_bytes" in r),default=None),
        latest_audio_progress=last_audio,provider=dict(attempts=len(usage),http_ok=sum(r.get("http")==200 for r in usage),
        reported_input_tokens=prompt,reported_output_tokens=completion,cache_hit_input_tokens=cache_hits,
        sampled_frames_sent=sum(r["frames"] for r in usage),sampled_image_bytes=sum(r["image_bytes"] for r in usage),
        peak_all_cache_miss_estimate_usd=round(estimate_peak,4),peak_cache_adjusted_estimate_usd=round(estimate_peak_cached,4),
        charged_plus_reservations_usd=round(sum(r["peak_charge_bound_usd"] for r in usage),4)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-day7", action="store_true")
    args=parser.parse_args()
    result=report()
    if args.verify_day7:
        sid=result["manifest"]["day7"]
        source=protected_index_hashes(DATA_ROOT / "phase3/original.sqlite3",sid)
        copied=protected_index_hashes(WORK/"series.sqlite3",sid)
        result["day7_index_verified"] = {key:dict(equal=value==copied[key], rows=value["rows"])
                                         for key,value in source.items()}
    (WORK/"benchmark.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
