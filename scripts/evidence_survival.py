"""Trace archived independent markers through the existing evidence channels on read-only snapshots."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
from time import perf_counter

from backend.audio_index import speech_findings
from backend.config import ROOT, Settings, US
from backend.encoder import ClipEncoder
from backend.retrieval import fuse, narrow_visual_pool, precise_visual_candidates
from backend.screen_text import screen_matches
from scripts.evaluate_visual_freeze import ReadOnly
from scripts.video_reliability_http import WORK

# Development controls from the original-frame and transcript review, never read by the application.
CONTROLS = [
    ("roundtable", "Where does a performer explain choosing a dialogue-heavy series?", "speech", 96, 107.4),
    ("roundtable", "What does the speaker say about watching dailies?", "speech", 253.9, 262.8),
    ("day7", "Which direction is at the top of the map?", "speech", 271, 300),
    ("day8", "What dangerous feature do the players warn each other not to drop into near the end?", "speech", 5544, 5549),
    ("day8", "Find the on-screen place name Stony Shore.", "visible_text", 900, 902),
    ("day8", "Find the on-screen place name Old Growth Birch Forest.", "visible_text", 894, 894),
]


def hit_rank(rows, start, end):
    return next((i for i,row in enumerate(rows,1) if row["start"]<=end and row["end"]>start), None)


def inspect_speech(db_path, source_id, query, start, end):
    if not 0 <= start < end:
        raise ValueError("The oracle interval must have a nonnegative start before its end.")
    lo, hi = round(start*US), round(end*US)
    with ReadOnly(db_path).connect() as db:
        source = db.execute("SELECT duration FROM source WHERE id=?", (source_id,)).fetchone()
        if source is None or hi > source["duration"]:
            raise ValueError("Select a registered source and an interval inside its timeline.")
        oracle = {}

        def observe(rows, lexical, dense):
            for row in rows:
                if row["start"] < hi and row["end"] > lo:
                    ref = row["id"]
                    oracle[ref] = dict(start=row["start"], end=row["end"], embedding_model=row["model"],
                                       fts_rank=lexical.get(ref), dense_rank=dense.get(ref))

        shortlist = speech_findings(db, source_id, query, limit=5, observe_channels=observe)
        hybrid = speech_findings(db, source_id, query, limit=5, semantic_quota=2)
    return dict(source_id=source_id, query=query, oracle_interval_us=[lo, hi], oracle_records=oracle,
                lexical_first=[row["id"] for row in shortlist],
                with_semantic_reserve=[row["id"] for row in hybrid])


def execute(series):
    stores={"roundtable": ReadOnly(WORK/"roundtable.sqlite3"), "series": ReadOnly(series)}
    sources={}
    for key,store in stores.items():
        with store.connect() as db:
            for row in db.execute("SELECT * FROM source"):
                label=next((name for name in ("roundtable","day7","day8")
                            if Path(row["path"]).name.lower().startswith(name.replace("roundtable","actress roundtable"))),None)
                if label:
                    sources[label]=(store,dict(row))
    inputs=list(CONTROLS)
    for case in json.loads((ROOT/"runtime/acceptance/legacy-fixtures/phase3_long_labels.json").read_text(encoding="utf-8")):
        category=case["category"]
        kind=("action" if category == "visible action" else "object" if category in
              {"object and environment","multiple sightings"} else "relative" if "context" in category else "scene")
        inputs += [("day7",case["query"],kind,at,at) for at in case["markers"]]
    encoder=ClipEncoder(Settings().clip_cache,device="cpu")
    cache={}
    for n,(dataset,query,kind,left,right) in enumerate(inputs,1):
        store, source=sources[dataset]
        sid,lo,hi=source["id"],round(left*US),round(right*US)
        began=perf_counter()
        with store.connect() as db:
            def visual_trace(timeline, channels):
                return {channel:min((rank for window,rank in ranks.items()
                                    if timeline.starts[window]<=hi and timeline.ends[window]>lo),default=None)
                        for channel,ranks in channels.items()}

            def speech_trace(rows, lexical, dense):
                expected={row["id"] for row in rows if row["start"]<=hi and row["end"]>lo}
                return {channel:min((rank for ref,rank in ranks.items() if ref in expected),default=None)
                        for channel,ranks in (("transcript_fts",lexical),("transcript_dense",dense))}

            diagnostics={}
            if kind=="speech":
                hits=speech_findings(db,sid,query,limit=50,observe_channels=lambda *items:diagnostics.update(speech_trace(*items)))
                ranks={"speech_fused":hit_rank(hits,lo,hi)}
            else:
                key=(sid,query)
                if key not in cache:
                    captured={}
                    picks,_=precise_visual_candidates(db,source,encoder,query,intent=kind,limit=50,
                                    observe_channels=lambda time,lanes:captured.update(timeline=time,lanes=lanes))
                    runtime,_=precise_visual_candidates(db,source,encoder,query,intent=kind,limit=12)
                    rrf={cap:fuse(captured["lanes"],captured["timeline"],limit=cap) for cap in (12,50)}
                    cache[key]=(picks,captured,runtime,rrf)
                hits,captured,runtime,rrf=cache[key]
                diagnostics=visual_trace(captured["timeline"],captured["lanes"])
                ranks={"visual_fused":hit_rank(hits,lo,hi),"standard_rrf":hit_rank(rrf[50],lo,hi),
                       "progressive":hit_rank(narrow_visual_pool(hits,50),lo,hi)}
            frames=[dict(row) for row in db.execute("""SELECT f.id,f.time,f.pts,f.time_base,
                EXISTS(SELECT 1 FROM embedding b WHERE b.image=f.image AND b.model=?) AS embedded
                FROM frame f WHERE f.source=? AND f.time BETWEEN ? AND ? ORDER BY f.time LIMIT 12""",
                (source["encoder"],sid,max(0,lo-US),hi+US))]
            speech=[dict(row) for row in db.execute("""SELECT id,start,end,track,text,details FROM transcript
                WHERE source=? AND start<=? AND end>? ORDER BY start LIMIT 12""",(sid,hi,lo))]
            obs=[dict(row) for row in db.execute("""SELECT id,start,end,body FROM observation WHERE source=?
                AND context_key=? AND start<=? AND end>? ORDER BY start LIMIT 8""",(sid,source["context_version"],hi,lo))]
        ocr=screen_matches(store,sid,query,limit=12)
        bundle=store.multimodal(sid,source["context_version"]) or {}
        episodes=[row for row in bundle.get("episodes",[]) if row["start"]<=hi and row["end"]>lo]
        summary=store.overview(sid,source["context_version"]) or {}
        ranks.update(diagnostics)
        rank12=ranks.copy()
        if kind != "speech":
            rank12["visual_fused"]=hit_rank(runtime,lo,hi)
            rank12["standard_rrf"]=hit_rank(rrf[12],lo,hi)
            rank12["progressive"]=hit_rank(narrow_visual_pool(hits,12),lo,hi)
        yield dict(id=n,dataset=dataset,query=query,kind=kind,marker_us=[lo,hi],
                   primary=dict(frames=frames,transcript=speech,matching_ocr=ocr),
                   derived=dict(observations=obs,episodes=episodes,source_summary_fields=sorted(summary),
                                project_summary_survival="unreviewed"),
                   ranks_at12=rank12, ranks=ranks, normal_top12=[{k:h.get(k) for k in ("start","end","id","ranks")} for h in (hits if kind=="speech" else runtime)[:12]],
                   original_basis="archived independent source review",packet="not captured in local ranking experiment",
                   reasoning="not rerun",validation="not rerun",displayed_answer="see separate HTTP artifact",
                   latency_s=round(perf_counter()-began,3))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--series",type=Path,default=WORK/"series.sqlite3")
    cli.add_argument("--speech-db", type=Path, help="Run a single read-only transcript ranking diagnostic.")
    cli.add_argument("--source-id")
    cli.add_argument("--query")
    cli.add_argument("--oracle-seconds", type=float, nargs=2, metavar=("START", "END"))
    args=cli.parse_args()
    if args.speech_db:
        if not (args.source_id and args.query and args.oracle_seconds):
            cli.error("--speech-db requires --source-id, --query and --oracle-seconds.")
        result = inspect_speech(args.speech_db, args.source_id, args.query, *args.oracle_seconds)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, ensure_ascii=False)
        print(f"Ranked one query. Saved {len(result['oracle_records'])} interval records to {args.output}.")
        return
    rows=list(execute(args.series))
    summary={}
    for channel in sorted(set().union(*(set(row["ranks"]) for row in rows))):
        ranks=[row["ranks"][channel] for row in rows if channel in row["ranks"]]
        runtime=[row["ranks_at12"][channel] for row in rows if channel in row["ranks_at12"]]
        summary[channel]=dict(eligible=len(ranks),at_12=sum(rank is not None and rank<=12 for rank in runtime),
                             at_50=sum(rank is not None and rank<=50 for rank in ranks))
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(dict(version="primary-evidence-v2",notes="Interval overlap is candidate recall, not proof of answer sufficiency.",
                       channels=summary,rows=rows),out,ensure_ascii=False,indent=2)
    print(json.dumps(summary))


if __name__=="__main__":
    main()
