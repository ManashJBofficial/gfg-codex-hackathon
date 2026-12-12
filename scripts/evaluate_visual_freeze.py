"""Read-only visual retrieval freeze evaluation against the archived Day 7 labels."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from time import perf_counter, process_time

from backend.config import DATA_ROOT, ROOT, US, Settings
from backend.encoder import ClipEncoder
from backend.indexed_lookup import indexed_findings
from backend.retrieval import Timeline, retrieve, visual_ranks, reformulate
from backend.store import Store
from backend.intent import interpret
from backend.query import SPEECH_TERMS, TRANSITION_TERMS
from backend.telemetry import Profile


class ReadOnly(Store):
    def __init__(self, path):
        self.path = path.resolve()

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.row_factory = sqlite3.Row
            yield db


def seconds(row):
    return [round(row["start"]/US, 5), round(row["end"]/US, 5)]


def match(rows, marker, tolerance=0):
    return next((i for i,r in enumerate(rows, 1)
                 if r["start"] <= (marker+tolerance)*US and r["end"] > (marker-tolerance)*US), None)


def run(output, improved, split):
    store = ReadOnly(DATA_ROOT / "phase3/original.sqlite3")
    reference = json.loads((DATA_ROOT / "phase3/pilot-source.json").read_text(encoding="utf-8-sig"))
    source = store.source(reference["source_id"])
    cases = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/phase3_long_labels.json").read_text(encoding="utf-8"))
    encoder = ClipEncoder(Settings().clip_cache, device="cpu")
    assert encoder.identity == source["encoder"], "The saved index requires its matching local CLIP encoder."
    timeline = Timeline(source["duration"])
    bundle = store.multimodal(source["id"], source["context_version"]) or {}
    archived = DATA_ROOT / "live-acceptance-upgrade"
    archive_runs = [json.loads(f.read_text(encoding="utf-8")) for f in
                    (archived/"independent-development.json", archived/"independent-heldout.json") if f.exists()]
    archived_by_query = {row["query"]: row for part in archive_runs for row in part}
    with store.connect() as db:
        frame_rows = db.execute("""SELECT f.time,b.dtype,b.vector FROM frame f JOIN embedding b
            ON b.image=f.image AND b.model=? WHERE f.source=? AND f.flags>0 ORDER BY f.time""",
            (source["encoder"],source["id"])).fetchall()
        results = []
        for case in cases:
            if case["split"] != split and split != "all":
                continue
            query = case["query"]
            intent = interpret(query, TRANSITION_TERMS, SPEECH_TERMS)
            if intent.kind == "summary":
                continue
            wall, cpu = perf_counter(), process_time()
            profile = Profile()
            with profile.use():
                if improved:
                    from backend.retrieval import precise_visual_candidates
                    ranked, phrases = precise_visual_candidates(db, source, encoder, query, intent=intent.kind, limit=12)
                else:
                    ranked, phrases = retrieve(db, source, encoder, query, False)
                text = indexed_findings(db, source, query, False)
            elapsed, cpu_s = perf_counter()-wall, process_time()-cpu
            visual = visual_ranks(frame_rows, encoder, reformulate(query), timeline)
            markers = []
            archive = archived_by_query.get(query, {})
            for at in case["markers"]:
                native = round(at*US)
                samples = db.execute("""SELECT f.id,f.time,f.pts,f.time_base,b.vector IS NOT NULL AS embedded
                    FROM frame f LEFT JOIN embedding b ON b.image=f.image AND b.model=? WHERE f.source=?
                    AND f.flags>0 AND time BETWEEN ? AND ? ORDER BY f.time""",
                    (source["encoder"],source["id"],native-2*US,native+2*US)).fetchall()
                observations = [dict(row) for row in db.execute(
                    """SELECT id,start,end,body FROM observation WHERE source=? AND context_key=? AND start<=? AND end>?""",
                    (source["id"],source["context_version"],native,native))]
                obs = []
                for row in observations:
                    body = json.loads(row.pop("body"))
                    obs.append(row | {field:body.get(field) for field in
                                       ("environment","visible_entities","activities","events","state_changes","progression")})
                episodes = [{"start":e["start"],"end":e["end"],"title":e["title"],
                             "visual": [e.get("activity"),e.get("events"),e.get("outcomes")]}
                            for e in bundle.get("episodes",[]) if e["start"]<=native<e["end"]]
                for e in episodes:
                    e["visual"] = [[c.get("text") for c in item] if isinstance(item,list)
                                   else item.get("text") if isinstance(item,dict) else None for item in e["visual"]]
                wins = timeline.overlapping(native,native+1)
                markers.append(dict(at=at,samples=[dict(r) for r in samples], observations=obs, episodes=episodes,
                    clip_rank=min((visual[i] for i in wins if i in visual),default=None),
                    text_rank=match(text,at), hybrid_rank=match(ranked,at),
                    hybrid_near_rank=match(ranked,at,3), prior_candidates=match(archive.get("candidate_trace",{}).get("retrieved",[]),at),
                    prior_display=match(archive.get("findings",[]),at)))
            result = dict(query=query,split=case["split"],category=case["category"],intent=intent.kind,
                          markers=markers,candidates=ranked,indexed=text,phrases=phrases,
                          retrieval_seconds=round(elapsed,3),cpu_seconds=round(cpu_s,3),profile=profile.metrics())
            results.append(result)
            print(intent.kind,case["category"],[(m["at"],m["clip_rank"],m["hybrid_rank"],m["hybrid_near_rank"])
                  for m in markers],result["retrieval_seconds"],flush=True)
    with output.open("x",encoding="utf-8") as out:
        json.dump(results,out,indent=2,ensure_ascii=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--split",choices=("all","development","held-out"),default="all")
    p.add_argument("--improved",action="store_true")
    args=p.parse_args()
    path=args.output.resolve()
    if not path.is_relative_to(DATA_ROOT):
        p.error("Keep private evaluation artifacts under runtime/.")
    run(path,args.improved,args.split)


if __name__=="__main__":
    main()
