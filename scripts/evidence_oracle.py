"""Prepare and optionally run source-evidence oracle controls on isolated acceptance copies."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter

from backend.config import Settings, US
from backend.conversational import (DRAFT, answer_prompt, format_claims, normalize_draft, playable_rows,
                                    review_claims)
from backend.deadline import Budget
from backend.evidence import evidence_record
from backend.reasoner import Reasoner
from backend.reaction_verification import compare_original_frames, describe_clock_frame
from backend.store import Store
from backend.telemetry import Profile
from scripts.diagnose_day7_knowledge import api_key
from scripts.evidence_survival import CONTROLS
from scripts.video_reliability_http import WORK, copy_database


def assembly(store, source, left, right, kind):
    sid=source["id"]
    start,end=round(left*US), round(right*US)
    with store.connect() as db:
        if kind != "speech":
            row=db.execute("""SELECT id,time,pts,time_base FROM frame WHERE source=?
                AND time BETWEEN ? AND ? ORDER BY ABS(time-?),time LIMIT 1""",
                (sid,start-700_000,end+700_000,start)).fetchone()
            return dict(row) if row else None
        rows=[dict(item) for item in db.execute("""SELECT id,start,end,text,track FROM transcript
            WHERE source=? AND start<=? AND end>? ORDER BY start,id LIMIT 12""",(sid,end,start))]
    return playable_rows(store,[row | dict(video_id=sid,kind="transcript",answer=row["text"],
                evidence=[row | dict(kind="transcript")]) for row in rows],{sid:source},True)


def oracle(reasoner, store, source, query, evidence, kind, budget, extra_sources=()):
    if kind != "speech":
        return describe_clock_frame(store,reasoner,source,evidence["time"],query,budget)
    aliases={f"E{i}":row for i,row in enumerate(evidence,1)}
    order = {row["id"]: i for i,row in enumerate((source, *extra_sources), 1)}
    packet={alias:dict(video=order[row["video_id"]],start_us=row["start"],end_us=row["end"],kind=row["kind"],text=row["answer"],
                      provenance=["transcript"]) for alias,row in aliases.items()}

    def invoke(prompt,schema,tokens,operation):
        with budget.use():
            return reasoner.infer(source,prompt,schema,transcript=True,limit=tokens,kind=operation,
                                  additional_sources=extra_sources,
                                  normalize=normalize_draft if operation=="conversation_answer" else None)

    draft=invoke(answer_prompt(query,packet,[],None),DRAFT,720,"conversation_answer")
    claims,diagnostics,error=review_claims(draft,aliases,packet,invoke,0,None,query=query)
    return dict(raw=draft, claims=claims, diagnostics=diagnostics, validation_error=str(error) if error else None,
                answer=format_claims(claims,aliases))


def reviewed_packets(path, stores):
    packets = json.loads(path.read_bytes())
    if not isinstance(packets, list) or not 1 <= len(packets) <= 8:
        raise ValueError("Provide 1–8 independently reviewed oracle packets.")
    for packet in packets:
        catalog, sid, kind = (packet[name] for name in ("catalog", "source_id", "kind"))
        if catalog not in stores or kind not in {"frame", "speech"} or not packet["original_review"].strip():
            raise ValueError("Each oracle packet needs a known catalog, modality and independent source review.")
        ids = packet["evidence_ids"]
        if (not isinstance(ids, list) or not 1 <= len(ids) <= (1 if kind == "frame" else 12)
                or len(set(ids)) != len(ids)):
            raise ValueError("Use one frame or up to 12 distinct speech references.")
        store = stores[catalog]
        source = store.source(sid)
        if source["fingerprint"] != packet["fingerprint"]:
            raise ValueError("Oracle packet source does not match the snapshot.")
        with store.connect() as db:
            refs = [evidence_record(db, sid, ref, kind="frame" if kind == "frame" else "transcript") for ref in ids]
        if any(ref is None for ref in refs):
            raise ValueError("Oracle packet contains an unresolved evidence ID.")
        evidence = refs[0] if kind == "frame" else [
            ref | {"video_id": sid, "answer": ref["text"], "evidence": [ref]} for ref in refs]
        if not isinstance(packet["query"], str) or not 1 <= len(packet["query"].strip()) <= 1500:
            raise ValueError("Provide the original question for each reviewed packet.")
        yield packet, store, source, evidence




def expanded_controls(stores, reasoners, v26=False):
    def original(catalog,prefix):
        with stores[catalog].connect() as db:
            return next(dict(row) for row in db.execute("SELECT * FROM source")
                        if Path(row["path"]).name.lower().startswith(prefix))

    rt = original("roundtable","actress roundtable")
    one = original("series","day7")
    two = original("series","day8")
    if v26:
        for task, catalog, query, windows in (
            ("comparison_speech", "series", "Which recording discusses map direction and which discusses taking turns striking?",
             [(one, 271, 300), (two, 4321, 4341)]),
            ("discovery_speech", "roundtable", "Find useful moments for a discussion about how performers manage pressure.",
             [(rt, 90, 116), (rt, 235, 263)]),
            ("editorial_visual", "series", "Is a landmark visible that gives this scene a sense of place?",
             [(two, 900, 900)]),
        ):
            store = stores[catalog]
            source = windows[0][0]
            kind = "visible_text" if task == "editorial_visual" else "speech"
            packet = [assembly(store, member, low, high, kind) for member,low,high in windows]
            evidence = packet[0] if kind != "speech" else [row for group in packet for row in group]
            result = dict(task=task, query=query, evidence=evidence, oracle="not_run")
            if catalog in reasoners and evidence:
                profile = Profile()
                with profile.use():
                    result["oracle"] = oracle(reasoners[catalog], store, source, query, evidence, kind,
                        Budget(perf_counter()+25, Event()), extra_sources=tuple(member for member,_,_ in windows[1:]
                                                                                if member["id"] != source["id"]))
                result["profile"] = profile.metrics()
            yield result
        return
    for task,query,catalog,source,spans in (
        ("discovery","Identify distinct personal anecdotes in these excerpts and cite their sources.",
         "roundtable",rt,[(91,138),(3451,3479)]),
        ("editorial","Which exact exchange could stand alone as a short clip about watching your own performance?",
         "roundtable",rt,[(235,263)]),
        ("followup","Show me that scene from the previous answer about the warning. Use the supplied cited evidence.",
         "series",two,[(5544,5549)]),
    ):
        store=stores[catalog]
        evidence=[entry for lo,hi in spans for entry in assembly(store,source,lo,hi,"speech")]
        record=dict(task=task,query=query,source_id=source["id"],evidence=evidence,oracle="not_run")
        if catalog in reasoners and evidence:
            started=perf_counter()
            profile=Profile()
            with profile.use():
                record["oracle"]=oracle(reasoners[catalog],store,source,query,evidence,"speech",Budget(started+30,Event()))
            record.update(profile=profile.metrics(),wall_seconds=round(perf_counter()-started,3))
        yield record
    frames=[]
    for source,at in ((one,4017),(two,5673)):
        frame=assembly(stores["series"],source,at,at,"visible_text")
        if frame:
            frames.append(dict(id=frame["id"],video_id=source["id"],start=frame["time"]-600_000,
                               end=frame["time"]+600_000,answer="Selected source frame",
                               evidence=[frame | {"kind":"frame"}]))
    query="Compare what is actually visible on the displays at these two recording endings."
    result=dict(task="cross_video",query=query,evidence=frames,oracle="not_run")
    if "series" in reasoners and len(frames)==2:
        started=perf_counter()
        profile=Profile()
        with profile.use():
            result["oracle"]=compare_original_frames(stores["series"],reasoners["series"],
                {s["id"]:s for s in (one,two)},frames,query,Budget(started+30,Event()))
        result.update(profile=profile.metrics(),wall_seconds=round(perf_counter()-started,3))
    yield result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    cli.add_argument("--live",action="store_true",help="Send scoped evidence only after restoring account availability.")
    cli.add_argument("--expanded",action="store_true")
    cli.add_argument("--v26", action="store_true", help="Run isolated V2.6 evidence selection controls.")
    cli.add_argument("--accounting-only", action="store_true")
    cli.add_argument("--packets", type=Path, help="Use explicit, independently reviewed source references")
    args=cli.parse_args()
    if args.packets and (args.expanded or args.v26):
        cli.error("--packets cannot be combined with historical controls")
    folder=(WORK/args.run).resolve()
    if folder.parent != WORK:
        cli.error("Use a simple run name.")
    folder.mkdir()
    databases={name:folder/f"{name}.sqlite3" for name in ("series","roundtable")}
    for name,path in databases.items():
        copy_database(WORK/f"{name}.sqlite3",path)
    if args.live:
        os.environ.update(VIDEO_MODEL_PROVIDER="deepseek", VIDEO_CLOUD_ENABLED="1",
                          VIDEO_CLOUD_MODALITIES="frames,context,transcripts",
                          VIDEO_ACCEPTANCE_LEDGER=str(WORK/"provider-budget.sqlite3"),
                          DEEPSEEK_API_KEY=api_key())
        if args.accounting_only:
            os.environ["VIDEO_ACCEPTANCE_ACCOUNTING_ONLY"] = "1"
    stores={name:Store(path) for name,path in databases.items()}
    with ExitStack() as stack:
        reasoners={}
        if args.live:
            for name,store in stores.items():
                reasoner=Reasoner(Settings.environment(),store)
                stack.callback(reasoner.close)
                reasoners[name]=reasoner
                if reasoner.account_blocked():
                    raise RuntimeError("DeepSeek account is blocked. Run the authorized account check first.")
        if args.expanded or args.v26:
            with (folder/"oracle.jsonl").open("a",encoding="utf-8") as out:
                for row in expanded_controls(stores,reasoners,v26=args.v26):
                    out.write(json.dumps(row,ensure_ascii=False)+"\n")
                    out.flush()
        if args.packets:
            prepared = list(reviewed_packets(args.packets, stores))
            with (folder/"oracle.jsonl").open("x", encoding="utf-8") as out:
                for packet, store, source, evidence in prepared:
                    record = dict(case=packet.get("case"), turn=packet.get("turn"), query=packet["query"],
                                  source_id=source["id"], evidence_ids=packet["evidence_ids"], oracle="not_run")
                    if args.live:
                        reasoner = reasoners[packet["catalog"]]
                        profile = Profile()
                        with profile.use():
                            record["oracle"] = oracle(reasoner, store, source, packet["query"], evidence,
                                                      packet["kind"], Budget(perf_counter()+28, Event()))
                        record["profile"] = profile.metrics()
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
        for dataset,query,kind,left,right in ([] if args.expanded or args.v26 or args.packets else CONTROLS):
            catalog="roundtable" if dataset=="roundtable" else "series"
            store=stores[catalog]
            prefix="actress roundtable" if dataset=="roundtable" else dataset
            with store.connect() as db:
                source=next(dict(row) for row in db.execute("SELECT * FROM source")
                            if Path(row["path"]).name.lower().startswith(prefix))
            record=dict(dataset=dataset, query=query, kind=kind, source_id=source["id"],
                        evidence=assembly(store,source,left,right,kind), oracle="not_run")
            if args.live and record["evidence"]:
                profile=Profile()
                began=perf_counter()
                with profile.use():
                    record["oracle"]=oracle(reasoners[catalog],store,source,query,record["evidence"],kind,
                                             Budget(began+28,Event()))
                record.update(wall_seconds=round(perf_counter()-began,3),profile=profile.metrics())
            with (folder/"oracle.jsonl").open("a",encoding="utf-8") as out:
                out.write(json.dumps(record,ensure_ascii=False)+"\n")
    print(folder/"oracle.jsonl")


if __name__=="__main__":
    main()
