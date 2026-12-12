"""Run private acceptance through the production ASGI app over real HTTP."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from time import monotonic, sleep
from threading import Event, Thread

import httpx

from backend.config import DATA_ROOT, ROOT
from scripts.diagnose_day7_knowledge import api_key

WORK = DATA_ROOT / "video-reliability"
DATABASES = {"roundtable": ROOT / "runtime/workspaces/roundtable.sqlite3",
             "series": ROOT / "runtime/workspaces/series.sqlite3",
             "day7": ROOT / "runtime/workspaces/legacy-day7.sqlite3"}
DEVELOPMENT = [
    dict(id="ambiguous", query="Did she eventually succeed?"),
    dict(id="reaction", query="Find moments where the other participants visibly react to a speaker's story."),
    dict(id="temporal", query="How does the discussion change between the opening and the final ten minutes?"),
    dict(id="shorts", query="If I want to create three engaging YouTube Shorts from this interview, which moments should I use and why?"),
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def copy_database(origin, target):
    if target.exists():
        return
    with (closing(sqlite3.connect(origin.resolve(strict=True).as_uri()+"?mode=ro", uri=True)) as source,
          closing(sqlite3.connect(target)) as copy):
        source.backup(copy)
        if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite snapshot integrity check failed.")


@contextmanager
def process_metrics(pid, directory):
    try:
        import psutil
    except ImportError:
        yield
        return
    finished=Event()
    state=dict(samples=0,peak_tree_rss_bytes=0)
    cpu={}
    began=monotonic()

    def monitor():
        root=psutil.Process(pid)
        while not finished.is_set():
            try:
                processes=[root]+root.children(recursive=True)
            except psutil.Error:
                break
            rss=0
            for child in processes:
                try:
                    counters=child.cpu_times()
                    cpu[child.pid]=counters.user+counters.system
                    rss+=child.memory_info().rss
                except psutil.Error:
                    continue
            state["samples"]+=1
            state["peak_tree_rss_bytes"]=max(state["peak_tree_rss_bytes"],rss)
            finished.wait(.35)

    thread=Thread(target=monitor,daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join(timeout=2)
        state.update(wall_s=round(monotonic()-began,3),
                     process_cpu_s=round(sum(cpu.values()),3))
        dump(directory/"process-metrics.json",state)


@contextmanager
def dashboard(directory, database, cloud, fresh=False, native_ocr="off", accounting_only=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("VIDEO_", "DEEPSEEK_"))}
    env.update(VIDEO_DB=str(database), VIDEO_MODEL_PROVIDER="deepseek", VIDEO_AUTO_INDEX="0",
               VIDEO_CLOUD_ENABLED="1" if cloud else "0", VIDEO_INGEST_REASONING="1" if cloud else "0",
               VIDEO_QUERY_SECONDS="32", VIDEO_MODEL_TIMEOUT="45", VIDEO_NATIVE_OCR=native_ocr, VIDEO_DECODE_BACKEND="auto",
               VIDEO_AUDIO_DEVICE="auto", VIDEO_GPU_SCHEDULE="auto", VIDEO_CLIP_DEVICE="cpu")
    if cloud:
        env.update(DEEPSEEK_API_KEY=api_key(), VIDEO_CLOUD_MODALITIES="frames,context,transcripts",
                   VIDEO_ACCEPTANCE_LEDGER=str(WORK / "provider-budget.sqlite3"))
    if accounting_only:
        env.update(VIDEO_ACCEPTANCE_ACCOUNTING_ONLY="1", VIDEO_ACCEPTANCE_TRACE="1")
        if os.getenv("VIDEO_ACCEPTANCE_EVIDENCE_IDS") == "1":
            env["VIDEO_ACCEPTANCE_EVIDENCE_IDS"] = "1"
    if fresh:
        env["VIDEO_AUTO_INDEX"] = "1"
        whisper=Path.home()/".cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120"
        if not (whisper/"model.bin").is_file():
            raise RuntimeError("The offline Faster Whisper snapshot is unavailable.")
        env["VIDEO_WHISPER_DIR"] = str(whisper)
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in (ROOT / "backend").glob("*.py")}
    with (directory / "backend.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn", "backend.app:app",
                                    "--host", "127.0.0.1", "--port", str(port)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}/api", timeout=50, trust_env=False) as client:
                until = monotonic()+18
                while monotonic() < until:
                    try:
                        health = client.get("/health", timeout=2)
                        if health.is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    if process.poll() is not None:
                        raise RuntimeError(f"Backend exited. See {directory / 'backend.log'}.")
                    sleep(.2)
                else:
                    raise RuntimeError("Backend startup timed out.")
                provider = health.json()["reasoner"]
                if cloud and (provider["provider"] != "deepseek" or provider["model"] != "deepseek-flash"
                              or set(provider["modalities"]) != {"frames", "context", "transcripts"}):
                    raise RuntimeError("The running provider or consent does not match the acceptance scope.")
                dump(directory/"runtime.json", dict(pid=process.pid, port=port, database=str(database), hashes=hashes,
                     http_health=health.json(), capabilities=client.get("/system/capabilities").json(),
                     settings={k:v for k,v in env.items() if k.startswith("VIDEO_")}))
                with process_metrics(process.pid,directory):
                    yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(5)


def check_evidence(client, data, sources):
    output = []
    contract = data.get("contract") or {}
    for item in contract.get("evidence", []) + contract.get("suggested_cuts", []):
        source = sources.get(item["source_id"])
        valid = bool(source and 0 <= item["start"] <= item["end"] <= source["duration"])
        refs = []
        if valid:
            for ref in item["evidence_ids"]:
                for kind in ("frame", "transcript"):
                    got = client.get(f"/sources/{source['id']}/evidence/{ref}", params=dict(
                        kind=kind, expected_fingerprint=source["fingerprint"]))
                    if got.is_success:
                        refs.append(got.json())
                        break
        output.append(dict(item=item, interval_valid=valid, resolved=refs))
    for sid in {x["item"]["source_id"] for x in output if x["interval_valid"]}:
        with client.stream("GET", f"/sources/{sid}/media", headers={"Range": "bytes=0-31"}) as media:
            for item in output:
                if item["item"]["source_id"] == sid:
                    item["range_status"] = media.status_code
    return output


def live_stop_reason(data):
    answer = data.get("assistant", data)
    reasons = {failure.get("reason") for failure in answer.get("failures", [])}
    return next((reason for reason in ("http_402","budget_exhausted") if reason in reasons), None)


def run(client, directory, cases, catalog, cloud, verify=True, *, reverse_order=False):
    targets = client.get("/library").json()["items"]
    details = {item["id"]: client.get(f"/sources/{item['id']}").json() for item in targets}
    by_name = {"roundtable": "actress roundtable", "day7": "day7", "day8": "day8"}
    projects = client.get("/projects").json()
    project = next((item for item in projects if item["name"] == "Minecraft Series"), None)
    if catalog != "series":
        project = next(item for item in projects if item["id"] == "library")
    if not project:
        raise RuntimeError("Acceptance workspace project is missing.")
    project_url = f"/projects/{project['id']}"
    if reverse_order:
        detail = client.get(project_url)
        detail.raise_for_status()
        members = [source["id"] for source in detail.json()["videos"]]
        reply = client.put(project_url+"/order", json={"video_ids": list(reversed(members))})
        reply.raise_for_status()
        dump(directory/"project-order.json", dict(before=members, after=list(reversed(members))))
    output = directory/"responses.jsonl"
    completed = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["status"] < 300 and not live_stop_reason(entry["response"]):
                completed[(entry["case"], entry["turn"])] = entry
    for case in cases:
        target = case.get("target", catalog)
        sid = next(iter(details)) if catalog == target == "fresh" and len(details) == 1 else next(
            (sid for sid, row in details.items() if row["filename"].lower().startswith(by_name.get(target, "\x00"))), None)
        if target != "series" and not sid:
            raise RuntimeError(f"Missing requested source {target}")
        scope = dict(scope="video" if sid else "project", video_ids=[sid] if sid else [], include_transcripts=True)
        allowed = {sid: details[sid]} if sid else details
        if case.get("turns"):
            first = completed.get((case["id"], 1))
            if first:
                route = "/" + first["url"].split("/api/", 1)[1]
            else:
                setup = client.post(project_url+"/conversations", json=scope | dict(name=case["id"]))
                setup.raise_for_status()
                route = project_url + "/conversations/" + setup.json()["id"] + "/messages"
            payloads = [dict(text=text, cloud=cloud) for text in case["turns"]]
        elif case.get("source_visual_probe"):
            if not sid or not cloud:
                raise ValueError("A source visual probe requires an authorized single-source cloud run.")
            route=f"/sources/{sid}/query"
            payloads=[dict(query=case["query"],include_transcripts=False,read_only=True,investigate_visual=True)]
        else:
            route = project_url+"/ask"
            payloads = [scope | dict(query=case["query"], cloud=cloud, read_only=True)]
        for index,payload in enumerate(payloads):
            if (case["id"], index+1) in completed:
                continue
            start = monotonic()
            reply = client.post(route,json=payload)
            latency = monotonic()-start
            data = reply.json()
            entry = dict(case=case["id"], turn=index+1, method="POST", url=str(reply.request.url),
                         request=payload, status=reply.status_code, latency_s=round(latency,3), response=data,
                         citations=check_evidence(client,data,allowed) if verify and reply.is_success else [])
            with output.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False)+"\n")
            answer = data.get("assistant", data)
            print(case["id"], index+1, reply.status_code, entry["latency_s"], answer.get("mode"),
                  (data.get("contract") or {}).get("outcome"), flush=True)
            if cloud and (stop := live_stop_reason(data)):
                dump(directory/"usage.json",client.get("/system/provider-usage").json())
                dump(directory/"blocked.json",dict(reason=stop,case=case["id"],turn=index+1))
                raise RuntimeError(f"Live acceptance paused ({stop}). Completed results were saved.")
    dump(directory/"usage.json",client.get("/system/provider-usage").json())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", choices=(*DATABASES, "fresh"))
    p.add_argument("run")
    p.add_argument("--cloud", action="store_true")
    p.add_argument("--cases", type=Path)
    p.add_argument("--no-resolve", action="store_true")
    p.add_argument("--only", nargs="+", help="Run only these named cases.")
    p.add_argument("--serve", action="store_true", help="Keep the isolated production API available until Ctrl+C.")
    p.add_argument("--fresh-source", type=Path)
    p.add_argument("--snapshot", type=Path, help="Back up a versioned reliability workspace into this run.")
    p.add_argument("--reuse-fresh", type=Path, help="Retest a completed synthetic ingestion workspace.")
    p.add_argument("--native-ocr", choices=("off","stream","adaptive"), default="off")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run using its original isolated database.")
    p.add_argument("--check-provider", action="store_true", help="Check account availability without sending inference or media.")
    p.add_argument("--accounting-only", action="store_true", help="Record usage without cumulative development caps.")
    p.add_argument("--fresh-reasoning", action="store_true", help="Clear copied conversational answers before starting.")
    p.add_argument("--reverse-project-order", action="store_true",
                   help="Reverse membership through the API on an isolated series snapshot before testing.")
    args = p.parse_args()
    if args.reverse_project_order and (args.catalog != "series" or not args.snapshot or args.resume):
        p.error("--reverse-project-order needs a new isolated series snapshot.")
    if args.check_provider and not args.cloud:
        p.error("--check-provider requires --cloud.")
    WORK.mkdir(exist_ok=True)
    run_dir=(WORK/args.run).resolve()
    if run_dir.parent != WORK:
        p.error("Use a simple run name.")
    if args.resume:
        if not (run_dir/"manifest.json").exists():
            p.error("Resume requires a run with saved parameters.")
    else:
        run_dir.mkdir(exist_ok=False)
    database=WORK/(args.catalog+".sqlite3")
    fresh = args.catalog=="fresh"
    if fresh:
        if args.fresh_source is None and args.reuse_fresh is None:
            p.error("Supply --fresh-source for a fresh isolated workspace.")
        database=run_dir/"ingestion.sqlite3"
        if args.reuse_fresh:
            supplied=args.reuse_fresh.resolve(strict=True)
            if not supplied.is_relative_to(WORK):
                p.error("--reuse-fresh must refer to a workspace created by this runner.")
            copy_database(supplied, database)
    elif args.snapshot:
        supplied = args.snapshot.resolve(strict=True)
        if not supplied.is_relative_to(WORK):
            p.error("--snapshot must refer to an isolated reliability workspace.")
        database = run_dir / f"{args.catalog}.sqlite3"
        copy_database(supplied, database)
    else:
        copy_database(DATABASES[args.catalog], database)
    cases=json.loads(args.cases.read_text(encoding="utf-8")) if args.cases else DEVELOPMENT
    if args.only:
        cases=[case for case in cases if case["id"] in args.only]
        if len(cases)!=len(set(args.only)):
            p.error("--only includes an unknown case ID.")
    if args.fresh_reasoning and not args.resume:
        with closing(sqlite3.connect(database)) as db, db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='conversational_cache'").fetchone():
                db.execute("DELETE FROM conversational_cache")
    manifest = dict(catalog=args.catalog, cloud=args.cloud, cases=cases, database=str(database), native_ocr=args.native_ocr,
                    accounting_only=args.accounting_only, fresh_reasoning=args.fresh_reasoning,
                    reverse_project_order=args.reverse_project_order)
    if args.resume:
        saved = json.loads((run_dir/"manifest.json").read_text(encoding="utf-8"))
        saved.setdefault("native_ocr","off")
        saved.setdefault("accounting_only", False)
        saved.setdefault("fresh_reasoning", False)
        saved.setdefault("reverse_project_order", False)
        if saved != manifest:
            p.error("Resume requires the same catalog, cloud mode, database and cases.")
    else:
        dump(run_dir/"manifest.json",manifest)
    with dashboard(run_dir,database,args.cloud,fresh=fresh and not args.reuse_fresh and not args.resume,
                   native_ocr=args.native_ocr, accounting_only=args.accounting_only) as client:
        if args.check_provider:
            response = client.post("/system/provider-test", json=dict(authorize_network=True))
            response.raise_for_status()
            result = response.json()
            dump(run_dir/"provider-check.json",result)
            print(json.dumps(result),flush=True)
            return
        if args.cloud and client.get("/health").json()["reasoner"]["state"] == "provider_unavailable":
            raise RuntimeError("DeepSeek account is blocked. Run --check-provider before resuming live acceptance.")
        if fresh and not args.reuse_fresh and not args.resume:
            start=monotonic()
            response=client.post("/sources",json={"path":str(args.fresh_source.resolve(strict=True))})
            response.raise_for_status()
            sid=response.json()["id"]
            changes=[]
            last=None
            while monotonic()-start < 600:
                row=client.get(f"/sources/{sid}/processing").json()
                stage=(row["state"], {key:value.get("state") for key,value in row["stages"].items()})
                if stage != last:
                    changes.append(dict(seconds=round(monotonic()-start,3), processing=row))
                    dump(run_dir/"ingestion.json",changes)
                    last=stage
                if row["state"] in {"ready","failed","blocked","paused","canceled"}:
                    break
                sleep(1)
            if row["state"]!="ready":
                raise RuntimeError(f"Fresh ingestion ended in {row['state']}: {row['error']}")
        if args.serve:
            print(f"Dashboard: {str(client.base_url).removesuffix('/api/')}",flush=True)
            try:
                while True:
                    sleep(5)
            except KeyboardInterrupt:
                return
        run(client,run_dir,cases,args.catalog,args.cloud,not args.no_resolve, reverse_order=args.reverse_project_order)


if __name__=="__main__":
    main()
