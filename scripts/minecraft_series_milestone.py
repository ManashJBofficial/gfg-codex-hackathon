"""Prepare and run the isolated Minecraft Series ingestion milestone."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic, time

import httpx
import uvicorn

import backend.app as webapp
from backend.config import DATA_ROOT, MEDIA_ROOT, ROOT, DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION, Settings, WHISPER_DIR
from backend.engine import Engine
from backend.reasoner import Reasoner, ModelError
from scripts.diagnose_day7_knowledge import api_key

WORK = DATA_ROOT / "minecraft-series"
DB = WORK / "series.sqlite3"
MANIFEST = WORK / "workspace.json"
DAY7_DB = DATA_ROOT / "phase3/original.sqlite3"
DAY8 = MEDIA_ROOT / "raw-vid/day8-part1-2026-10-17_01-40-50.mp4"
WHISPER = WHISPER_DIR or (Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120")


def json_write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def core_counts(db, source):
    return {table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE source=?", (source,)).fetchone()[0]
            for table in ("chunk", "frame", "speech_checkpoint", "transcript", "observation", "overview", "multimodal")}


def settings(cloud=False):
    return Settings(database=DB, provider="deepseek", reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                    reasoner_version=DEEPSEEK_VERSION, api_key=api_key() if cloud else "", timeout=60,
                    cloud_enabled=cloud, cloud_modalities=("frames","context","transcripts") if cloud else (),
                    auto_index=cloud, clip_device="cpu", audio_device="auto", decode_backend="auto",
                    gpu_schedule="auto", whisper=WHISPER, query_seconds=32)


def prepare(path):
    WORK.mkdir(exist_ok=True)
    if MANIFEST.exists():
        existing = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if Path(existing["day8_path"]).resolve() != path.resolve():
            raise SystemExit("The prepared workspace already contains a different second recording.")
        print(json.dumps(existing, indent=2), flush=True)
        return
    path = path.resolve(strict=True)
    if not DB.exists():
        temporary = DB.with_name("backup.incomplete.sqlite3")
        with closing(sqlite3.connect(DAY7_DB.as_uri() + "?mode=ro", uri=True)) as source:
            source.execute("PRAGMA query_only=ON")
            with closing(sqlite3.connect(temporary)) as destination:
                source.backup(destination)
                if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("Isolated database backup failed the SQLite integrity check.")
        temporary.replace(DB)
    day7 = json.loads((DATA_ROOT / "phase3/pilot-source.json").read_text(encoding="utf-8-sig"))["source_id"]
    with closing(sqlite3.connect(DB)) as saved:
        before = core_counts(saved, day7)
    engine = Engine(settings())
    try:
        project = next((p["id"] for p in engine.projects.list() if p["name"] == "Minecraft Series"), None)
        if not project:
            project = engine.projects.create(dict(name="Minecraft Series", description="Day 7 and Day 8 integration.",
                                                  auto_ingest=True, automatic_reasoning=True))["id"]
        engine.projects.add(project, day7)
        print("Registering Day 8 with ingestion held. The full source fingerprint is read once.", flush=True)
        second = engine.register(str(path), project_id=project, start_ingestion=False)
        if second["id"] == day7:
            raise ValueError("The second recording resolves to the existing Day 7 source.")
        engine.projects.order(project, [day7,second["id"]])
        with engine.store.connect() as db:
            if core_counts(db, day7) != before:
                raise RuntimeError("Day 7 checkpoint counts changed during project staging.")
        metadata = dict(project=project, day7=day7, day8=second["id"], day8_path=str(path),
                        day8_fingerprint=second["fingerprint"], day8_bytes=second["size"],
                        day8_duration_us=second["duration"], registration_seconds=second["registration_probe_s"],
                        expected_visual_windows=second["coverage"]["planned_observations"], day7_counts=before,
                        workspace=str(DB), status="staged")
        json_write(MANIFEST, metadata)
        print(json.dumps(metadata,indent=2),flush=True)
    finally:
        engine.close()


class BillingTransport(httpx.BaseTransport):
    """Use peak uncached rates and reserve unknown usage before each transmission."""
    LIMIT = 1.50
    REQUESTS = 500

    def __init__(self):
        self.path = WORK / "provider-ledger.json"
        self.rows = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.lock = Lock()
        self.actual = httpx.HTTPTransport(retries=0, trust_env=False)

    def handle_request(self, request):
        if str(request.url) != DEEPSEEK_URL + "/chat/completions":
            raise ModelError("The integration workspace only permits the official DeepSeek completion endpoint.")
        data = json.loads(request.content)
        if data.get("model") != DEEPSEEK_MODEL or data.get("tools"):
            raise ModelError("Unexpected provider model or tool in the integration workspace.")
        image_parts = [part for m in data["messages"] if isinstance(m["content"], list)
                       for part in m["content"] if part["type"] == "image_url"]
        urls = [part["image_url"]["url"] for part in image_parts]
        if any(not url.startswith("data:image/jpeg;base64,") for url in urls):
            raise ModelError("Only inline sampled JPEG frames can leave this workspace.")
        photo_bytes = sum(len(url.partition(",")[2].rstrip("="))*3//4 for url in urls)
        input_bound = len(request.content) - sum(len(url) for url in urls) + 8192 + 16384*len(urls)
        limit = int(data["max_tokens"])
        reserve = (input_bound*.30 + limit*1.20)/1_000_000
        with self.lock:
            if len(self.rows) >= self.REQUESTS or sum(r["peak_charge_bound_usd"] for r in self.rows) + reserve > self.LIMIT:
                raise ModelError("Milestone spending cap reached before transmission. Committed checkpoints are preserved.")
            item = dict(request=len(self.rows)+1, started=time(), frames=len(urls), image_bytes=photo_bytes,
                        reserved_input=input_bound, reserved_output=limit, peak_charge_bound_usd=reserve)
            self.rows.append(item)
            json_write(self.path,self.rows)
        started = monotonic()
        try:
            response = self.actual.handle_request(request)
            body = response.read()
            try:
                payload = json.loads(body)
            except ValueError:
                payload = {}
            usage = payload.get("usage") or {}
            with self.lock:
                item.update(http=response.status_code, reported_model=payload.get("model"), usage=usage)
                if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
                    item["peak_charge_bound_usd"] = (usage["prompt_tokens"]*.30+usage["completion_tokens"]*1.20)/1_000_000
            return response
        finally:
            with self.lock:
                item["seconds"] = round(monotonic()-started,3)
                json_write(self.path,self.rows)

    def close(self):
        self.actual.close()


def record_progress(engine, manifest):
    """Capture exact stage transitions plus operational samples without logging source data."""
    end = Event()
    sid = manifest["day8"]
    original = engine.ingestion.stage
    log_lock = Lock()

    def emit(filename, record):
        with log_lock, (WORK / filename).open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, default=str) + "\n")

    def stage(source, name, state, reason=None, **details):
        original(source, name, state, reason, **details)
        if source == sid:
            emit("stage-events.jsonl",dict(at=time(), stage=name, state=state, reason=reason, **details))
    engine.ingestion.stage = stage

    def sample():
        import shutil
        import subprocess

        capture_gpu = shutil.which("nvidia-smi")
        while not end.is_set():
            view = engine.view(sid)
            sample = dict(at=time(), state=view["ingestion"], readiness=view["readiness"], coverage=view["coverage"],
                          semantic_run=view.get("semantic_run"), audio_progress=engine.audio_jobs.get(sid, {}).get("progress"))
            if capture_gpu:
                try:
                    report = subprocess.run([capture_gpu, "--query-gpu=memory.used,utilization.gpu,utilization.decoder",
                                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    if report.returncode == 0:
                        sample["gpu_memory_utilization_decoder"] = report.stdout.strip()
                except (OSError, subprocess.TimeoutExpired):
                    pass  # Continue recording stage and process metrics if the GPU probe is unavailable.
            try:
                import psutil
                process = psutil.Process()
                sample["process_rss_bytes"] = process.memory_info().rss
                sample["process_cpu_seconds"] = sum(process.cpu_times()[:2])
            except ImportError:
                pass
            emit("progress.jsonl",sample)
            end.wait(8)
    observer = Thread(target=sample, name="integration-metrics", daemon=True)
    observer.start()
    return end


def serve(port, start):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    valid_sources = {manifest["day7"],manifest["day8"]}
    cfg = settings(start)
    if start and not all((WHISPER/name).is_file() for name in ("model.bin","config.json","tokenizer.json")):
        raise SystemExit("The existing offline Faster Whisper Small snapshot is incomplete.")

    class ScopedReasoner(Reasoner):
        def infer(self, source, prompt, schema, images=(), transcript=False, *args, additional_sources=(), **kwargs):
            if (source["id"] not in valid_sources or any(item["id"] not in valid_sources for item in additional_sources)
                    or images and source["id"] != manifest["day8"]):
                raise ModelError("This milestone grant permits Day 8 frames and indexed text from Day 7 and Day 8.")
            return super().infer(source,prompt,schema,images,transcript,*args,
                                 additional_sources=additional_sources,**kwargs)

    class MilestoneEngine(Engine):
        def __init__(self, chosen):
            super().__init__(chosen)
            if start:
                self.reasoner.close()
                self.reasoner = ScopedReasoner(chosen,self.store)
                self.reasoner._client.close()
                self.reasoner._client = httpx.Client(transport=BillingTransport(), trust_env=False,
                    follow_redirects=False, timeout=httpx.Timeout(chosen.timeout,connect=8))

        def start(self):
            self.metrics = record_progress(self,manifest)
            super().start()
            if start:
                view = self.view(manifest["day8"])
                if view["ingestion"]["state"] in {"paused","error","partial","waiting_authorization","local_only"}:
                    self.schedule(manifest["day8"],reasoning=True)

        def close(self):
            if hasattr(self,"metrics"):
                self.metrics.set()
            super().close()

    from socket import socket

    webapp.Engine = MilestoneEngine
    server = uvicorn.Server(uvicorn.Config(webapp.create_app(cfg), host="127.0.0.1", port=port))
    # Claim the port before the application lifespan can schedule work or open the shared ledger.
    with socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen(server.config.backlog)
        server.run(sockets=[listener])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--day8",type=Path,default=DAY8)
    server = sub.add_parser("serve")
    server.add_argument("--port",type=int,default=8010)
    server.add_argument("--authorize-deepseek",action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.day8)
    else:
        serve(args.port,args.authorize_deepseek)


if __name__ == "__main__":
    main()
