"""Durable dispatch of the existing media, audio and reasoning processors."""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, replace
import json
import logging
from threading import Event, Thread
from time import time

from .config import ConfigurationError, US, encode
from .context import audio_pass, context_pass, observation_total
from .hardware import nvdec_incompatibility
from .media import ACCELERATED, assert_original
from .multimodal import build_multimodal
from .overview import overview_runtime
from .reasoner import RateLimited, TemporaryProviderError
from .store import db_asset


class Ingestion:
    MAX_RETRIES = 2

    def __init__(self, engine, resources):
        self.engine = engine
        self.store = engine.store
        self.resources = resources
        self.settings = replace(engine.settings, audio_device=resources.audio_device,
                                speech_backend="whisper_cpp" if engine.settings.audio_device == "vulkan" else engine.settings.speech_backend,
                                speech_admission_reason=(resources.admission.get("speech", {}).get("reason")
                                                         if resources.audio_device == "cpu" and
                                                         (engine.settings.audio_device == "vulkan" or
                                                          engine.settings.audio_device == "auto" and engine.settings.speech_backend == "whisper_cpp")
                                                         else None),
                                decode_backend=resources.decode_backend, context_workers=resources.cloud_workers)
        self.wake = Event()
        self.active = None
        self.interrupted = Event()
        self.semantic_pauses = set()
        self.recheck = set()
        self.worker = Thread(target=self.dispatch, name="video-ingestion", daemon=True)
        self.local = ThreadPoolExecutor(max_workers=resources.local_workers, thread_name_prefix="media-local")

    def start(self, recover=False):
        with self.engine.guard:
            if self.worker.ident is not None:
                return
            logging.getLogger("uvicorn.error").info("Ingestion GPU admission: %s", encode(asdict(self.resources)))
            with self.store.connect() as db:
                # A dead process can only prove activity up to its last recorded checkpoint.
                db.execute("""UPDATE ingestion_job SET active_seconds=active_seconds+MAX(0,updated-active_since),
                              active_since=NULL WHERE active_since IS NOT NULL""")
                db.execute("UPDATE ingestion_job SET state='paused' WHERE state='pausing'")
                db.execute("UPDATE ingestion_job SET state='cancelled' WHERE state='canceling'")
                if recover:
                    db.execute("UPDATE ingestion_job SET state='queued' WHERE state='running'")
                else:
                    db.execute("""UPDATE ingestion_job SET state='paused'
                                  WHERE state IN ('running','queued','rate_limited','retry_pending')""")
            self.worker.start()

    def close(self):
        self.wake.set()
        if self.worker.ident is not None:
            self.worker.join()
        self.local.shutdown(wait=True, cancel_futures=True)

    def request(self, source, *, resume=False, authorization=False, reasoning=None):
        with self.engine.guard:
            self.start(recover=self.settings.auto_index)
            with self.store.connect() as db:
                row = db.execute("SELECT state FROM ingestion_job WHERE source=?", (source,)).fetchone()
                if row:
                    state = row["state"]
                    if state in {"queued", "running", "pausing", "canceling"}:
                        if authorization and state == "running":
                            self.recheck.add(source)
                        return
                    if not resume and not (authorization and state == "waiting_authorization"):
                        return
                if self.active == source:
                    return
                db.execute("""INSERT INTO ingestion_job(source,state,updated,reasoning) VALUES (?,'queued',?,?)
                              ON CONFLICT(source) DO UPDATE SET state='queued',error=NULL,
                              retry_at=NULL,retries=0,updated=excluded.updated,
                              reasoning=COALESCE(excluded.reasoning,ingestion_job.reasoning)""",
                           (source, time(), reasoning))
            if resume:
                self.semantic_pauses.discard(source)
            self.wake.set()

    def control(self, source, state):
        with self.engine.guard:
            self.store.source(source)
            active = self.active == source
            with self.store.connect() as db:
                current = db.execute("SELECT state FROM ingestion_job WHERE source=?", (source,)).fetchone()
                if current and current["state"] in {"complete", "local_only", "cancelled", "canceling"}:
                    return
                persisted = {"paused": "pausing", "cancelled": "canceling"}[state] if active else state
                db.execute("""INSERT INTO ingestion_job(source,state,updated) VALUES (?,?,?)
                              ON CONFLICT(source) DO UPDATE SET state=excluded.state,
                              retry_at=NULL,error=NULL,updated=excluded.updated""", (source, persisted, time()))
            if active:
                self.interrupted.set()
            self.wake.set()

    def state(self, source):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM ingestion_job WHERE source=?", (source,)).fetchone()
            if row is None:
                return None
            statuses = db.execute("SELECT status,context_status,audio_status FROM source WHERE id=?",
                                  (source,)).fetchone()
            result = dict(row)
            result["stages"] = json.loads(result["stages"])
            for key in ("visual", "semantic", "speech"):
                actual = statuses[{"visual": "status", "semantic": "context_status", "speech": "audio_status"}[key]]
                if actual == "complete":
                    result["stages"][key] = result["stages"].get(key, {}) | dict(state="ready", reason=None)
        result["resources"] = asdict(self.resources)
        return result

    def job(self, source_id):
        with self.store.connect() as db:
            row = db.execute("SELECT reasoning,enhanced FROM ingestion_job WHERE source=?", (source_id,)).fetchone()
        return dict(row) if row else None

    def reasoning_allowed(self, job):
        settings = self.engine.settings
        if settings.cloud and not settings.cloud_enabled:
            return False
        if job and job.get("enhanced"):
            return bool(settings.cloud)
        return bool(settings.ingest_reasoning and not (job and job.get("reasoning") == 0))

    def explicit_enhancement(self, job):
        return bool(job and job.get("enhanced") and not self.engine.settings.ingest_reasoning)

    def pending_reasoning(self, source):
        if not self.reasoning_allowed(self.job(source["id"])):
            return False
        sid, version = source["id"], source["context_version"]
        if source["context_status"] != "complete":
            return not self.authorize(source, {"frames", "context"})
        if self.store.overview(sid, version) is None:
            return not self.authorize(source, {"context"})
        if source["audio_status"] != "complete" or self.authorize(source, {"context", "transcripts"}):
            return False
        with self.store.connect() as db:
            speech = db.execute("SELECT 1 FROM transcript WHERE source=? LIMIT 1", (sid,)).fetchone()
        return bool(speech and not (self.store.multimodal(sid, version) or {}).get("complete"))

    def reconcile_manual_audio(self, source_id, *, startup=False):
        source = self.store.source(source_id)
        if source["audio_status"] != "complete":
            return
        with self.store.connect() as db:
            job = db.execute("SELECT state,reasoning,stages FROM ingestion_job WHERE source=?",
                             (source_id,)).fetchone()
        speech_stage = json.loads(job["stages"]).get("speech", {}) if job else {}
        stale = job is not None and speech_stage.get("state") != "ready"
        if stale:
            self.stage(source_id, "speech", "ready", hardware=self.stage_device("speech") |
                       self.speech_devices(source_id) | {"reused": True}, manual_completion=True)
        if (not self.settings.auto_index or self.engine.stop.is_set()
                or (job and job["state"] == "cancelled")
                or (startup and not stale and not speech_stage.get("manual_completion"))):
            return
        if self.pending_reasoning(source):
            self.request(source_id, resume=True)

    def recover_workspace_jobs(self):
        with self.store.connect() as db:
            jobs = db.execute("""SELECT j.source,j.state,j.reasoning,s.audio_status
                FROM ingestion_job j JOIN source s ON s.id=j.source
                WHERE j.state IN ('paused','waiting_authorization','local_only','complete')""").fetchall()
        for job in jobs:
            if job["state"] in {"paused", "waiting_authorization"} and job["audio_status"] == "complete":
                self.reconcile_manual_audio(job["source"], startup=True)
            if (job["state"] in {"waiting_authorization", "local_only", "complete"}
                    and self.pending_reasoning(self.store.source(job["source"]))):
                self.request(job["source"], resume=True)

    def stage(self, source, name, state, reason=None, **details):
        with self.engine.guard:
            with self.store.connect() as db:
                stages = json.loads(db.execute("SELECT stages FROM ingestion_job WHERE source=?",
                                               (source,)).fetchone()[0])
                stages[name] = dict(state=state, reason=reason, **details)
                db.execute("UPDATE ingestion_job SET stages=?,updated=? WHERE source=?", (encode(stages), time(), source))

    def claim(self):
        with self.engine.guard:
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                rows = db.execute("""SELECT source FROM ingestion_job WHERE state='queued'
                                     OR (state IN ('rate_limited','retry_pending') AND retry_at<=?)
                                     ORDER BY updated""", (time(),))
                row = next((item for item in rows if item["source"] not in self.engine.jobs), None)
                if row is None or self.engine.stop.is_set():
                    return None
                source = row["source"]
                now = time()
                db.execute("""UPDATE ingestion_job SET state='running',error=NULL,updated=?,
                              started_at=COALESCE(started_at,?),active_since=? WHERE source=?""",
                           (now, now, now, source))
            self.active = source
            self.interrupted.clear()
            return source

    def dispatch(self):
        while not self.engine.stop.is_set():
            self.wake.clear()
            source = self.claim()
            if source is None:
                try:
                    self.engine.project_knowledge.refresh_pending()
                except Exception:
                    logging.getLogger(__name__).warning("Project knowledge refresh was deferred.")
                self.wake.wait(1)
                continue
            error = None
            delay = None
            try:
                state = self.run(source)
                if state in {"complete", "local_only"} and not self.stopped():
                    self.stage(source, "knowledge", "running")
                    try:
                        self.engine.project_knowledge.prepare_source(source)
                    except Exception as failure:
                        self.stage(source, "knowledge", "error", self.engine._message(failure))
                        state = "error"
                    else:
                        self.stage(source, "knowledge", "ready")
            except RateLimited as failure:
                error = str(failure)
                delay = min(900, failure.delay)
                state = "rate_limited"
            except TemporaryProviderError as failure:
                error = str(failure)
                state, delay = "retry_pending", 5
            except Exception as failure:
                error = self.engine._message(failure)
                state = "error"
            if state == "retry_pending" and delay is None:
                error = self.state(source)["stages"]["fusion"]["reason"]
                delay = 5
            self.finish(source, state, error, delay)
            if state == "local_only" and not self.stopped() and self.explicit_enhancement(self.job(source)):
                with self.store.connect() as db:
                    final = db.execute("SELECT state FROM ingestion_job WHERE source=?", (source,)).fetchone()
                if final and final["state"] == "local_only" and self.pending_reasoning(self.store.source(source)):
                    self.request(source, resume=True)

    def finish(self, source, state, error, delay):
        with self.engine.guard:
            with self.store.connect() as db:
                db.execute("""UPDATE ingestion_job SET active_seconds=active_seconds+MAX(0,?-active_since),
                              active_since=NULL WHERE source=? AND active_since IS NOT NULL""", (time(), source))
                job = db.execute("SELECT state,retries,stages FROM ingestion_job WHERE source=?", (source,)).fetchone()
                if job["state"] in {"pausing", "canceling", "paused", "cancelled", "queued"} or self.engine.stop.is_set():
                    stages = json.loads(job["stages"])
                    for stage in stages.values():
                        if stage["state"] == "running":
                            stage["state"] = "pending"
                    final = {"pausing": "paused", "canceling": "cancelled"}.get(job["state"], job["state"])
                    db.execute("UPDATE ingestion_job SET state=?,stages=?,updated=? WHERE source=?",
                               (final, encode(stages), time(), source))
                else:
                    if state == "error" and not error:
                        stages = json.loads(job["stages"])
                        error = next((item.get("reason") for item in stages.values() if item["state"] == "error"), None)
                    if delay is not None and job["retries"] >= self.MAX_RETRIES:
                        state = "error"
                        error = f"Automatic retries exhausted. {error or 'Retry the remaining work manually.'}"
                        stages = json.loads(job["stages"])
                        for stage in stages.values():
                            if stage["state"] in {"rate_limited", "retry_pending", "running"}:
                                stage.update(state="error", reason=error)
                        db.execute("UPDATE ingestion_job SET stages=? WHERE source=?", (encode(stages), source))
                        delay = None
                    elif state == "retry_pending" and delay is not None:
                        delay *= 2 ** job["retries"]
                    if state == "waiting_authorization" and source in self.recheck:
                        state = "queued"
                    db.execute("""UPDATE ingestion_job SET state=?,error=?,retry_at=?,
                                  retries=retries+?,updated=? WHERE source=?""",
                               (state, error, time()+delay if delay is not None else None,
                                int(delay is not None), time(), source))
            self.recheck.discard(source)
            self.active = None

    def stopped(self):
        return self.interrupted.is_set() or self.engine.stop.is_set()

    def semantics_stopped(self, source):
        return self.stopped() or source in self.semantic_pauses

    def stage_device(self, branch):
        probe = self.resources.gpu_probe
        return dict(admission=self.resources.admission.get(branch, {}), gpu_probe=asdict(probe) if probe else None)

    def visual_devices(self, source_id):
        with self.store.connect() as db:
            total, accelerated = db.execute(
                "SELECT COUNT(*), COALESCE(SUM((flags & ?) != 0), 0) FROM frame WHERE source=?",
                (ACCELERATED, source_id)).fetchone()
        return dict(nvdec=accelerated, cpu=total - accelerated)

    def speech_devices(self, source_id):
        with self.store.connect() as db:
            records = db.execute(
                """SELECT DISTINCT json_extract(details,'$.device') AS device,
                          json_extract(details,'$.fallback') AS fallback,
                          json_extract(details,'$.cuda_initialization_fallback') AS initialization,
                          json_extract(details,'$.speech_initialization_fallback') AS speech_initialization,
                          json_extract(details,'$.speech_backend') AS backend
                   FROM speech_checkpoint WHERE source=?""", (source_id,)).fetchall()
        return dict(checkpoint_devices=sorted({row["device"] for row in records if row["device"]}),
                    runtime_fallbacks=sorted({row["fallback"] for row in records if row["fallback"]}),
                    cuda_initialization_fallbacks=sorted({row["initialization"] for row in records
                                                          if row["initialization"]}),
                    speech_initialization_fallbacks=sorted({row["speech_initialization"] for row in records
                                                           if row["speech_initialization"]}),
                    checkpoint_backends=sorted({row["backend"] for row in records if row["backend"]}))

    def visual(self, source):
        source_id = source["id"]
        if self.stopped():
            return
        asset = db_asset(source)
        stream = next(row for row in asset.streams if row["index"] == source["video_stream"])
        reason = nvdec_incompatibility(asset, stream, round(self.settings.change_seconds * US))
        hardware = self.stage_device("decode") | dict(codec=stream["codec_name"], pixel_format=stream["pix_fmt"],
                                                       nvdec_incompatibility=reason)
        if source["status"] == "complete":
            with self.store.connect() as db:
                ocr = db.execute("""SELECT COUNT(*) chunks, SUM(attempted) sampled, SUM(recognized) recognized,
                              SUM(state='unavailable') unavailable_chunks FROM native_ocr_checkpoint WHERE source=?""",(source_id,)).fetchone()
            if ocr["chunks"]:
                hardware["ocr"] = dict(ocr) | {"state":"partial" if ocr["unavailable_chunks"] else "checkpointed"}
            hardware.update(reused=True, indexed_frames=self.visual_devices(source_id))
            self.stage(source_id, "visual", "ready", hardware=hardware)
            return
        self.stage(source_id, "visual", "running", hardware=hardware)
        decoder_report = {}
        try:
            assert_original(source)
            if source["visual_version"] != self.settings.visual_version(self.engine.encoder.identity):
                raise ConfigurationError("Sampling or encoder settings changed. Register the path again.")
            def progress(end, ocr):
                self.stage(source_id,"visual","running",hardware=hardware | {"ocr":ocr,"indexed_through_us":end})

            self.engine._visual(source, stopped=self.stopped, decode_backend=self.settings.decode_backend,
                                decoder_report=decoder_report,progress=progress if self.settings.native_ocr!="off" else None)
        except Exception as error:
            message = self.engine._message(error)
            self.store.update(source_id, status="error", visual_error=message)
            self.stage(source_id, "visual", "error", message,
                       hardware=hardware | decoder_report | dict(indexed_frames=self.visual_devices(source_id)))
        else:
            self.stage(source_id, "visual", "pending" if self.stopped() else "ready",
                       hardware=hardware | decoder_report | dict(indexed_frames=self.visual_devices(source_id)))

    def audio(self, source):
        source_id = source["id"]
        if self.stopped():
            return
        hardware = self.stage_device("speech")
        if source["audio_status"] not in {"complete", "silent"}:
            self.stage(source_id, "speech", "running", hardware=hardware)
            job = dict(phase="transcribing", error=None)
            self.engine.audio_jobs[source_id] = job

            def progress(update):
                job.update(progress=update)
                device = update.get("device")
                if device and device != hardware.get("actual_device"):
                    hardware.update(actual_device=device, **self.speech_devices(source_id))
                    self.stage(source_id, "speech", "running", hardware=hardware)

            try:
                audio_pass(self.store, source, self.settings, self.stopped, progress=progress)
            except Exception as error:
                message = self.engine._message(error)
                self.store.update(source_id, audio_status="error", audio_error=message)
                self.stage(source_id, "speech", "error", message,
                           hardware=hardware | self.speech_devices(source_id))
                job.update(phase="error", error=message)
                return
            job["phase"] = "idle"
        else:
            hardware["reused"] = True
        current = self.store.source(source_id)
        state = {"complete": "ready", "silent": "skipped", "disabled": "disabled"}.get(
            current["audio_status"], "pending")
        self.stage(source_id, "speech", state, current["audio_error"],
                   hardware=hardware | self.speech_devices(source_id))

    def authorize(self, source, modalities):
        try:
            self.engine.reasoner.authorize(source, modalities)
        except ConfigurationError as error:
            return str(error)
        return None

    def audio_after_visual(self, source, visual):
        wait((visual,))
        self.audio(source)

    def run(self, source_id):
        with self.engine.providers.scope():
            return self._run(source_id)

    def _run(self, source_id):
        source = self.store.source(source_id)
        assert_original(source)
        self.stage(source_id, "media", "ready")
        # Both branches keep their own checkpoints. Sequential mode releases
        # the decoder before CUDA ASR starts, while authorized reasoning can
        # still consume committed regions as they become ready.
        with self.engine.local_ingestion:
            if self.stopped():
                return "queued"
            job = self.job(source_id)
            local_first = (self.explicit_enhancement(job) and self.reasoning_allowed(job)
                           and not (source["status"] == "complete"
                                    and source["audio_status"] in {"complete", "silent", "disabled"}))
            visual = self.local.submit(self.visual, source)
            if self.resources.gpu_schedule == "sequential":
                audio = self.local.submit(self.audio_after_visual, source, visual)
            else:
                audio = self.local.submit(self.audio, source)
            try:
                if local_first:
                    for name in ("semantic", "overview", "fusion"):
                        self.stage(source_id, name, "pending", "Starts after local indexing finishes.")
                    state = "local_only"
                else:
                    state = self.run_visual_reasoning(source, visual, audio)
            finally:
                visual.result()
                audio.result()
        if self.stopped():
            return "queued"
        current = self.store.source(source_id)
        if current["status"] == "error" or current["audio_status"] == "error":
            return "error"
        if local_first:
            return "local_only"
        if state == "local_only":
            self.stage(source_id, "fusion", "disabled", "Enhanced processing is not enabled.")
            return state
        if state != "complete":
            self.stage(source_id, "fusion", "blocked", "Complete the visual overview first.")
            return state
        return self.run_fusion(current)

    def run_visual_reasoning(self, source, visual, audio):
        source_id = source["id"]
        if not self.reasoning_allowed(self.job(source_id)):
            for name in ("semantic", "overview", "discovery"):
                self.stage(source_id, name, "disabled", "Automatic reasoning is disabled.")
            return "local_only"
        if self.engine.settings.cloud and not self.engine.settings.cloud_enabled:
            for name in ("semantic", "overview", "discovery"):
                self.stage(source_id, name, "disabled", "External reasoning is disabled in local mode.")
            return "local_only"
        if self.semantics_stopped(source_id) or source["context_status"] == "paused":
            self.stage(source_id, "semantic", "paused")
            return "partial"
        reason = self.authorize(source, {"frames", "context"})
        saved_overview = self.store.overview(source_id, source["context_version"])
        if reason and source["context_status"] != "complete":
            for name in ("semantic", "overview", "discovery"):
                self.stage(source_id, name, "waiting_authorization", reason)
            while reason and not (visual.done() and audio.done()) and not self.semantics_stopped(source_id):
                self.interrupted.wait(.2)
                reason = self.authorize(source, {"frames", "context"})
            if self.semantics_stopped(source_id):
                return "partial"
            if reason:
                return "waiting_authorization"
        stopped = lambda: self.semantics_stopped(source_id)
        failed = {}
        try:
            if source["context_status"] != "complete":
                self.stage(source_id, "semantic", "running")
                frontier = 0
                while not stopped():
                    visual_finished = visual.done()
                    with self.store.connect() as db:
                        covered = db.execute("SELECT COALESCE(MAX(end),0) FROM chunk WHERE source=?",
                                             (source_id,)).fetchone()[0]
                    if covered > frontier:
                        context_pass(self.store, self.engine.reasoner, self.store.source(source_id),
                                     self.settings, stopped, available_end=covered, stream_failures=failed)
                        frontier = covered
                    if visual_finished:
                        break
                    self.interrupted.wait(.2)
                if stopped():
                    if source_id in self.semantic_pauses:
                        self.store.update(source_id, context_status="paused", context_error=None)
                        self.stage(source_id, "semantic", "paused")
                    return "partial"
                if failed:
                    first = min(failed)
                    message = f"Observation at {first / US:.1f}s failed: {failed[first]}"
                    if len(failed) > 1:
                        message += f" ({len(failed)} failed windows.)"
                    self.store.update(source_id, context_status="error", context_error=message)
                    self.stage(source_id, "semantic", "error", message,
                               windows=[dict(start=start, error=failed[start]) for start in sorted(failed)])
                    if saved_overview is None:
                        for name in ("overview", "discovery"):
                            self.stage(source_id, name, "blocked", "Resume the failed observation windows first.")
                    return "error"
                if self.store.source(source_id)["status"] != "complete" or frontier < source["duration"] - US:
                    self.stage(source_id, "semantic", "blocked", "Visual indexing did not finish.")
                    return "error"
                step = self.settings.observation_seconds * US
                expected = observation_total(source["duration"], step)
                if len(self.store.observations(source_id)) == expected:
                    self.store.update(source_id, context_status="complete", context_error=None)
                else:
                    self.store.update(source_id, context_status="partial",
                                      context_error="The context window budget leaves some intervals pending.")
            current = self.store.source(source_id)
            if stopped() or current["context_status"] != "complete":
                self.stage(source_id, "semantic", "partial", current["context_error"])
                return "partial"
        except TemporaryProviderError as error:
            self.stage(source_id, "semantic", "retry_pending", str(error))
            raise
        except ConfigurationError as error:
            if self.authorize(source, {"frames", "context"}):
                self.stage(source_id, "semantic", "waiting_authorization", str(error))
                return "waiting_authorization"
            self.stage(source_id, "semantic", "error", str(error))
            return "error"
        except Exception as error:
            message = self.engine._message(error)
            self.store.update(source_id, context_status="error", context_error=message)
            self.stage(source_id, "semantic", "error", message)
            return "error"
        self.stage(source_id, "semantic", "ready")
        if not saved_overview:
            saved_overview = self.store.overview(source_id, current["context_version"])
        if saved_overview is None:
            reason = self.authorize(current, {"context"})
            if reason:
                self.stage(source_id, "overview", "waiting_authorization", reason)
                return "waiting_authorization"
            self.stage(source_id, "overview", "running")
            try:
                def report_overview(info):
                    self.stage(source_id, "overview", "running", progress=info)

                with overview_runtime(stopped=self.stopped, progress=report_overview):
                    saved_overview = self.engine.ensure_overview(current)
            except TemporaryProviderError as error:
                if self.stopped():
                    self.stage(source_id, "overview", "pending",
                               "Overview was interrupted; completed checkpoints were saved.")
                else:
                    self.stage(source_id, "overview", "retry_pending", str(error))
                raise
            except ConfigurationError as error:
                state = "waiting_authorization" if self.authorize(current, {"context"}) else "error"
                self.stage(source_id, "overview", state, str(error))
                return state
            except Exception as error:
                self.stage(source_id, "overview", "error", self.engine._message(error))
                return "error"
        self.stage(source_id, "overview", "ready")
        self.stage(source_id, "discovery", "ready" if saved_overview.get("questions") else "skipped")
        return "complete"

    def run_fusion(self, source):
        source_id = source["id"]
        existing = self.store.multimodal(source_id, source["context_version"])
        if existing and existing.get("complete"):
            self.stage(source_id, "fusion", "ready")
            return "complete"
        with self.store.connect() as db:
            speech = db.execute("SELECT 1 FROM transcript WHERE source=? LIMIT 1", (source_id,)).fetchone()
        if source["audio_status"] in {"silent", "disabled"} or not speech and source["audio_status"] == "complete":
            self.stage(source_id, "fusion", "skipped", "No indexed speech is available.")
            return "complete"
        if source["audio_status"] != "complete":
            self.stage(source_id, "fusion", "blocked", "Complete speech indexing first.")
            return "partial"
        reason = self.authorize(source, {"context", "transcripts"})
        if reason:
            self.stage(source_id, "fusion", "waiting_authorization", reason)
            return "waiting_authorization"
        self.stage(source_id, "fusion", "running")
        try:
            result = build_multimodal(self.store, self.engine.reasoner, source, self.stopped)
        except TemporaryProviderError as error:
            self.stage(source_id, "fusion", "retry_pending", str(error))
            raise
        except ConfigurationError as error:
            state = "waiting_authorization" if self.authorize(source, {"context", "transcripts"}) else "error"
            self.stage(source_id, "fusion", state, str(error))
            return state
        except Exception as error:
            self.stage(source_id, "fusion", "error", self.engine._message(error))
            return "error"
        if not result:
            return "partial"  # The dispatcher preserves pause and cancellation.
        if not result.get("complete"):
            failures = result.get("failures", [])
            reason = f'{len(failures)} failed and {result["pending"]} pending episode windows.'
            if failures:
                first = failures[0]
                reason += f' First failure ({first["start"]/US:g}–{first["end"]/US:g}s): {first["error"]}'
            self.stage(source_id, "fusion", "retry_pending", reason)
            return "retry_pending"
        self.stage(source_id, "fusion", "ready")
        if result.get("questions"):
            self.stage(source_id, "discovery", "ready")
        return "complete"
