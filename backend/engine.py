from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, closing, contextmanager
from dataclasses import replace
from io import BytesIO
import json
from sqlite3 import OperationalError
from threading import Event, Lock, RLock
from time import perf_counter, time

from .audio_index import matching_tracks, transcribe
from .config import ConfigurationError, US, encode, key
from .multimodal import build_multimodal
from .overview import generate_overview
from .projects import LIBRARY, Projects, attach, project_row
from .project_knowledge import ProjectKnowledge
from .context import context_identity, context_pass, observation_total
from .ingestion import Ingestion
from .ingestion_resources import IngestionResources
from .encoder import ClipEncoder
from .media import ANCHOR, CHANGE, assert_original, register_metadata, resized_jpeg, sample_chunks
from PIL import Image
from src.pipeline import prefetched
from .query import claim_text, investigate
from .reasoner import ModelError, Reasoner
from .provider_runtime import ProviderRuntime
from .store import Store, cache_semantic_evidence, db_asset, revise, save_frames
from .temporal_sampling import indexed_selection


class BusyError(RuntimeError):
    pass


class SourceChangedError(ValueError):
    pass


class Engine:
    def __init__(self, settings, encoder=None, reasoner=None):
        self.store = Store(settings.database)
        if settings.cloud_modalities:
            self.store.set_workspace_cloud_consent(settings, seed=True)
        self.projects = Projects(self.store)
        self.project_knowledge = ProjectKnowledge(self.store)
        resources = IngestionResources.choose(settings)
        self.encoder = encoder or ClipEncoder(settings.clip_cache, resources.clip_batch, resources.clip_device)
        self.providers = ProviderRuntime(settings, reasoner or Reasoner(settings, self.store))
        self.stop = Event()
        self.guard = RLock()
        self.worker = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-index")
        self.jobs = {}
        self.local_ingestion = Lock()
        self.overview_lock = Lock()
        self.ingestion = Ingestion(self, resources)
        self.context_pauses = {}
        self.semantic_runs = {}
        self.audio_jobs = {}
        self.readers = Counter()
        self.query_locks = [RLock() for _ in range(16)]
        self.conversation_locks = [RLock() for _ in range(16)]

    def start(self):
        self.ingestion.start(recover=self.settings.auto_index)
        if not self.settings.auto_index:
            return
        with self.store.connect() as db:
            unfinished = list(db.execute(
                """SELECT s.id, j.state FROM source s LEFT JOIN ingestion_job j ON j.source=s.id
                   WHERE (s.status IN ('queued','indexing') AND j.state IS NULL)
                      OR (s.status='indexing' AND j.state IN ('complete','local_only','error'))"""))
        for item in unfinished:
            self.ingestion.request(item["id"], resume=item["state"] is not None)
        self.ingestion.recover_workspace_jobs()

    def close(self):
        self.stop.set()
        self.ingestion.close()
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.providers.close()

    @property
    def settings(self):
        return self.providers.active.settings

    @property
    def reasoner(self):
        return self.providers.active.reasoner

    def _provider_job(self, callback, *args):
        provider = self.providers.retain()

        def run():
            with self.providers.bind(provider):
                return callback(*args)

        try:
            future = self.worker.submit(run)
        except BaseException:
            self.providers.release(provider)
            raise
        future.add_done_callback(lambda completed: self.providers.release(provider) if completed.cancelled() else None)
        return future

    def busy(self, source_id):
        if source_id in self.jobs or self.ingestion.active == source_id:
            return True
        job = self.ingestion.state(source_id)
        return bool(job and job["state"] == "queued")

    def register(self, path, *, project_id=None, start_ingestion=None, enhanced=False):
        probe_started = perf_counter()
        asset, stream, stat = register_metadata(path)
        registration_probe_s = perf_counter() - probe_started
        encoder = self.encoder.identity
        visual_version = self.settings.visual_version(encoder)
        source_id = asset.id
        if project_id is not None:
            self.ingestion.start(recover=self.settings.auto_index)
        with self.guard:
            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                preferences = project_row(db, project_id) if project_id is not None else None
                by_id = db.execute("SELECT * FROM source WHERE id=?", (source_id,)).fetchone()
                previous = by_id if by_id and by_id["path"] == asset.path else db.execute(
                    "SELECT * FROM source WHERE path=? ORDER BY created,id LIMIT 1", (asset.path,)).fetchone()
                if previous:
                    source_id = previous["id"]
                elif by_id:
                    # The path-derived ID belongs to a recording already relocated elsewhere.
                    source_id = key("registered-location", asset.id, asset.revision)
                if previous is None:
                    previous = db.execute("""SELECT * FROM source WHERE fingerprint=? AND visual_version=?
                                             ORDER BY created,id LIMIT 1""", (asset.revision, visual_version)).fetchone()
                    if previous:
                        source_id = previous["id"]
                if previous and previous["fingerprint"] != asset.revision:
                    raise SourceChangedError("This path belongs to a different indexed recording. Restore the original or import the changed file from a distinct path.")
                changed = previous and previous["visual_version"] != visual_version
                if changed:
                    if self.busy(source_id) or self.readers[source_id]:
                        raise BusyError("Wait for this video's indexing or investigation to finish, then register it again.")
                    self._invalidate_visual(db, previous, visual_version, encoder)
                if previous:
                    relocate = previous["path"] == asset.path
                    if not relocate and not self.busy(source_id) and not self.readers[source_id]:
                        try:
                            assert_original(previous)
                        except (OSError, ValueError):
                            relocate = True
                    if relocate:
                        db.execute("UPDATE source SET path=?, size=?, mtime_ns=? WHERE id=?",
                                   (asset.path, stat.st_size, stat.st_mtime_ns, source_id))
                else:
                    db.execute(
                        """INSERT INTO source (id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                           video_stream,visual_version,encoder) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (source_id, asset.path, asset.revision, stat.st_size, stat.st_mtime_ns, asset.origin,
                         asset.duration, encode(asset.streams), stream, visual_version, encoder),
                    )
                if preferences is None:
                    db.execute("INSERT OR IGNORE INTO project(id,name) VALUES (?,'Library')", (LIBRARY,))
                attach(db, project_id or LIBRARY, source_id)
                if preferences is not None and (not previous or changed or previous["status"] != "complete"):
                    auto = (self.settings.auto_index and preferences["auto_ingest"]
                            if start_ingestion is None else start_ingestion)
                    db.execute("""INSERT OR IGNORE INTO ingestion_job(source,state,updated,reasoning)
                                  VALUES (?,?,?,?)""", (source_id, "queued" if auto else "paused",
                                                       time(), preferences["automatic_reasoning"]))
                if enhanced:
                    db.execute("""INSERT INTO ingestion_job(source,state,updated,enhanced) VALUES (?,'local_only',?,1)
                                  ON CONFLICT(source) DO UPDATE SET enhanced=1""", (source_id, time()))
                    settled = db.execute("SELECT state FROM ingestion_job WHERE source=?", (source_id,)).fetchone()[0]
            if enhanced and start_ingestion is not False and settled in {"local_only", "complete", "cancelled", "error"}:
                self.ingestion.request(source_id, resume=True)
            if preferences is not None:
                self.ingestion.wake.set()
            elif self.settings.auto_index:
                self.ingestion.request(source_id)
        return self.view(source_id) | {"registration_probe_s": registration_probe_s,
                                       "reused_registration": bool(previous and not changed)}

    def enhancement_status(self):
        settings = self.settings
        if not settings.cloud:
            return dict(available=False, authorized=False, missing=[],
                        reason="Configure a compatible AI provider in Settings to use Enhanced processing.")
        if not settings.cloud_enabled:
            return dict(available=False, authorized=False, missing=[],
                        reason="Verify the AI provider in Settings to use Enhanced processing.")
        missing = sorted({"context", "frames", "transcripts"} - (self.reasoner.workspace_modalities() or set()))
        return dict(available=True, authorized=not missing, missing=missing, provider=settings.provider,
                    model=settings.reasoner_model,
                    reason="" if not missing else
                    "Allow Enhanced processing to share selected frames and transcript context with the provider.")

    def enhance(self, source_ids):
        status = self.enhancement_status()
        if not status["available"] or not status["authorized"]:
            raise ConfigurationError(status["reason"])
        results = []
        for source_id in dict.fromkeys(source_ids):
            self.store.source(source_id)
            with self.guard, self.store.connect() as db:
                db.execute("""INSERT INTO ingestion_job(source,state,updated,enhanced) VALUES (?,'local_only',?,1)
                              ON CONFLICT(source) DO UPDATE SET enhanced=1""", (source_id, time()))
            self.ingestion.request(source_id, resume=True)
            results.append(self.view(source_id))
        return results

    def intelligence(self, result, job):
        readiness = result["readiness"]
        stages = (job or {}).get("stages", {})
        coverage = result["coverage"]
        speechless = (result.get("audio_status") in {"silent", "disabled"} or not coverage["transcript_segments"]
                      or stages.get("fusion", {}).get("state") == "skipped")
        complete = bool(readiness["semantic_complete"] and readiness["overview"]
                        and (readiness["multimodal_complete"] or speechless))
        requested = bool(job and job.get("enhanced"))
        reason = next((stages[name].get("reason") for name in ("semantic", "overview", "fusion")
                       if stages.get(name, {}).get("state") in {"error", "waiting_authorization", "retry_pending", "blocked"}
                       and stages[name].get("reason")), None)
        if complete:
            state = "ready"
        elif not requested:
            state = "off"
        elif not self.ingestion.reasoning_allowed(job):
            state = "blocked"
            reason = reason or "Enhanced processing needs a verified provider in Settings."
        else:
            state = {"queued": "queued", "running": "running", "pausing": "paused", "paused": "paused",
                     "canceling": "canceled", "cancelled": "canceled", "error": "failed",
                     "waiting_authorization": "blocked", "rate_limited": "queued", "retry_pending": "queued",
                     "partial": "paused", "local_only": "queued", "complete": "failed"}.get(job.get("state"), "queued")
            if state == "running" and not any(stages.get(name, {}).get("state") == "running"
                                              for name in ("semantic", "overview", "fusion")):
                state = "queued"
        return dict(level="enhanced" if complete else "local", state=state, requested=requested, reason=reason,
                    observations=coverage["observation_count"], planned_observations=coverage["planned_observations"],
                    overview=bool(readiness["overview"]), episodes=bool(readiness["multimodal"]))

    def _invalidate_visual(self, db, source, version, encoder):
        source_id = source["id"]
        same_sampling = source["visual_version"] == self.settings.visual_version(source["encoder"])
        for table in ("chunk", "ingestion_job", "investigation", "native_ocr_checkpoint"):
            db.execute(f"DELETE FROM {table} WHERE source=?", (source_id,))
        if not same_sampling:
            for table in ("frame", "observation", "summary", "overview", "multimodal", "event", "verification"):
                db.execute(f"DELETE FROM {table} WHERE source=?", (source_id,))
            db.execute("DELETE FROM search WHERE source=? AND kind!='transcript'", (source_id,))
            db.execute("""UPDATE source SET context_status='pending',context_version=NULL,
                          context_error=NULL WHERE id=?""", (source_id,))
        db.execute("""UPDATE source SET visual_version=?,encoder=?,status='queued',visual_error=NULL
                      WHERE id=?""", (version, encoder, source_id))
        revise(db, source_id)

    def schedule(self, source_id, *, reasoning=None):
        with self.guard:
            source = self.store.source(source_id)
            if self.stop.is_set():
                return
            if source["context_status"] == "paused":
                self.store.update(source_id, context_status="pending", context_error=None)
            self.ingestion.request(source_id, resume=True, reasoning=reasoning)

    def control_ingestion(self, source_id, state):
        self.store.source(source_id)
        self.ingestion.control(source_id, state)

    def authorization_changed(self, source_id):
        if self.settings.auto_index:
            self.ingestion.request(source_id, authorization=True)

    def _clear(self, source_id, finished):
        with self.guard:
            if self.jobs.get(source_id) is finished:
                self.jobs.pop(source_id, None)
                self.context_pauses.pop(source_id, None)
                self.ingestion.wake.set()

    def start_audio_job(self, source_id, *, tracks=None, limit=None, fusion=False):
        with self.guard:
            if self.busy(source_id) or len(self.jobs) >= 2 or self.stop.is_set():
                raise BusyError("Wait for the active processing job.")
            source = self.store.source(source_id)
            if fusion:
                if self.settings.provider != "deepseek":
                    raise ConfigurationError("Set the reasoning provider to DeepSeek.")
                self.reasoner.authorize(source, {"context", "transcripts"})
            else:
                assert_original(source)
                matching_tracks(source, tracks)
            status = {"phase": "multimodal" if fusion else "transcribing", "error": None,
                      "selected_tracks": None if fusion else matching_tracks(source, tracks)}
            self.audio_jobs[source_id] = status

            def run():
                try:
                    if fusion:
                        result = build_multimodal(self.store, self.reasoner,
                                                  self.store.source(source_id), self.stop.is_set)
                        if result and result.get("failures"):
                            with self.guard:
                                status.update(phase="partial", error="Some episodes need a retry; completed episodes are saved.")
                            return
                    else:
                        with self.local_ingestion:
                            transcribe(self.store, self.store.source(source_id), self.settings,
                                       self.stop.is_set, tracks, limit,
                                       progress=lambda update: status.update(progress=update))
                except Exception as error:
                    message = self._message(error)
                    if not fusion:
                        self.store.update(source_id, audio_status="error", audio_error=message)
                    with self.guard:
                        status.update(phase="error", error=message)
                else:
                    with self.guard:
                        status["phase"] = "idle"

            future = self._provider_job(run)
            self.jobs[source_id] = future

            def done(completed):
                self._clear(source_id, completed)
                if not fusion and status["phase"] == "idle":
                    self.ingestion.reconcile_manual_audio(source_id)

            future.add_done_callback(done)

    def start_semantic_run(self, source_id):
        with self.guard:
            if self.busy(source_id) or len(self.jobs) >= 2 or self.stop.is_set():
                raise BusyError("Wait for the current source job to finish or pause it.")
            source = self.store.source(source_id)
            if source["status"] != "complete" or not self.store.view(source_id)["search_ready"]:
                raise ValueError("Full semantic processing requires the existing complete visual index.")
            assert_original(source)
            if self.settings.provider != "deepseek":
                raise ConfigurationError("Select DeepSeek for full semantic processing.")
            self.reasoner.authorize(source, {"frames", "context"})
            try:
                self.reasoner.authorize(source, {"transcripts"})
            except ConfigurationError:
                pass
            else:
                raise ConfigurationError("Replace the existing authorization with frames and context only.")
            version = context_identity(self.settings, self.reasoner, source, include_transcripts=False)
            if source["context_version"] != version:
                raise ConfigurationError("The active observations use different settings. Restore the preview settings to resume them.")
            if source["context_status"] == "complete":
                return
            started = perf_counter()
            self.semantic_runs[source_id] = dict(phase="observations", started=started, phase_started=started,
                                                 starting_windows=len(self.store.observations(source_id)),
                                                 failures=0, summary_done=0, summary_total=0)
            pause = Event()
            self.context_pauses[source_id] = pause
            self.store.update(source_id, context_status="working", context_error=None)
            future = self._provider_job(self._run_semantic, source, pause)
            self.jobs[source_id] = future
            future.add_done_callback(lambda completed: self._clear(source_id, completed))

    def _run_semantic(self, source, pause):
        source_id = source["id"]
        settings = replace(self.settings, max_context_windows=0, decode_backend="auto",
                           context_workers=min(2, self.settings.context_workers))

        def report(**changes):
            with self.guard:
                if "phase" in changes:
                    changes["phase_started"] = perf_counter()
                self.semantic_runs[source_id].update(changes)

        stopped = lambda: self.stop.is_set() or pause.is_set()
        try:
            context_pass(self.store, self.reasoner, source, settings, stopped, full_run=True, report=report)
            report(phase="paused" if stopped() else "complete", finished=perf_counter())
        except Exception as error:
            with self.guard:
                failures = max(1, self.semantic_runs[source_id]["failures"])
            report(phase="error", failures=failures, finished=perf_counter())
            self.store.update(source_id, context_status="error", context_error=self._message(error))

    def preview_context(self, source_id, limit):
        with self.guard:
            if self.busy(source_id) or len(self.jobs) >= 2 or self.stop.is_set():
                raise BusyError("Wait for the current source job to finish or pause it.")
            source = self.store.source(source_id)
            if source["status"] != "complete":
                raise ValueError("A context preview requires an existing complete visual index.")
            assert_original(source)
            if self.settings.provider != "deepseek":
                raise ConfigurationError("Select DeepSeek to run this context preview.")
            self.reasoner.authorize(source, {"frames", "context"})
            pause = Event()
            self.context_pauses[source_id] = pause
            future = self._provider_job(self._preview_context, source, pause, limit)
            self.jobs[source_id] = future
            future.add_done_callback(lambda completed: self._clear(source_id, completed))
        return future.result()

    def _preview_context(self, source, pause, limit):
        try:
            return context_pass(self.store, self.reasoner, source, self.settings,
                                lambda: self.stop.is_set() or pause.is_set(), preview_limit=limit)
        except Exception as error:
            self.store.update(source["id"], context_status="error", context_error=self._message(error))
            raise

    def ensure_overview(self, source):
        with self.overview_lock:
            saved = self.store.overview(source["id"], source["context_version"])
            return saved if saved is not None else generate_overview(self.store, self.reasoner, source)

    def pause_context(self, source_id):
        with self.guard:
            source = self.store.source(source_id)
            if source["context_status"] == "complete":
                return
            pause = self.context_pauses.get(source_id)
            if pause:
                pause.set()
            self.ingestion.semantic_pauses.add(source_id)
            self.store.update(source_id, context_status="paused", context_error=None)

    def view(self, source_id):
        result = self.store.view(source_id)
        result["coverage"]["planned_observations"] = observation_total(
            result["duration"], US * self.settings.observation_seconds)
        with self.guard:
            run = self.semantic_runs.get(source_id, {}).copy()
        if run:
            now = run.get("finished", perf_counter())
            completed = result["coverage"]["observation_count"]
            total = result["coverage"]["planned_observations"]
            remaining = max(0, total - completed)
            elapsed = now - run["started"]
            rate = (completed - run["starting_windows"]) * 60 / elapsed if elapsed > 0 else 0
            eta = None
            if run["phase"] == "observations" and rate > 0:
                eta = round(remaining * 60 / rate)
            if run["phase"] == "summarizing" and run["summary_done"]:
                eta = round((run["summary_total"] - run["summary_done"])
                            * (now - run["phase_started"]) / run["summary_done"])
            result["semantic_run"] = dict(
                phase=run["phase"], completed=completed, total=total, remaining=remaining,
                elapsed_seconds=round(elapsed, 1), windows_per_minute=round(rate, 2) if run["phase"] == "observations" else None,
                estimated_seconds=eta, failures=run["failures"], summary_done=run["summary_done"],
                summary_total=run["summary_total"],
                **self.store.semantic_usage(source_id, result["context_version"]),
            )
        result["ingestion"] = self.ingestion.state(source_id)
        audio_progress = self.audio_jobs.get(source_id, {}).get("progress")
        if result["ingestion"] and audio_progress:
            speech_stage = result["ingestion"]["stages"].setdefault("speech", {})
            speech_stage["progress"] = {name: audio_progress.get(name)
                                        for name in ("completed", "total", "device", "elapsed_seconds",
                                                     "eta_seconds", "windows_per_minute")}
        current_version = result["context_version"]
        overview = self.store.overview(source_id, current_version)
        fusion = self.store.multimodal(source_id, current_version)
        try:
            assert_original(result)
            result["original_available"] = True
        except (OSError, ValueError):
            result["original_available"] = False
            result["search_ready"] = False
        result["readiness"] = dict(
            playback=result["original_available"],
            visual_search=result["search_ready"],
            speech_search=bool(result["coverage"]["transcript_segments"]),
            semantic_context=bool(result["coverage"]["observation_count"]),
            semantic_complete=result["context_ready"],
            multimodal=bool(fusion and fusion.get("episodes")),
            multimodal_complete=bool(fusion and fusion.get("complete")),
            overview=bool(overview),
            discovery=bool((overview or {}).get("questions") or (fusion or {}).get("questions")),
        )
        from .readiness import conversation_readiness

        result["intelligence"] = self.intelligence(result, result["ingestion"])
        enhancing = result["status"] == "complete" and (
            result["intelligence"]["state"] in {"queued", "running", "paused", "failed", "blocked", "canceled"}
            or (result["ingestion"] or {}).get("state") in {"running", "queued"})
        with self.store.connect() as db:
            published = db.execute("SELECT 1 FROM knowledge_source WHERE source=?", (source_id,)).fetchone()
            dirty = db.execute("SELECT 1 FROM knowledge_dirty WHERE source=?", (source_id,)).fetchone()
        knowledge_ready = bool(published and (not dirty or enhancing))
        result["readiness"]["conversation"] = conversation_readiness(
            self, result, result["ingestion"], overview, fusion, knowledge_ready)
        result["readiness"]["fusion_progress"] = dict(completed=len((fusion or {}).get("episodes", [])),
            total=(fusion or {}).get("total"), pending=(fusion or {}).get("pending"),
            failures=(fusion or {}).get("failures", []))
        result["playback"] = f"/api/sources/{source_id}/media"
        result["sampling"] = {
            "anchor_seconds": 1, "change_probe_seconds": self.settings.change_seconds,
            "change_threshold": self.settings.change_threshold,
            "note": "Coverage measures scanned time. Sampling can miss brief or subtle actions.",
        }
        return result

    def remove_source(self, source_id):
        """Remove this library entry and its index while preserving the original file."""
        with self.guard, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM source WHERE id=?", (source_id,)).fetchone():
                raise KeyError(source_id)
            if self.busy(source_id) or self.readers[source_id]:
                raise BusyError("Pause processing and wait for active work to finish before removing the index.")
            db.execute("CREATE TEMP TABLE removed_images AS SELECT DISTINCT image FROM frame WHERE source=?", (source_id,))
            db.execute("DELETE FROM search WHERE source=?", (source_id,))
            db.execute("DELETE FROM source WHERE id=?", (source_id,))
            orphan = """SELECT r.image FROM removed_images r
                        WHERE NOT EXISTS (SELECT 1 FROM frame f WHERE f.image=r.image)"""
            db.execute(f"DELETE FROM embedding WHERE image IN ({orphan})")
            db.execute(f"DELETE FROM image WHERE hash IN ({orphan})")
            self.audio_jobs.pop(source_id, None)
            self.semantic_runs.pop(source_id, None)

    def _visual(self, source, *, stopped, decode_backend, decoder_report=None, progress=None):
        source_id = source["id"]
        self.store.update(source_id, status="indexing", visual_error=None)
        with self.store.connect() as db:
            start = db.execute("SELECT COALESCE(MAX(end),0) FROM chunk WHERE source=?",
                               (source_id,)).fetchone()[0]
        began = perf_counter()
        asset = db_asset(source)
        from .native_ocr import NativeOCR

        ocr_report = {}
        if decoder_report is not None and self.settings.native_ocr != "off":
            decoder_report["ocr"] = ocr_report
        worker = (NativeOCR(self.settings.native_ocr,ocr_report)
                  if self.settings.native_ocr != "off" else nullcontext())
        with worker as ocr:
            options = {"decoder_report": decoder_report} if decoder_report is not None else {}
            if ocr:
                options["prepare_ocr"] = ocr.prepare
            chunks = sample_chunks(asset, source["video_stream"], start, self.settings.chunk_seconds * US,
                                   round(self.settings.change_seconds * US), self.settings.change_threshold,
                                   decode_backend, **options)
            with closing(chunks), closing(prefetched(chunks)) as ready:
                self._commit_visual(source, ready, began, stopped, ocr=ocr, progress=progress)
        if stopped():
            return
        if not self.store.view(source_id)["search_ready"]:
            raise ValueError("No evidence frames decoded from the registered video stream.")
        self.store.update(source_id, status="complete")

    def _commit_visual(self, source, chunks, began, stopped, *, ocr=None, progress=None):
        from .native_ocr import save_native_ocr
        source_id = source["id"]
        for left, right, frames in chunks:
            if stopped():
                return
            assert_original(source)
            needed = {}
            with self.store.connect() as db:
                for frame in frames:
                    if frame.image in needed:
                        continue
                    existing = db.execute("SELECT 1 FROM embedding WHERE model=? AND image=?",
                                          (source["encoder"], frame.image)).fetchone()
                    if existing is None:
                        needed[frame.image] = frame.jpeg
            thumbnails = {}
            if needed and hasattr(self.encoder, "images_rgb"):
                images = []
                for digest, jpeg in needed.items():
                    with Image.open(BytesIO(jpeg)) as image:
                        rgb = image.convert("RGB")
                    images.append(rgb)
                    thumbnails[digest] = resized_jpeg(rgb, 320)
                vectors = self.encoder.images_rgb(images)
            else:
                vectors = self.encoder.images(list(needed.values())) if needed else []
            data = {digest: vector.astype("<f2", copy=False).tobytes()
                    for digest, vector in zip(needed, vectors, strict=True)}
            readings = ocr.recognize(frames,stopped) if ocr else []
            if stopped():
                return
            assert_original(source)
            with self.store.connect() as db:
                save_frames(db, source, frames, data, thumbnails)
                if ocr:
                    save_native_ocr(db,source,readings)
                    db.execute("INSERT OR REPLACE INTO native_ocr_checkpoint VALUES (?,?,?,?,?,?,?)",
                               (source_id,left,right,ocr.mode,len(readings),sum(any(bool(variant[-1]) for variant in row[1]) for row in readings),
                                "complete" if ocr.report["state"]=="running" else ocr.report["state"]))
                step = self.settings.observation_seconds * US
                if left % step == 0 and (right % step == 0 or right == source["duration"]):
                    for start in range(left, right, step):
                        end = min(start + step, right)
                        eligible = [frame for frame in frames
                                    if start <= frame.at < end and frame.flags & (ANCHOR | CHANGE)]
                        rows = [dict(time=frame.at, flags=frame.flags, frame=frame) for frame in eligible]
                        selected = indexed_selection(rows, start, end, self.settings.context_frames)
                        cache_semantic_evidence(db, [row["frame"] for row in selected])
                db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)", (
                    source_id, left, right, sum(bool(frame.flags & ANCHOR) for frame in frames),
                    sum(bool(frame.flags & CHANGE) for frame in frames), perf_counter() - began,
                ))
                revise(db, source_id)
            if progress and ocr:
                progress(right,ocr.report.copy())
            began = perf_counter()

    @contextmanager
    def reading(self, source_id):
        with self.guard:
            self.readers[source_id] += 1
        try:
            yield
        finally:
            with self.guard:
                self.readers[source_id] -= 1
                if not self.readers[source_id]:
                    del self.readers[source_id]

    def ask(self, source_id, query, control=None, *, persist=True, transcripts=True, cancelled=None,
            investigate_visual=False, reason_over_text=False, expected_fingerprint=None, suggest_visual=True):
        lock = self.query_locks[int(key(source_id, claim_text(query))[:8], 16) % len(self.query_locks)]
        with lock, self.reading(source_id):
            if expected_fingerprint and self.store.source(source_id)["fingerprint"] != expected_fingerprint:
                raise KeyError("The authorized source revision has changed.")
            return investigate(self.store, self.encoder, self.reasoner, self.settings, source_id, query, control,
                               persist=persist, transcripts=transcripts, cancelled=cancelled, investigate_visual=investigate_visual,
                               reason_over_text=reason_over_text, suggest_visual=suggest_visual)

    def consent(self, source_id, modalities, endpoint, model, version):
        settings = self.settings
        if not settings.cloud or (endpoint, model, version) != (
            settings.reasoner_url, settings.reasoner_model, settings.reasoner_version
        ):
            raise ValueError("Authorization must match the configured cloud endpoint, model and version.")
        with self.reading(source_id):
            source = self.store.source(source_id)
            assert_original(source)
            self.set_source_consent(source, set(modalities) - {"transcripts"}, grant=True)
            self.authorization_changed(source_id)

    def set_source_consent(self, source, modalities, *, grant):
        scope = self.settings.model_scope
        identity = (source["id"], source["fingerprint"])
        with self.reasoner.authorization_lock, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM source WHERE id=? AND fingerprint=?", identity).fetchone():
                raise KeyError("The authorized source revision has changed.")
            denied = db.execute("SELECT modalities FROM consent WHERE source=? AND fingerprint=? AND scope=?",
                                (*identity, scope+"/deny")).fetchone()
            blocked = set(json.loads(denied["modalities"])) if denied else set()
            for names, grant_scope in (({"frames", "context"}, scope), ({"transcripts"}, scope+"/speech")):
                if not names & modalities:
                    continue
                if grant:
                    db.execute("INSERT OR REPLACE INTO consent VALUES (?,?,?,?)",
                               (*identity, grant_scope, encode(sorted(names & modalities))))
                    blocked.difference_update(modalities)
                else:
                    db.execute("DELETE FROM consent WHERE source=? AND fingerprint=? AND scope=?",
                               (*identity, grant_scope))
                    blocked.update(names)
            if blocked:
                db.execute("INSERT OR REPLACE INTO consent VALUES (?,?,?,?)",
                           (*identity, scope+"/deny", encode(sorted(blocked))))
            else:
                db.execute("DELETE FROM consent WHERE source=? AND fingerprint=? AND scope=?",
                           (*identity, scope+"/deny"))
            revise(db, source["id"])

    @staticmethod
    def _message(error):
        if isinstance(error, (ConfigurationError, ModelError, ValueError, RuntimeError, OperationalError)):
            return str(error)
        if isinstance(error, FileNotFoundError):
            return "A required original file, executable or local model could not be found."
        return f"{type(error).__name__} while processing local evidence."
