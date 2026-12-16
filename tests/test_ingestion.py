import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings, US
from backend.context import Packet, make_observation
from backend.engine import Engine
from backend.ingestion_resources import IngestionResources
from backend.media import ACCELERATED, decode_samples, sample_chunks
from backend.multimodal import EpisodeContractError, build_multimodal, enrich_episode
from backend.reasoner import InvalidModelOutput, ModelError, RateLimited, Reasoner
from backend.store import Store, invalidate_speech_context

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class Encoder:
    identity = "synthetic-clip"

    def __init__(self):
        self.encoded = 0

    def images(self, jpegs):
        self.encoded += len(jpegs)
        return np.ones((len(jpegs), 4), dtype=np.float32) / 2

    def text(self, phrases):
        return np.ones((len(phrases), 4), dtype=np.float32) / 2


class OfflineReasoner(Reasoner):
    def __init__(self, settings, store, calls, fail_second=False):
        super().__init__(settings, store)
        self.calls = calls
        self.fail_second = fail_second

    def infer(self, source, prompt, schema, images=(), transcript=False, *, kind="context", **options):
        images = list(images)
        modalities = {"context"}
        if images:
            modalities.add("frames")
        if transcript:
            modalities.add("transcripts")
        self.authorize(source, modalities)
        if images:
            start = images[0][1].at
            self.calls.append(("observation", start))
            if start >= 2 * US and self.fail_second:
                raise ModelError("Synthetic provider outage.")
            return dict(visible_entities=["colored square"], environment="studio", activities=["red square appears"],
                        state_changes=["red square appears"], events=["red square appears"],
                        progression="The red square appears in the studio.", evidence=[images[0][0]], uncertainty="")
        self.calls.append((kind, None))
        if kind == "conversation_plan":
            self.calls.append(("conversation_speech", transcript))
            return {"requests": []}
        if kind == "conversation_answer":
            self.calls.append(("conversation_speech", transcript))
            evidence = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            alias, row = next(iter(evidence.items()))
            return {"claims": [{"type": "fact", "text": row["text"], "refs": [alias]}],
                    "uncertainty": "", "more": []}
        if kind == "structured_overview":
            chapter = dict(title="The square changes color", description="A colored square is shown.",
                           activities=["Square demonstration"], highlights=[1], uncertainty="")
            return dict(title="Color demonstration", overview="A colored square appears in the studio.",
                        activities=["Square demonstration"], chapters=[chapter | {"end_observation": 2}],
                        notable=[1], uncertainties=[], questions=[dict(question="When did the square appear?", observation=1)])
        if kind == "multimodal_episode":
            self.calls.append(("shared_speech", transcript))
            empty = dict(text="", refs=[])
            output = dict(title="Color discussion", activity=dict(text="A square appears.", refs=["V1"]),
                          discussion=dict(text="Someone names the color.", refs=["A1"]),
                          objectives=[], reactions=[], events=[], outcomes=[], uncertainty="")
            return options["normalize"](output)
        if kind == "multimodal_overview":
            return dict(overview="A speaker names the color as a square appears.", uncertainty="")
        return dict(title="Square", summary="A red square appears.", uncertainty="")


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=DATA_ROOT, prefix="ingestion-test-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.video = cls.root / "short.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin",
                        "-f", "lavfi", "-i", "color=red:size=160x90:rate=10:d=2",
                        "-f", "lavfi", "-i", "color=blue:size=160x90:rate=10:d=2",
                        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                        "-threads", "1", "-c:v", "libx264", "-an", str(cls.video)], check=True, timeout=12)

    def settings(self, name, **options):
        options.setdefault("decode_backend", "cpu")
        return Settings(database=self.root / (name + ".sqlite3"), observation_seconds=2, chunk_seconds=2,
                        provider="deepseek", cloud_enabled=True, reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                        reasoner_version=DEEPSEEK_VERSION, api_key="offline-fixture", timeout=2, **options)

    def engine(self, settings, calls, **options):
        return Engine(settings, encoder=Encoder(),
                      reasoner=OfflineReasoner(settings, Store(settings.database), calls, **options))

    def wait(self, operation, predicate):
        deadline = monotonic() + 8
        while monotonic() < deadline:
            result = operation()
            if predicate(result):
                return result
            sleep(.035)
        self.fail(f"Timed out waiting for state. Last state: {result}")

    def get(self, client, source):
        response = client.get(f"/api/sources/{source}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def register(self, client):
        response = client.post("/api/sources", json={"path": str(self.video)})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def test_unauthorized_import_finishes_local_stages_and_deduplicates(self):
        settings = self.settings("unauthorized")
        calls = []
        engine = self.engine(settings, calls)
        with (patch("backend.app.Engine", return_value=engine),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            source = self.register(client)
            row = self.wait(lambda: self.get(client, source),
                            lambda x: x["ingestion"]["state"] == "waiting_authorization")
            self.assertTrue(row["readiness"]["visual_search"])
            self.assertEqual(row["audio_status"], "silent")
            self.assertEqual(row["coverage"]["indexed_us"], 4 * US)
            count = engine.encoder.encoded
            self.assertEqual(self.register(client), source)
            exact_copy = self.root / "copy.mp4"
            exact_copy.write_bytes(self.video.read_bytes())
            duplicate = client.post("/api/sources", json={"path": str(exact_copy)})
            self.assertEqual(duplicate.json()["id"], source)
            self.assertEqual(self.get(client, source)["ingestion"]["state"], "waiting_authorization")
            self.assertEqual(engine.encoder.encoded, count)
            self.assertEqual(calls, [])

    def test_early_query_provider_failure_and_resume_use_existing_windows(self):
        settings = self.settings("early")
        calls = []
        engine = self.engine(settings, calls, fail_second=True)
        release = Event()

        def paced(*args, **kwargs):
            for start, end, frames in sample_chunks(*args, **kwargs):
                if start == 2 * US and not release.wait(8):
                    raise RuntimeError("Synthetic decode gate was not released.")
                yield start, end, frames

        with (patch("backend.app.Engine", return_value=engine),
              patch("backend.engine.sample_chunks", side_effect=paced),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            try:
                source = self.register(client)
                base = f"/api/sources/{source}"
                response = client.post(base + "/consent", json=dict(
                    endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION,
                    modalities=["frames", "context"]))
                self.assertEqual(response.status_code, 202, response.text)
                row = self.wait(lambda: self.get(client, source),
                                lambda x: x["readiness"]["semantic_context"])
                self.assertEqual(row["coverage"]["indexed_us"], 2 * US)
                self.assertEqual(row["status"], "indexing")
                answer = client.post(base + "/query", json={"query": "When did the red square appear?"})
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual(answer.json()["verdict"], "indexed")
                self.assertEqual(answer.json()["findings"][0]["start"], 0)
                self.assertTrue(answer.json()["findings"][0]["evidence"])
            finally:
                release.set()

            failed = self.wait(lambda: self.get(client, source), lambda x: x["ingestion"]["state"] == "error")
            self.assertEqual(failed["coverage"]["observation_count"], 1)
            self.assertTrue(failed["readiness"]["visual_search"])
            self.assertEqual(failed["audio_status"], "silent")
            engine.reasoner.fail_second = False
            self.assertEqual(client.post(base + "/resume").status_code, 202)
            done = self.wait(lambda: self.get(client, source), lambda x: x["ingestion"]["state"] == "complete")
            self.assertEqual(done["coverage"]["observation_count"], 2)
            self.assertTrue(done["readiness"]["overview"] and done["readiness"]["discovery"])
            self.assertEqual(done["ingestion"]["stages"]["fusion"]["state"], "skipped")
            first = [t for kind, t in calls if kind == "observation" and t < 2 * US]
            second = [t for kind, t in calls if kind == "observation" and t >= 2 * US]
            self.assertEqual((len(first), len(second)), (1, 2))

    def test_visual_overview_precedes_audio_and_transcript_consent_unlocks_fusion(self):
        settings = self.settings("multimodal")
        calls = []
        engine = self.engine(settings, calls)
        release_audio = Event()
        audio_started = Event()

        def cached_speech(store, source, settings, stopped, *, progress=None):
            audio_started.set()
            if not release_audio.wait(8) or stopped():
                return
            with store.connect() as db:
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("synthetic-words", source["id"], 1, 0, US, "The square is red.", "{}"))
            store.update(source["id"], audio_status="complete")

        with (patch("backend.app.Engine", return_value=engine),
              patch("backend.ingestion.audio_pass", side_effect=cached_speech),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            try:
                source = self.register(client)
                base = f"/api/sources/{source}"
                self.assertTrue(audio_started.wait(4))
                response = client.post(base + "/consent", json=dict(
                    endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION,
                    modalities=["frames", "context"]))
                self.assertEqual(response.status_code, 202, response.text)
                row = self.wait(lambda: self.get(client, source), lambda x: x["readiness"]["overview"])
                self.assertFalse(row["readiness"]["speech_search"])
                self.assertFalse(row["readiness"]["multimodal"])
            finally:
                release_audio.set()
            waiting = self.wait(lambda: self.get(client, source),
                                lambda x: (x["ingestion"]["stages"].get("fusion") or {}).get("state")
                                          == "waiting_authorization")
            self.assertTrue(waiting["readiness"]["speech_search"])
            self.assertFalse(any(kind == "shared_speech" for kind, _ in calls))
            response = client.post(base + "/speech-consent", json=dict(
                endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION))
            self.assertEqual(response.status_code, 204, response.text)
            done = self.wait(lambda: self.get(client, source), lambda x: x["ingestion"]["state"] == "complete")
            self.assertTrue(done["readiness"]["multimodal_complete"])
            self.assertEqual(len([entry for entry in calls if entry[0] == "observation"]), 2)
            pack = client.get(base + "/multimodal").json()
            self.assertEqual(pack["episodes"][0]["discussion"]["references"][0]["id"], "synthetic-words")
            self.assertIn(("shared_speech", True), calls)

    def test_fusion_retry_reuses_successful_episodes_and_rejects_invented_reactions(self):
        settings = self.settings("fusion-contract", cloud_modalities=("context", "transcripts"))
        engine = self.engine(settings, [])
        self.addCleanup(engine.close)
        with patch("backend.ingestion.Ingestion.start"):
            sid = engine.register(str(self.video), project_id="library", start_ingestion=False)["id"]
        engine.store.update(sid, audio_status="complete", context_version="fixture")
        source = engine.store.source(sid)
        rows = [dict(id=f"o{i}", start=i * US, end=(i + 1) * US, body=dict(environment="Studio", visible_entities=[], activities=[], state_changes=[],
                          progression="Square.", uncertainty=""))
                for i in range(2)]
        with engine.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       ("words", sid, 1, 0, 2 * US, "The square changed.", "{}"))

        calls = []
        def model(_source, prompt, schema, *, kind, normalize=None, **kwargs):
            calls.append(kind)
            if kind == "multimodal_overview":
                return {"overview": "A square changes.", "uncertainty": ""}
            empty = {"text": "", "refs": []}
            return normalize(dict(title="Square", activity={"text": "Square.", "refs": ["V1"]},
                discussion=empty, objectives=[], events=[], outcomes=[], uncertainty="",
                reactions={"text": "The square changed.", "refs": ["A1" if model.valid else "A99"]}))

        model.valid = False
        with patch.object(engine.reasoner, "infer", side_effect=model):
            with self.assertRaisesRegex(EpisodeContractError, "A99"):
                enrich_episode(engine.reasoner, source, rows[:1],
                               [{"id": "words", "start": 0, "end": US, "track": 1, "text": "The square changed."}])
        with (patch.object(engine.store, "observations", return_value=rows),
              patch("backend.multimodal.partition", return_value=[(0, 1), (1, 2)]),
              patch.object(engine.reasoner, "infer", side_effect=model) as infer):
            model.valid = True
            def fail_last(*args, **kwargs):
                if kwargs["kind"].startswith("multimodal_episode"):
                    model.valid = len(calls) == 2
                return model(*args, **kwargs)
            infer.side_effect = fail_last
            with engine.store.connect() as db:
                db.execute("UPDATE ingestion_job SET state='queued' WHERE source=?", (sid,))
            self.assertEqual(engine.ingestion.claim(), sid)
            self.assertEqual(engine.ingestion.run_fusion(source), "retry_pending")
            engine.ingestion.finish(sid, "retry_pending", "One malformed episode.", 0)
            retry = engine.ingestion.state(sid)
            self.assertEqual((retry["state"], retry["retries"]), ("retry_pending", 1))
            self.assertIsNotNone(retry["retry_at"])
            self.assertEqual(engine.ingestion.claim(), sid)
            saved = engine.store.multimodal(sid, source["context_version"])
            self.assertEqual((len(saved["episodes"]), len(saved["failures"]), saved["pending"]), (1, 1, 0))
            first = saved["episodes"][0]
            model.valid = True
            infer.side_effect = model
            calls.clear()
            self.assertEqual(engine.ingestion.run_fusion(source), "complete")
            saved = engine.store.multimodal(sid, source["context_version"])
            self.assertEqual(saved["episodes"][0], first)
            self.assertEqual(calls, ["multimodal_episode", "multimodal_overview"])

    def test_workspace_grant_and_manual_audio_reconcile_without_reindex(self):
        settings = self.settings("workspace", cloud_modalities=("frames", "context", "transcripts"))
        calls = []
        engine = self.engine(settings, calls)

        def cached_speech(store, source, cfg, stopped, *, progress=None):
            with store.connect() as db:
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("workspace-words", source["id"], 1, 0, US, "The square is red.", "{}"))
            store.update(source["id"], audio_status="complete")

        def finish_audio(store, source, *args, **kwargs):
            store.update(source["id"], audio_status="complete")

        with (patch("backend.app.Engine", return_value=engine),
              patch("backend.ingestion.audio_pass", side_effect=cached_speech) as automatic_audio,
              patch("backend.engine.transcribe", side_effect=finish_audio) as manual,
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            source = self.register(client)
            base = f"/api/sources/{source}"
            self.wait(lambda: self.get(client, source), lambda row: row["ingestion"]["state"] == "complete")
            self.assertEqual(client.get(base + "/privacy").json()["authorized"],
                             {"frames": True, "context": True, "transcripts": True})
            self.assertEqual(client.get("/api/health").json()["reasoner"]["processing_mode"], "cloud")
            with engine.store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM consent").fetchone()[0], 0)
                old = [tuple(r) for r in db.execute("SELECT id,start,end,text FROM transcript")]
                db.execute("""UPDATE overview SET body=json_set(body, '$.overview',
                    json_extract(body,'$.overview') || ' Speech content is not transcribed anywhere.',
                    '$.uncertainties', json_array('Speech is never transcribed.')) WHERE source=?""", (source,))
            observations = engine.store.observations(source)
            before = engine.encoder.encoded
            engine.control_ingestion(source, "paused")
            engine.ingestion.stage(source, "speech", "pending")
            # Preserve the visual overview, but simulate an interrupted handoff before fusion.
            with engine.store.connect() as db:
                db.execute("DELETE FROM multimodal WHERE source=?", (source,))
            self.assertFalse(self.get(client, source)["readiness"]["conversation"]["ready"])
            self.assertEqual(client.post("/api/projects/library/ask", json={
                "query": "What is this recording about?", "scope": "video", "video_ids": [source],
            }).status_code, 409)
            engine.store.update(source, audio_status="partial")
            self.assertEqual(client.post(base + "/audio", json={}).status_code, 202)
            ready = self.wait(lambda: self.get(client, source),
                              lambda row: row["ingestion"]["state"] == "complete" and row["readiness"]["conversation"]["ready"])
            self.assertTrue(ready["readiness"]["multimodal_complete"])
            manual.assert_called_once()
            automatic_audio.assert_called_once()
            self.assertEqual(ready["ingestion"]["stages"]["speech"]["state"], "ready")
            self.assertEqual(engine.encoder.encoded, before)
            self.assertEqual(engine.store.observations(source), observations)
            with engine.store.connect() as db:
                self.assertEqual([tuple(r) for r in db.execute("SELECT id,start,end,text FROM transcript")], old)
            self.assertEqual(len([entry for entry in calls if entry[0] == "observation"]), 2)
            for scope, ids in (("video", [source]), ("project", [])):
                answer = client.post("/api/projects/library/ask", json={
                    "query": "What's this recording about?", "scope": scope, "video_ids": ids, "read_only": True,
                }).json()
                self.assertEqual(answer["mode"], "deepseek", answer)
                self.assertIn(("conversation_speech", True), calls)
            fallback = client.post("/api/projects/library/ask", json={
                "query": "What is this video about?", "scope": "video", "video_ids": [source],
                "cloud": False, "include_transcripts": False, "read_only": True,
            }).json()
            self.assertIn("Visual overview", fallback["answer"])
            self.assertIn("colored square", fallback["answer"])
            self.assertNotIn("not transcribed anywhere", fallback["answer"])
            self.assertEqual(client.get(base + "/overview").json()["uncertainties"], [])

        reopened_settings = replace(settings, cloud_modalities=())
        reopened = self.engine(reopened_settings, [])
        reopened.reasoner.authorize(reopened.store.source(source), {"frames", "context", "transcripts"})
        different_revision = Reasoner(replace(reopened_settings, reasoner_version="different-review"), reopened.store)
        self.addCleanup(different_revision.close)
        with self.assertRaisesRegex(ConfigurationError, "Workspace consent"):
            different_revision.authorize(reopened.store.source(source), {"context"})
        local_settings = replace(reopened_settings, cloud_enabled=False)
        local = Reasoner(local_settings, reopened.store)
        local.close()
        local._client = httpx.Client(transport=httpx.MockTransport(
            lambda _: self.fail("Local mode reached external transport")))
        self.addCleanup(local.close)
        with self.assertRaisesRegex(ConfigurationError, "disabled in local mode"):
            local.infer(reopened.store.source(source), "private evidence", {})
        with self.assertRaisesRegex(ConfigurationError, "evidence type"):
            reopened.reasoner.authorize(reopened.store.source(source), {"raw_audio"})

        # Reproduce the old paused-job shape across a restart, with speech
        # already committed but unable to hand off to automatic fusion.
        reopened.control_ingestion(source, "paused")
        reopened.ingestion.stage(source, "speech", "pending")
        with reopened.store.connect() as db:
            db.execute("DELETE FROM multimodal WHERE source=?", (source,))
        with (patch("backend.app.Engine", return_value=reopened),
              patch("backend.ingestion.audio_pass", side_effect=AssertionError("Repeated audio work")),
              TestClient(create_app(reopened_settings), base_url="http://127.0.0.1") as client):
            self.wait(lambda: self.get(client, source),
                      lambda row: row["ingestion"]["state"] == "complete" and row["readiness"]["multimodal_complete"])
            self.assertEqual(reopened.encoder.encoded, 0)
            self.assertEqual(reopened.store.observations(source), observations)

    def test_pause_cancel_resume_and_restart_checkpoint(self):
        settings = self.settings("recovery", ingest_reasoning=False)
        calls = []
        engine = self.engine(settings, calls)
        release = Event()

        def paced(*args, **kwargs):
            for start, end, frames in sample_chunks(*args, **kwargs):
                if start == 2 * US and not release.wait(8):
                    raise RuntimeError("Synthetic decode gate was not released.")
                yield start, end, frames

        with (patch("backend.app.Engine", return_value=engine),
              patch("backend.engine.sample_chunks", side_effect=paced),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            try:
                source = self.register(client)
                base = f"/api/sources/{source}"
                paused = self.wait(lambda: self.get(client, source), lambda x: x["search_ready"])
                self.assertEqual(paused["coverage"]["indexed_us"], 2 * US)
                response = client.post(base + "/ingestion/pause")
                self.assertEqual(response.json()["ingestion"]["state"], "pausing")
            finally:
                release.set()
            self.wait(lambda: engine.ingestion.active, lambda source: source is None)
            self.assertEqual(self.get(client, source)["ingestion"]["state"], "paused")
            self.assertEqual(self.get(client, source)["coverage"]["indexed_us"], 2 * US)
            self.assertEqual(client.post(base + "/ingestion/cancel").json()["ingestion"]["state"], "cancelled")

        resumed = self.engine(settings, calls)
        with (patch("backend.app.Engine", return_value=resumed),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            self.assertEqual(self.get(client, source)["ingestion"]["state"], "cancelled")
            self.assertEqual(client.post(base + "/resume").status_code, 202)
            done = self.wait(lambda: self.get(client, source), lambda x: x["ingestion"]["state"] == "local_only")
            self.assertEqual(done["coverage"]["indexed_us"], 4 * US)
            self.assertEqual(resumed.encoder.encoded, 1)

        # Save the state a process crash would leave after committing the first chunk.
        with resumed.store.connect() as db:
            db.execute("DELETE FROM chunk WHERE source=? AND start=?", (source, 2 * US))
            db.execute("UPDATE source SET status='indexing' WHERE id=?", (source,))
            db.execute("UPDATE ingestion_job SET state='running' WHERE source=?", (source,))
        restarted = self.engine(settings, calls)
        with (patch("backend.app.Engine", return_value=restarted),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            recovered = self.wait(lambda: self.get(client, source),
                                  lambda x: x["ingestion"]["state"] == "local_only")
            self.assertEqual(recovered["coverage"]["indexed_us"], 4 * US)
            self.assertEqual(restarted.encoder.encoded, 0)
        self.assertEqual(calls, [])

    def test_rate_limit_blocks_further_transport_and_preserves_scope(self):
        settings = self.settings("rate")
        store = Store(settings.database)
        requested = []

        def reject(request):
            requested.append(request)
            return httpx.Response(429, headers={"Retry-After": "2"}, request=request)

        adapter = Reasoner(settings, store)
        adapter.close()
        adapter._client = httpx.Client(transport=httpx.MockTransport(reject))
        self.addCleanup(adapter.close)
        with patch.object(adapter, "authorize") as authorize:
            with self.assertRaises(RateLimited) as error:
                adapter.infer({}, "Synthetic test", {})
            self.assertEqual(error.exception.delay, 2)
            # One pre-dispatch scope check plus the locked admission recheck.
            self.assertEqual(authorize.call_count, 2)
            with self.assertRaises(RateLimited):
                adapter.infer({}, "Synthetic test", {})
            # The retry still checks scope before the cooldown rejects transport.
            self.assertEqual(authorize.call_count, 3)
        self.assertEqual(len(requested), 1)

    def test_observation_activity_limit_is_consistent_through_corrective_retry(self):
        settings = self.settings("observation-contract")
        reasoner = Reasoner(settings, Store(settings.database))
        reasoner.close()
        prompts = []
        accept_retry = False

        def response(request):
            messages = json.loads(request.content)["messages"]
            prompts.append(messages[-1]["content"][0]["text"])
            activities = ["sits", "turns", "speaks"]
            if not accept_retry or "Correct the JSON contract failure" not in prompts[-1]:
                activities.append("gestures")
            result = dict(visible_entities=["speaker", "chair", "table", "lamp"], environment="room",
                          activities=activities, state_changes=[], events=[], progression="A speaker turns.",
                          evidence=["F01"], uncertainty="")
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

        reasoner._client = httpx.Client(transport=httpx.MockTransport(response))
        self.addCleanup(reasoner.close)
        packet = Packet([SimpleNamespace(jpeg=b"fixture", at=0, reference=lambda: {"id": "frame-1"})], [])
        with (patch.object(reasoner, "authorize"),
              patch("backend.reasoner.render_for_model", return_value=b"fixture")):
            with self.assertRaisesRegex(InvalidModelOutput, r"response\.activities has 4 items, maximum 3"):
                make_observation(reasoner, {}, packet, 0, 2 * US)
            self.assertEqual(len(prompts), 2)
            self.assertIn("response.activities has 4 items, maximum 3", prompts[1])
            self.assertTrue(all("up to three entries each in activities, state_changes, and events" in prompt
                                for prompt in prompts))
            self.assertFalse(any("four per list" in prompt for prompt in prompts))
            accept_retry = True
            result = make_observation(reasoner, {}, packet, 0, 2 * US)
            self.assertEqual(len(prompts), 4)
            self.assertEqual(len(result["visible_entities"]), 4)
            self.assertEqual(len(result["activities"]), 3)
            self.assertEqual(result["evidence"], [{"kind": "frame", "id": "frame-1"}])

    def test_invalid_window_blocks_overview_and_resume_reuses_first_window(self):
        settings = self.settings("invalid-window")
        calls = []
        engine = self.engine(settings, calls)
        infer = engine.reasoner.infer
        reject = True

        def infer_with_rejection(source, prompt, schema, images=(), transcript=False, **options):
            images = list(images)
            if reject and images and images[0][1].at >= 2 * US:
                raise InvalidModelOutput("Model output failed the structured evidence contract at "
                                         "response.activities has 4 items, maximum 3.")
            return infer(source, prompt, schema, images, transcript, **options)

        with (patch("backend.app.Engine", return_value=engine),
              patch.object(engine.reasoner, "infer", side_effect=infer_with_rejection),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            source = self.register(client)
            base = f"/api/sources/{source}"
            client.post(base + "/consent", json=dict(endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL,
                                                     version=DEEPSEEK_VERSION, modalities=["frames", "context"]))
            failed = self.wait(lambda: self.get(client, source), lambda row: row["ingestion"]["state"] == "error")
            self.assertIn("response.activities has 4 items", failed["context_error"])
            self.assertEqual(failed["ingestion"]["stages"]["overview"]["state"], "blocked")
            cached = engine.store.observations(source)
            self.assertEqual([row["start"] for row in cached], [0])
            reject = False
            self.assertEqual(client.post(base + "/resume").status_code, 202)
            self.wait(lambda: self.get(client, source), lambda row: row["ingestion"]["state"] == "complete")
            self.assertEqual(engine.store.observations(source)[0], cached[0])
            self.assertEqual([at for stage, at in calls if stage == "observation" and at == 0], [0])

    def test_sequential_schedule_waits_for_visual_before_running_audio(self):
        settings = self.settings("sequential", auto_index=False, ingest_reasoning=False, gpu_schedule="sequential")
        engine = self.engine(settings, [])
        self.addCleanup(engine.close)
        source = engine.register(self.video, start_ingestion=False)["id"]
        with engine.store.connect() as db:
            db.execute("INSERT INTO ingestion_job(source,state,updated,reasoning) VALUES (?,'running',0,0)", (source,))
        visual_running, finish_visual, audio_running = Event(), Event(), Event()

        def visual(_):
            visual_running.set()
            self.assertTrue(finish_visual.wait(3))

        with (patch.object(engine.ingestion, "visual", side_effect=visual),
              patch.object(engine.ingestion, "audio", side_effect=lambda _: audio_running.set()),
              patch.object(engine.ingestion, "run_visual_reasoning", return_value="local_only"),
              ThreadPoolExecutor(max_workers=1) as executor):
            job = executor.submit(engine.ingestion.run, source)
            try:
                self.assertTrue(visual_running.wait(3))
                self.assertFalse(audio_running.wait(.1))
            finally:
                finish_visual.set()
            self.assertEqual(job.result(timeout=3), "local_only")
            self.assertTrue(audio_running.is_set())

    def test_auto_decode_falls_back_and_resumes_after_the_last_gpu_timestamp(self):
        asset = SimpleNamespace(origin=0, duration=4 * US, streams=[
            {"index": 0, "codec_name": "vp9", "pix_fmt": "yuv420p"}])
        report = {}
        with patch("backend.media.frames", return_value=[(0, "cpu")]) as software:
            self.assertEqual(list(decode_samples(asset, 0, 0, US, "auto", decoder_report=report)), [(0, "cpu", 0)])
            software.assert_called_once_with(asset, 0, asset.duration, 0, threads=2)
        self.assertIn("vp9", report["runtime_fallback"])

        def failing_hardware(*args):
            yield 2 * US, "gpu"
            raise RuntimeError("synthetic CUDA exhaustion")

        with (patch("backend.hardware.samples", side_effect=failing_hardware),
              patch("backend.media.frames", return_value=[(3 * US, "cpu")]) as software):
            self.assertEqual(list(decode_samples(asset, 0, 0, US, "auto")),
                             [(2 * US, "gpu", ACCELERATED), (3 * US, "cpu", 0)])
            software.assert_called_once_with(asset, 2 * US + 1, asset.duration, 0, threads=2)

    def test_low_memory_policy_and_speech_invalidation(self):
        settings = self.settings("invalidate", decode_backend="auto")
        policy = IngestionResources.choose(settings, memory=(2900, 4096))
        self.assertEqual((policy.clip_device, policy.audio_device, policy.decode_backend, policy.gpu_schedule),
                         ("cpu", "auto", "auto", "sequential"))
        without_asr_cuda = IngestionResources.choose(settings, memory=(1100, 4096))
        self.assertEqual((without_asr_cuda.audio_device, without_asr_cuda.decode_backend), ("cpu", "auto"))
        self.assertEqual(IngestionResources.choose(settings, memory=(600, 4096)).decode_backend, "cpu")
        override = IngestionResources.choose(self.settings("invalidate", decode_backend="auto",
                                                            gpu_schedule="concurrent"), memory=(2900, 4096))
        self.assertEqual(override.gpu_schedule, "concurrent")
        self.assertEqual(IngestionResources.choose(self.settings("invalidate", decode_backend="nvdec"),
                                                    memory=(0, 0)).decode_backend, "auto")
        self.assertLessEqual(policy.cloud_workers, 2)
        self.assertEqual(policy.gpu_probe.free_mib, 2900)
        self.assertEqual(policy.admission["speech"]["reason"], "cuda_attempt_admitted")
        self.assertEqual(without_asr_cuda.admission["speech"]["reason"], "insufficient_free_vram")
        with patch("backend.ingestion_resources.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("nvidia-smi", timeout=1)):
            unprobed = IngestionResources.choose(settings)
        self.assertIsNone(unprobed.gpu_probe.free_mib)
        self.assertEqual(unprobed.admission["speech"]["reason"], "nvidia_smi_timeout")
        self.assertEqual((unprobed.decode_backend, unprobed.audio_device), ("cpu", "cpu"))
        settings = self.settings("invalidate", auto_index=False)
        engine = self.engine(settings, [])
        self.addCleanup(engine.close)
        source = engine.register(self.video)["id"]
        original = dict(complete=True, overview="Two episodes", total=2, questions=["old"],
                        episodes=[dict(start=0, end=2*US), dict(start=2*US, end=4*US)])
        with engine.store.connect() as db:
            db.execute("INSERT INTO multimodal VALUES (?,?,?)", (source, "fixture", json.dumps(original)))
            invalidate_speech_context(db, source, 2*US, 4*US)
        result = engine.store.multimodal(source, "fixture")
        self.assertFalse(result["complete"])
        self.assertEqual(result["episodes"], original["episodes"][:1])
        self.assertNotIn("overview", result)
