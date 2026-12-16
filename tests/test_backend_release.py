"""Bounded acceptance against the real API, isolated SQLite and synthetic media."""
from dataclasses import replace
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings
from backend.contracts import AnswerEnvelope, ErrorEnvelope, Processing, Readiness, answer_contract
from backend.conversational import comparison_missing, local_plan
from backend.engine import Engine
from backend.reasoner import BudgetExhausted, Reasoner, TemporaryProviderError, object_schema, short_text
from backend.runtime import workspace_owner
from backend.store import Store
from test_ingestion import Encoder, OfflineReasoner

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class BackendReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=DATA_ROOT, prefix="release-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = Settings(database=self.root / "release.sqlite3", chunk_seconds=2,
                                 observation_seconds=2, decode_backend="cpu", ingest_reasoning=False)

    def video(self, name, color):
        out = self.root / name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        f"color={color}:size=160x90:rate=10:d=4", "-threads", "1", "-c:v", "libx264",
                        "-an", str(out)], check=True, timeout=12)
        return out

    def client(self, engine):
        return TestClient(create_app(engine.settings), base_url="http://127.0.0.1")

    def wait(self, read, predicate, seconds=16):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            row = read()
            if predicate(row):
                return row
            sleep(.07)
        self.fail("The fixture did not reach the expected release state.")

    def test_vite_proxy_preserves_the_origin_for_sensitive_routes(self):
        backend = Engine(replace(self.settings, auto_index=False), encoder=Encoder())
        with (patch("backend.app.Engine", return_value=backend),
              patch("backend.app.select_local_recordings", return_value=[]) as picker,
              TestClient(create_app(backend.settings), base_url="http://127.0.0.1:4281") as client):
            path = "/api/projects/library/import/local-picker"
            ui = {"Origin": "http://127.0.0.1:4280", "Sec-Fetch-Site": "same-origin"}
            self.assertEqual(client.post(path, json={}, headers=ui).status_code, 403)
            self.assertEqual(client.post(path, json={}, headers=ui | {
                "X-Forwarded-Host": "127.0.0.1:4280"}).status_code, 403)
            self.assertEqual(client.get("/api/projects", headers={"Origin": "null"}).status_code, 403)
            self.assertEqual(client.get("/api/projects", headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
            self.assertEqual(client.get("/api/projects", headers={"Host": "evil.invalid"}).status_code, 400)
            picker.assert_not_called()
            good = client.post(path, json={}, headers=ui | {"Host": "127.0.0.1:4280"})
            self.assertEqual(good.status_code, 202, good.text)
            self.assertTrue(good.json()["canceled"])
            self.assertEqual(client.get("/api/projects").status_code, 200)

    def test_picker_selection_and_batched_processing_are_separate_from_ingestion(self):
        file = self.video("held.mp4", "red")
        backend = Engine(replace(self.settings, auto_index=False), encoder=Encoder())
        with patch("backend.app.Engine", return_value=backend), self.client(backend) as client:
            route = "/api/projects/library/import"
            with patch("backend.app.select_local_recordings", return_value=[str(file)]) as picker:
                self.assertEqual(client.post(route + "/choose", json={}).status_code, 403)
                picker.assert_not_called()
                selection = client.post(route + "/choose", json={}, headers={"Origin": "http://127.0.0.1"})
            self.assertEqual(selection.json(), {"paths": [str(file)], "canceled": False})
            self.assertEqual(client.get("/api/library").json()["items"], [])
            request = {"paths": selection.json()["paths"], "start_ingestion": False}
            registered = client.post(route, json=request)
            self.assertEqual(registered.status_code, 202, registered.text)
            original = registered.json()["videos"][0]
            duplicate = client.post(route, json=request).json()["videos"][0]
            self.assertEqual(original["id"], duplicate["id"])
            self.assertFalse(original["reused_registration"])
            self.assertTrue(duplicate["reused_registration"])
            response = client.get("/api/processing", params=[
                ("source_id", original["id"]), ("source_id", original["id"]), ("source_id", "missing")])
            self.assertEqual(response.status_code, 200, response.text)
            item, = response.json()["items"]
            self.assertEqual(item["source_id"], original["id"])
            self.assertEqual(item["state"], "paused")
            self.assertFalse(item["readiness"]["ready"])
            self.assertEqual(item["coverage"]["indexed_us"], 0)
            self.assertEqual((item["width"], item["height"], item["size_bytes"]), (160, 90, file.stat().st_size))
            self.assertIsNone(item["thumbnail_id"])
            self.assertFalse(item["has_audio"])
            self.assertNotIn("path", item)

    def test_native_picker_checks_origin_and_preserves_changed_source_history(self):
        first = self.video("Vidéo one.mp4", "red")
        replacement = self.video("new contents.mp4", "blue")
        duplicate = self.root / "copy.mp4"
        shutil.copyfile(first, duplicate)
        backend = Engine(replace(self.settings, auto_index=False), encoder=Encoder())
        with patch("backend.app.Engine", return_value=backend), self.client(backend) as client:
            path = "/api/projects/library/import/local-picker"
            origin = {"Origin": "http://127.0.0.1"}
            options = {"start_ingestion": False}
            with patch("backend.app.select_local_recordings", return_value=[]) as picker:
                self.assertEqual(client.post(path, json=options, headers={"Origin": "http://127.0.0.1:8001"}).status_code, 403)
                self.assertEqual(client.post(path, json=options).status_code, 403)
                picker.assert_not_called()
                self.assertEqual(client.post(path, json=options, headers=origin).json(),
                                 {"videos": [], "errors": [], "canceled": True})
            with patch("backend.app.select_local_recordings", return_value=[str(first), str(duplicate), str(self.root/"missing.mp4")]):
                imported = client.post(path, json=options, headers=origin)
            self.assertEqual(imported.status_code, 202, imported.text)
            result = imported.json()
            self.assertEqual(len(result["errors"]), 1)
            first_id, duplicate_id = [item["id"] for item in result["videos"]]
            self.assertEqual(first_id, duplicate_id)
            source = f"/api/sources/{first_id}"
            client.patch(source, json={"name": "Keep this title"}).raise_for_status()
            client.patch(f"/api/projects/library/videos/{first_id}",
                         json={"recorded_on": "2026-10-15"}).raise_for_status()
            old = backend.store.source(first_id)
            shutil.copyfile(replacement, first)
            conflict = client.post("/api/sources", json={"path": str(first)})
            self.assertEqual((conflict.status_code, conflict.json()["error"]["code"]), (409, "source_changed"))
            batch = client.post("/api/projects/library/import", json={"paths": [str(first)], **options}).json()
            self.assertEqual(batch["errors"][0]["code"], "source_changed")
            self.assertEqual(backend.store.source(first_id), old)
            member, = client.get("/api/projects/library").json()["videos"]
            self.assertEqual((member["id"], member["recorded_on"]), (first_id, "2026-10-15"))

    def test_workspace_and_source_revocation_stop_real_adapter_before_transport(self):
        video = self.video("Consent fixture.mp4", "purple")
        settings = replace(self.settings, auto_index=False, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                           reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION,
                           cloud_enabled=True, cloud_modalities=("context", "frames", "transcripts"), api_key="mock", timeout=5)
        backend = Engine(settings, encoder=Encoder())
        sent = []

        def transport(request):
            sent.append(request)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer":"ok"}'}}]})

        backend.reasoner.close()
        backend.reasoner._client = httpx.Client(transport=httpx.MockTransport(transport))
        with patch("backend.app.Engine", return_value=backend), self.client(backend) as client:
            sid = client.post("/api/sources", json={"path": str(video)}).json()["id"]
            source = backend.store.source(sid)
            base = f"/api/sources/{sid}"
            policy = "/api/system/cloud-consent"
            spec = object_schema(dict(answer=short_text(20)))
            infer = backend.reasoner.infer
            self.assertEqual(client.get(policy).json()["state"], "granted")
            self.assertEqual(client.delete(policy, headers={"Origin": "http://127.0.0.1:9999"}).status_code, 403)
            self.assertEqual(client.delete(base + "/speech-consent").status_code, 204)
            with self.assertRaises(ConfigurationError):
                infer(source, "synthetic", spec, transcript=True)
            self.assertEqual(sent, [])
            self.assertEqual(infer(source, "synthetic", spec), {"answer": "ok"})
            with self.assertRaises(ConfigurationError):
                infer(source | {"fingerprint": "outdated"}, "synthetic", spec)
            self.assertEqual(client.delete(base + "/consent").status_code, 204)
            with self.assertRaises(ConfigurationError):
                infer(source, "synthetic", spec)
            self.assertEqual(len(sent), 1)
            identity = dict(provider="deepseek", endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION)
            client.post(base + "/consent", json=dict(endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL,
                        version=DEEPSEEK_VERSION, modalities=["frames","context"])).raise_for_status()
            from backend.provider_usage import reserve

            def reserve_then_revoke(*args):
                reservation = reserve(*args)
                self.assertEqual(client.delete(policy).status_code, 204)
                return reservation

            with patch("backend.provider_usage.reserve", side_effect=reserve_then_revoke):
                with self.assertRaises(ConfigurationError):
                    infer(source, "synthetic", spec)
            self.assertEqual(len(sent), 1)
            with backend.store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM provider_request").fetchone()[0], 1)
            self.assertEqual(client.put(policy, json=identity | {"modalities": ["context"]}).status_code, 200)
            self.assertEqual(client.get(base + "/privacy").json()["authorized"],
                             {"context": True, "frames": False, "transcripts": False})
            self.assertEqual(client.delete(policy).status_code, 204)
        reopened = Engine(settings, encoder=Encoder())
        with patch("backend.app.Engine", return_value=reopened), self.client(reopened) as client:
            self.assertEqual(client.get("/api/system/cloud-consent").json()["effective_modalities"], [])
            with patch.object(reopened.reasoner._client, "post") as post:
                with self.assertRaises(ConfigurationError):
                    reopened.reasoner.infer(reopened.store.source(sid), "retry", spec)
                with self.assertRaises(ConfigurationError):
                    reopened.reasoner.replay(reopened.store.source(sid), {
                        "messages": [{"role": "user", "content": "synthetic retry"}],
                        "response_format": {"type": "json_object"}, "max_tokens": 20, "temperature": 0,
                    }, {"context"})
                post.assert_not_called()

    def test_saved_shorts_keep_reviewed_cut_fields(self):
        video = self.video("Shorts fixture.mp4", "tan")
        backend = Engine(replace(self.settings, auto_index=False), encoder=Encoder())
        with patch("backend.app.Engine", return_value=backend), self.client(backend) as client:
            sid = client.post("/api/sources", json={"path": str(video)}).json()["id"]
            start, end = 1_000_000, 2_000_000
            ref = {"id": "speech", "kind": "transcript"}
            with backend.store.connect() as db:
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("speech", sid, 1, start, end, "I chose to stay.", "{}"))
            concept = dict(video_id=sid, id="short", kind="transcript", start=start, end=end,
                           evidence=[ref], answer="A decision to stay.", title="The Decision",
                           hook="What changed her mind?", hook_kind="written", why="A clear turning point.",
                           editorial_status="in_cut_semantically_reviewed",
                           recommended_clip=dict(video_id=sid, start=start, end=end, evidence=[ref]))
            base = "/api/projects/library/conversations"
            session = client.post(base, json={"name": "Fixture", "scope": "video", "video_ids": [sid]}).json()["id"]
            with patch("backend.conversational.converse", return_value={
                    "answer": "One reviewed clip.", "findings": [concept], "mode": "deepseek",
                    "outcome": "partial"}):
                response = client.post(f"{base}/{session}/messages", json={"text": "Suggest a Short.", "cloud": False})
            self.assertEqual(response.status_code, 201, response.text)
            turn = client.get(f"{base}/{session}").json()["turns"][0]
            cut, = turn["assistant"]["recommendations"]
            self.assertEqual((cut["description"], cut["hook"], cut["why"], cut["editorial_status"]),
                             (concept["answer"], concept["hook"], concept["why"], concept["editorial_status"]))
            self.assertNotIn("payoff", cut)
            self.assertEqual(turn["contract"]["outcome"], "partial")
            self.assertEqual(turn["contract"]["suggested_cuts"][0]["evidence_ids"], ["speech"])

    def test_registration_readiness_playback_and_idempotent_chat_survive_restart(self):
        first, second = self.video("vidéo red.mp4", "red"), self.video("other clip.mp4", "blue")
        duplicate = self.root / "copy.mp4"
        shutil.copyfile(first, duplicate)
        backend = Engine(self.settings, encoder=Encoder())
        with patch("backend.app.Engine", return_value=backend), self.client(backend) as client:
            rejected = client.post("/api/sources", json={"path": r"\\server\share\clip.mp4"})
            self.assertEqual(rejected.status_code, 422)
            project = client.post("/api/projects", json={"name": "Fixture"}).json()["id"]
            base = f"/api/projects/{project}"
            added = client.post(base + "/import", json={"paths": [str(first), str(second), str(duplicate)],
                                                        "start_ingestion": False})
            self.assertEqual(added.status_code, 202, added.text)
            video, other, same = [row["id"] for row in added.json()["videos"]]
            self.assertEqual(video, same)
            source = f"/api/sources/{video}"
            self.assertEqual(Processing.model_validate(client.get(source + "/processing").json()).state, "paused")
            blocked = client.post(base + "/ask", json={"query": "What happened?"})
            self.assertEqual(blocked.status_code, 409)
            error = ErrorEnvelope.model_validate(blocked.json()).error
            self.assertEqual(error.code, "scope_not_ready")
            self.assertFalse(error.retryable)
            for sid in (video, other):
                self.assertEqual(client.post(f"/api/sources/{sid}/resume").status_code, 202)
                self.wait(lambda: client.get(f"/api/sources/{sid}/processing").json(), lambda x: x["state"] == "ready")
                media = client.get(f"/api/sources/{sid}/media", headers={"Range": "bytes=0-31"})
                self.assertEqual((media.status_code, len(media.content)), (206, 32))
                if sid == video:
                    self.assertTrue(client.get(base + "/readiness", params={"video_id": video}).json()["ready"])
                    self.assertFalse(client.get(base + "/readiness").json()["ready"])
            self.assertTrue(Readiness.model_validate(client.get(base + "/readiness").json()).ready)
            self.assertEqual(client.get("/api/library?limit=1").json()["next_offset"], 1)
            self.assertEqual(client.patch(source, json={"name": "Opening"}).json()["display_name"], "Opening")
            empty = client.get(source + "/transcript").json()
            self.assertEqual((empty["items"], empty["status"]), ([], "silent"))
            convo = client.post(base + "/conversations", json={"name": "New chat", "scope": "video",
                                                               "video_ids": [video]}).json()["id"]
            route = base + "/conversations/" + convo
            packet = {"text": "Did they finish it?", "request_id": "fixture-123"}
            sent = client.post(route + "/messages", json=packet)
            self.assertEqual(sent.status_code, 201, sent.text)
            value = AnswerEnvelope.model_validate(sent.json()).contract
            self.assertEqual((value.outcome, value.source_ids), ("clarification_required", [video]))
            self.assertEqual(client.post(route + "/messages", json=packet).json()["turn"], 1)
            self.assertEqual(client.post(route + "/messages", json=packet | {"text": "Changed"}).status_code, 409)
            running_job = client.get(source + "/processing").json()
            self.assertEqual(running_job["stages"]["visual"]["state"], "ready")
            self.assertEqual(running_job["stages"]["speech"]["state"], "skipped")
            with backend.store.connect() as db:
                db.execute("DELETE FROM ingestion_job WHERE source=?", (video,))
        restarted = Engine(self.settings, encoder=Encoder())
        with patch("backend.app.Engine", return_value=restarted), self.client(restarted) as client:
            complete = client.get(source + "/processing").json()
            self.assertIsNone(complete["job_id"])
            self.assertEqual(complete["state"], "ready")
            self.assertTrue(complete["readiness"]["ready"])
            self.assertGreater(complete["coverage"]["indexed_us"], 0)
            self.assertEqual(client.get("/api/processing", params={"source_id": video}).json()["items"][0]["state"], "ready")
            self.assertEqual(client.get(route).json()["turns"][0]["contract"]["message_id"], 1)
            self.assertEqual(client.delete(route).status_code, 204)
            self.assertEqual(client.get(route).status_code, 404)
            self.assertEqual(client.delete(source).status_code, 422)
            self.assertEqual(client.delete(source + "?remove_index=true").status_code, 204)
            self.assertTrue(first.is_file())
            second.rename(self.root / "moved.mp4")
            failed = client.get(f"/api/sources/{other}/processing").json()
            self.assertEqual(failed["readiness"]["blockers"][0]["stage"], "media")

    def test_transient_provider_retry_reuses_visual_and_semantic_checkpoints(self):
        video = self.video("overview.mp4", "purple")
        settings = replace(self.settings, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                           reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION,
                           cloud_enabled=True, cloud_modalities=("frames", "context"), api_key="test-only",
                           ingest_reasoning=True, timeout=2)
        calls = []
        backend = Engine(settings, encoder=Encoder(), reasoner=OfflineReasoner(settings, Store(settings.database), calls))
        ensure = backend.ensure_overview
        hit = []

        def flaky(source):
            hit.append(source["id"])
            if len(hit) == 1:
                raise TemporaryProviderError("Mock HTTP 503.")
            return ensure(source)

        with (patch("backend.app.Engine", return_value=backend), patch.object(backend, "ensure_overview", side_effect=flaky),
              self.client(backend) as client):
            source = client.post("/api/sources", json={"path": str(video)}).json()["id"]
            path = f"/api/sources/{source}/processing"
            delayed = self.wait(lambda: client.get(path).json(), lambda x: x["state"] == "retry_scheduled")
            self.assertEqual(delayed["retry_count"], 1)
            self.assertIsNotNone(delayed["next_retry_epoch_s"])
            final = self.wait(lambda: client.get(path).json(), lambda x: x["state"] == "ready")
            self.assertEqual(final["coverage"]["observation_count"], 2)
            self.assertEqual(len([call for call in calls if call[0] == "observation"]), 2)

    def test_cloud_transport_budget_and_runtime_owner(self):
        settings = replace(self.settings, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                           reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION,
                           cloud_enabled=True, api_key="test-only", timeout=2, provider_daily_requests=1)
        db = Store(settings.database)
        with workspace_owner(settings.database):
            with self.assertRaises(ConfigurationError):
                with workspace_owner(settings.database):
                    self.fail("A second writer acquired the workspace.")
        adapter = Reasoner(settings, db)
        adapter.close()
        sent = []
        def response(request):
            sent.append(request.url)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer":"ok"}'}}],
                                             "usage": {"prompt_tokens": 16, "completion_tokens": 4}})
        adapter._client = httpx.Client(transport=httpx.MockTransport(response))
        self.addCleanup(adapter.close)
        with patch.object(adapter, "authorize"):
            self.assertEqual(adapter.infer({}, "synthetic", object_schema(dict(answer=short_text(20)))),
                             {"answer": "ok"})
            with self.assertRaises(BudgetExhausted):
                adapter.infer({}, "synthetic", {})
        self.assertEqual(len(sent), 1)
        with db.connect() as sql:
            self.assertEqual(tuple(sql.execute("SELECT status,input_tokens,output_tokens FROM provider_request").fetchone()),
                             ("ok", 16, 4))

    def test_old_schema_preserves_observation_vectors_and_contract_keeps_roles_separate(self):
        with closing(sqlite3.connect(self.settings.database)) as db, db:
            db.executescript("""CREATE TABLE observation(id TEXT PRIMARY KEY,source TEXT,start INT,end INT,body TEXT,model TEXT);
                  CREATE TABLE observation_embedding(observation TEXT,model TEXT,vector BLOB);
                  INSERT INTO observation VALUES ('old',NULL,0,1,'{}','mock');
                  INSERT INTO observation_embedding VALUES ('old','mock',x'010203');""")
            # The legacy observation must have a valid owner when migrating.
            db.execute((ROOT / "backend/schema.sql").read_text(encoding="utf-8").split(";", 1)[0])
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                        video_stream,visual_version,encoder) VALUES ('s','f','fp',1,0,0,20,'[]',0,'v1','mock')""")
            db.execute("UPDATE observation SET source='s'")
        for _ in range(2):
            with Store(self.settings.database).connect() as db:
                self.assertEqual(db.execute("SELECT vector FROM observation_embedding").fetchone()[0], b"\x01\x02\x03")
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
        result = answer_contract({"mode": "deepseek", "outcome": "partial", "findings": [
            {"id": "ok", "video_id": "s", "start": 2, "end": 10, "evidence": [{"id": "frame"}],
             "recommended_clip": {"video_id": "s", "start": 3, "end": 9, "evidence": [{"id": "frame"}]}},
            {"id": "bad", "video_id": "other", "start": 2, "end": 10}]},
            [{"id": "s", "duration": 20, "original_available": True}])
        self.assertEqual((result.outcome, result.evidence[0].role, result.suggested_cuts[0].role),
                         ("partial", "support", "suggested_cut"))
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.suggested_cuts[0].evidence_ids, ["frame"])

    def test_comparison_needs_evidence_from_the_applicable_sources(self):
        question = "Compare the first recording with the second recording."
        self.assertEqual(local_plan(question)[0]["video"], 0)
        one = {"video_id": "a", "evidence": [{"id": "f1"}]}
        two = {"video_id": "b", "evidence": [{"id": "f2"}]}
        self.assertTrue(comparison_missing(question, {"a", "b"}, [one]))
        self.assertFalse(comparison_missing(question, {"a", "b"}, [one, two]))
        self.assertTrue(comparison_missing("Find an example in each recording.", {"a", "b", "c"}, [one, two]))
        self.assertFalse(comparison_missing("Show the first recording.", {"a", "b"}, [one]))


if __name__ == "__main__":
    unittest.main()
