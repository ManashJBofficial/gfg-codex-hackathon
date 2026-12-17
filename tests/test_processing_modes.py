from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import subprocess
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, US
from backend.context import observation_starts, observation_total
from backend.engine import Engine
from backend.store import Store
from test_ingestion import Encoder, OfflineReasoner

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class ProcessingModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=DATA_ROOT, prefix="processing-modes-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.video = cls.root / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin",
                        "-f", "lavfi", "-i", "color=red:size=160x90:rate=10:d=2",
                        "-f", "lavfi", "-i", "color=blue:size=160x90:rate=10:d=2",
                        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                        "-threads", "1", "-c:v", "libx264", "-an", str(cls.video)], check=True, timeout=12)

    def setUp(self):
        self.calls = []
        self.settings = Settings(database=self.root / (self.id().rsplit(".", 1)[-1] + ".sqlite3"),
                                 observation_seconds=2, chunk_seconds=2, provider="deepseek", cloud_enabled=True,
                                 reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                                 reasoner_version=DEEPSEEK_VERSION, api_key="offline-fixture", timeout=2,
                                 decode_backend="cpu", ingest_reasoning=False)
        self.engine = Engine(self.settings, encoder=Encoder(),
                             reasoner=OfflineReasoner(self.settings, Store(self.settings.database), self.calls))
        patcher = patch("backend.app.Engine", return_value=self.engine)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(self.settings), base_url="http://127.0.0.1")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.project = self.client.post("/api/projects", json={"name": "Modes"}).json()["id"]

    def grant(self, modalities=("context", "frames", "transcripts")):
        self.engine.store.set_workspace_cloud_consent(self.engine.settings, list(modalities))

    def wait(self, predicate, seconds=10):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            value = self.client.get(f"/api/sources/{self.source}/processing").json()
            if predicate(value):
                return value
            sleep(.05)
        self.fail(f"Timed out. Last state: {value}")

    def import_video(self, processing="local"):
        response = self.client.post(f"/api/projects/{self.project}/import",
                                    json={"paths": [str(self.video)], "processing": processing})
        self.assertEqual(response.status_code, 202, response.text)
        self.source = response.json()["videos"][0]["id"]
        return response

    def observation_calls(self):
        return [entry for entry in self.calls if entry[0] == "observation"]

    def test_local_processing_never_contacts_the_provider(self):
        self.grant()
        self.import_video("local")
        done = self.wait(lambda job: job["state"] == "ready")
        self.assertTrue(done["readiness"]["ready"])
        self.assertEqual(done["intelligence"]["state"], "off")
        self.assertEqual(done["intelligence"]["level"], "local")
        self.assertEqual(done["stages"]["semantic"]["state"], "disabled")
        self.assertEqual(self.calls, [])

    def test_enhanced_import_requires_a_verified_provider_and_sharing_permission(self):
        response = self.client.post(f"/api/projects/{self.project}/import",
                                    json={"paths": [str(self.video)], "processing": "enhanced"})
        self.assertEqual(response.status_code, 503, response.text)
        status = self.client.get("/api/system/enhancement").json()
        self.assertTrue(status["available"])
        self.assertFalse(status["authorized"])
        self.assertEqual(set(status["missing"]), {"context", "frames", "transcripts"})
        self.assertEqual(self.calls, [])

    def test_upgrade_reuses_local_index_and_adds_only_semantic_knowledge(self):
        self.grant()
        self.import_video("local")
        self.wait(lambda job: job["state"] == "ready")
        encoded = self.engine.encoder.encoded
        frames = self.engine.store.view(self.source)["coverage"]
        with patch("backend.ingestion.audio_pass", side_effect=AssertionError("Repeated audio work")):
            response = self.client.post(f"/api/sources/{self.source}/enhance")
            self.assertEqual(response.status_code, 202, response.text)
            done = self.wait(lambda job: job["intelligence"].get("state") == "ready")
        self.assertEqual(done["intelligence"]["level"], "enhanced")
        self.assertTrue(done["readiness"]["ready"])
        self.assertEqual(self.engine.encoder.encoded, encoded)
        after = self.engine.store.view(self.source)["coverage"]
        self.assertEqual(after["indexed_us"], frames["indexed_us"])
        self.assertEqual(len(self.observation_calls()), 2)
        again = self.client.post(f"/api/projects/{self.project}/enhance", json={"video_ids": [self.source]})
        self.assertEqual(again.json()["requested"], 0)
        sleep(.3)
        self.assertEqual(len(self.observation_calls()), 2)

    def test_enhanced_import_finishes_local_first_then_builds_intelligence(self):
        self.grant()
        self.import_video("enhanced")
        done = self.wait(lambda job: job["intelligence"].get("state") == "ready")
        self.assertTrue(done["readiness"]["ready"])
        self.assertEqual(done["coverage"]["observation_count"], 2)
        self.assertTrue(done["intelligence"]["overview"])
        with self.engine.store.connect() as db:
            self.assertEqual(db.execute("SELECT enhanced FROM ingestion_job WHERE source=?", (self.source,)).fetchone()[0], 1)
        self.assertEqual(self.engine.encoder.encoded, 2)

    def test_revoked_sharing_stops_enhancement_without_provider_requests(self):
        self.grant()
        self.import_video("local")
        self.wait(lambda job: job["state"] == "ready")
        self.client.post(f"/api/projects/{self.project}/enhance", json={})
        self.grant(())
        self.engine.ingestion.request(self.source, resume=True)
        blocked = self.wait(lambda job: job["intelligence"].get("state") in {"blocked", "ready"})
        if blocked["intelligence"]["state"] == "blocked":
            self.assertEqual(self.observation_calls(), [])
            self.assertTrue(blocked["readiness"]["ready"], blocked["readiness"])
        response = self.client.post(f"/api/sources/{self.source}/enhance")
        self.assertEqual(response.status_code, 503, response.text)

    def test_failed_enhancement_keeps_local_search_and_chat_ready(self):
        self.grant()
        self.import_video("local")
        self.wait(lambda job: job["state"] == "ready")
        self.engine.reasoner.fail_second = True
        self.client.post(f"/api/sources/{self.source}/enhance")
        failed = self.wait(lambda job: job["intelligence"].get("state") == "failed")
        self.assertTrue(failed["readiness"]["ready"], failed["readiness"])
        self.assertEqual(failed["intelligence"]["observations"], 1)
        self.engine.reasoner.fail_second = False
        self.client.post(f"/api/sources/{self.source}/enhance")
        done = self.wait(lambda job: job["intelligence"].get("state") == "ready")
        self.assertEqual(len([t for t in self.observation_calls() if t[1] < 2 * US]), 1)
        self.assertTrue(done["readiness"]["ready"])

    def test_overview_retries_once_after_a_contract_failure(self):
        from backend.reasoner import InvalidModelOutput

        self.grant()
        self.import_video("local")
        self.wait(lambda job: job["state"] == "ready")
        original = self.engine.reasoner.infer
        attempts = []

        def flaky(source, prompt, schema, images=(), transcript=False, **options):
            if options.get("kind") == "structured_overview":
                attempts.append(prompt)
                raise InvalidModelOutput("Model output failed the structured evidence contract at response.notable.")
            if options.get("kind") == "structured_overview_retry":
                options = options | {"kind": "structured_overview"}
            return original(source, prompt, schema, images, transcript, **options)

        with patch.object(self.engine.reasoner, "infer", side_effect=flaky):
            self.client.post(f"/api/sources/{self.source}/enhance")
            done = self.wait(lambda job: job["intelligence"].get("state") == "ready")
        self.assertEqual(len(attempts), 1)
        self.assertTrue(done["intelligence"]["overview"])

    def test_bulk_enhancement_skips_ready_recordings_and_reports_count(self):
        self.grant()
        self.import_video("local")
        self.wait(lambda job: job["state"] == "ready")
        first = self.client.post(f"/api/projects/{self.project}/enhance", json={})
        self.assertEqual(first.json()["requested"], 1)
        self.wait(lambda job: job["intelligence"].get("state") == "ready")
        second = self.client.post(f"/api/projects/{self.project}/enhance", json={})
        self.assertEqual(second.json()["requested"], 0)



class ObservationWindowTests(unittest.TestCase):
    def test_sub_second_tail_does_not_create_an_empty_window(self):
        step = 30 * US
        self.assertEqual(observation_total(90 * US + 30_000, step), 3)
        self.assertEqual(list(observation_starts(90 * US + 30_000, step)), [0, step, 2 * step])
        self.assertEqual(observation_total(90 * US + 2 * US, step), 4)
        self.assertEqual(observation_total(20 * US, step), 1)

if __name__ == "__main__":
    unittest.main()
