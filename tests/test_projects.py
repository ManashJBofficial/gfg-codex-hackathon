import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings, US
from backend.engine import Engine
from backend.projects import Projects
from backend.store import Store, add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=DATA_ROOT, prefix="projects-test-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.originals = {}
        for color in ("red", "blue", "green"):
            path = cls.root / f"{color}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                            f"color={color}:size=160x90:rate=10:d=3", "-c:v", "libx264",
                            "-threads", "1", "-an", str(path)], check=True, timeout=12)
            cls.originals[color] = path

    def settings(self, name):
        return Settings(database=self.root / (name + ".sqlite3"), observation_seconds=2, chunk_seconds=2,
                        provider="deepseek", cloud_enabled=True, reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                        reasoner_version=DEEPSEEK_VERSION, api_key="offline-project-fixture", timeout=2)

    def wait(self, client, source):
        deadline = monotonic() + 8
        while monotonic() < deadline:
            row = client.get("/api/sources/" + source).json()
            if row["status"] == "complete" and row["audio_status"] == "silent":
                return row
            sleep(.04)
        self.fail("Synthetic source did not finish local ingestion.")

    def seed(self, store, source, title, *, speech=False):
        with store.connect() as db:
            frame = db.execute("SELECT id,time FROM frame WHERE source=? ORDER BY time LIMIT 1", (source,)).fetchone()
            db.execute("UPDATE source SET context_version='fixture' WHERE id=?", (source,))
            start = 0 if not speech else 1 * US
            if speech:
                ref = "speech-" + source
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           (ref, source, 1, start, start + US, title, "{}"))
                add_text(db, "transcript", source, ref, start, start + US, title)
            else:
                ref = "window-" + source
                evidence = dict(id=frame["id"], kind="frame", time=frame["time"],
                                image_url=f"/api/evidence/{frame['id']}")
                body = dict(environment="Studio", visible_entities=["stage lights"], activities=[title],
                            events=[title], state_changes=[], progression=title, evidence=[evidence], uncertainty="")
                db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                           (ref, source, start, start + 2 * US, json.dumps(body), "fixture", "fixture"))
                add_text(db, "observation", source, ref, start, start + 2 * US, title)

    def create(self, client, name):
        response = client.post("/api/projects", json=dict(name=name, automatic_reasoning=False))
        self.assertEqual(response.status_code, 201, response.text)
        return "/api/projects/" + response.json()["id"]

    def import_paths(self, client, project, *paths, **options):
        response = client.post(project + "/import", json=dict(paths=list(map(str, paths)), **options))
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["errors"], [])
        return [video["id"] for video in response.json()["videos"]]

    def test_real_project_routes_reuse_isolate_and_preserve_sources(self):
        settings = self.settings("scoped")
        engine = Engine(settings, encoder=Encoder())
        with (patch("backend.app.Engine", return_value=engine),
              patch.object(engine.reasoner, "infer", side_effect=AssertionError("Project queries must stay local.")),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            a = self.create(client, "Studio sessions")
            b = self.create(client, "Field sessions")
            red, blue = self.import_paths(client, a, self.originals["red"], self.originals["blue"])
            green, = self.import_paths(client, b, self.originals["green"])
            for source in (red, blue, green):
                self.wait(client, source)
            self.seed(engine.store, red, "The stage lights change to red.")
            self.seed(engine.store, blue, "The stage lights change to blue.")
            self.seed(engine.store, blue, "The presenter mentions the microphone.", speech=True)
            self.seed(engine.store, green, "The stage lights change to green.")
            self.assertEqual(client.patch(a, json={"name": "Studio series", "description": "Recorded episodes"}).json()["name"],
                             "Studio series")
            self.assertEqual(client.patch(a + "/videos/" + blue, json={"recorded_on": "2025-04-05"}).status_code, 200)
            self.assertEqual(client.put(a + "/order", json={"video_ids": [blue, red]}).status_code, 204)
            details = client.get(a).json()
            self.assertEqual([item["id"] for item in details["videos"]], [blue, red])
            self.assertEqual(details["videos"][0]["recorded_on"], "2025-04-05")
            self.assertEqual(details["visual_complete"], 2)

            query = "Where did the stage lights change?"
            response = client.post(a + "/query", json={"query": query})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual({item["video_id"] for item in result["findings"]}, {red, blue})
            for item in result["findings"]:
                self.assertEqual(item["coverage"]["indexed_us"], 3 * US)
                self.assertTrue(item["evidence"])
                uri = item["coverage"]["playback"]
                payload = client.get(uri, headers={"Range": "bytes=0-63"})
                self.assertEqual(payload.status_code, 206)
                original = self.originals[item["coverage"]["filename"].split(".")[0]].read_bytes()
                self.assertEqual(payload.content, original[:64])
                self.assertEqual(client.get(uri).content, original)
                self.assertEqual(client.get(item["evidence"][0]["image_url"]).status_code, 200)
            self.assertEqual({row["video_id"] for row in client.post(b + "/query", json={"query": query}).json()["findings"]}, {green})
            self.assertEqual(client.post(a + "/query", json=dict(query=query, scope="selected", video_ids=[red, green])).status_code, 404)
            subset = client.post(a + "/query", json=dict(query=query, scope="selected", video_ids=[blue])).json()
            self.assertEqual({row["video_id"] for row in subset["findings"]}, {blue})
            self.assertEqual(len(subset["coverage"]), 1)
            focused = client.post(a + "/query", json=dict(query=query, scope="video", video_ids=[red])).json()
            self.assertEqual({row["video_id"] for row in focused["findings"]}, {red})
            self.assertEqual(client.post("/api/sources/" + red + "/query", json={"query": query}).json()["verdict"], "indexed")
            speech_query = {"query": "Where did the presenter mention the microphone?"}
            spoken = client.post(a + "/query", json=speech_query).json()
            self.assertTrue(any(row["kind"] == "transcript" and row["video_id"] == blue for row in spoken["findings"]))
            filtered = client.post(a + "/query", json=speech_query | {"include_transcripts": False}).json()
            self.assertFalse(any(row["kind"] == "transcript" for row in filtered["findings"]))
            for color, video_id in (("red", red), ("blue", blue)):
                engine.store.save_overview(video_id, "fixture", dict(
                    overview=f"The lights change to {color}.",
                    chapters=[dict(highlights=[], observations=[dict(id="window-" + video_id, start=0, end=2*US)])],
                ))
            comparison = client.post(a + "/query", json={"query": "Compare these recordings."}).json()
            self.assertEqual({item["video_id"] for item in comparison["findings"]}, {red, blue})
            self.assertTrue(all(item["citations"] for item in comparison["findings"]))

            consent = dict(endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION)
            self.assertEqual(client.post("/api/sources/" + red + "/consent",
                                         json=consent | {"modalities": ["frames", "context"]}).status_code, 202)
            self.assertEqual(client.post("/api/sources/" + red + "/speech-consent", json=consent).status_code, 204)
            engine.reasoner.authorize(engine.store.source(red), {"frames", "context", "transcripts"})
            with self.assertRaises(ConfigurationError):
                engine.reasoner.authorize(engine.store.source(blue), {"frames", "context", "transcripts"})

            count = engine.encoder.encoded
            duplicate = self.root / "red-copy.mp4"
            duplicate.write_bytes(self.originals["red"].read_bytes())
            self.assertEqual(self.import_paths(client, b, duplicate), [red])
            self.assertEqual(engine.encoder.encoded, count)
            self.assertEqual(client.delete(a + "/videos/" + red).status_code, 204)
            self.assertEqual([item["id"] for item in client.get(a).json()["videos"]], [blue])
            self.assertIn(red, [item["id"] for item in client.get(b).json()["videos"]])
            self.assertEqual(client.delete(a).status_code, 204)
            self.assertEqual(client.get("/api/sources/" + blue).status_code, 200)
            self.assertTrue(self.originals["blue"].is_file())

        restarted = Engine(settings, encoder=Encoder())
        with (patch("backend.app.Engine", return_value=restarted),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            self.assertEqual(client.get(a).status_code, 404)
            self.assertEqual({item["id"] for item in client.get(b).json()["videos"]}, {red, green})
            self.assertEqual(restarted.encoder.encoded, 0)

    def test_staged_import_recovery_and_relocated_original(self):
        settings = self.settings("hold")
        engine = Engine(settings, encoder=Encoder())
        original = self.root / "original.mp4"
        original.write_bytes(self.originals["red"].read_bytes())
        relocated = self.root / "relocated.mp4"
        with (patch("backend.app.Engine", return_value=engine),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            a = self.create(client, "Staged media")
            source, = self.import_paths(client, a, original, start_ingestion=False)
            info = client.get("/api/sources/" + source).json()
            self.assertEqual(info["ingestion"]["state"], "paused")
            self.assertEqual(info["coverage"]["indexed_us"], 0)

        restarted = Engine(settings, encoder=Encoder())
        with (patch("backend.app.Engine", return_value=restarted),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            self.assertEqual(client.get("/api/sources/" + source).json()["ingestion"]["state"], "paused")
            self.assertEqual(client.post(a + "/videos/" + source + "/resume").status_code, 202)
            self.wait(client, source)
            original.rename(relocated)
            self.assertFalse(client.get("/api/sources/" + source).json()["original_available"])
            self.assertEqual(self.import_paths(client, a, relocated), [source])
            self.assertTrue(client.get("/api/sources/" + source).json()["original_available"])
            original.write_bytes(self.originals["blue"].read_bytes())
            replacement, = self.import_paths(client, a, original, start_ingestion=False)
            self.assertNotEqual(replacement, source)
            self.assertEqual(client.get("/api/sources/" + source).json()["path"], str(relocated))
            self.assertEqual(restarted.encoder.encoded, 1)

    def test_legacy_backfill_runs_once_and_preserves_knowledge(self):
        settings = self.settings("migration")
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        registered = engine.register(self.originals["blue"])
        source = registered["id"]
        deadline = monotonic() + 8
        while engine.ingestion.active or engine.ingestion.state(source)["state"] == "queued":
            if monotonic() >= deadline:
                self.fail("Legacy fixture import did not settle.")
            sleep(.04)
        self.seed(engine.store, source, "Existing indexed observation.")
        engine.close()
        with engine.store.connect() as db:
            db.execute("DROP TABLE project_video")
            db.execute("DROP TABLE project")
            db.execute("DROP TABLE dashboard_migration")
        migrated = Store(settings.database)
        projects = Projects(migrated)
        self.assertEqual([row["source"] for row in projects.members("library")], [source])
        self.assertEqual(migrated.observations(source)[0]["body"]["progression"], "Existing indexed observation.")
        projects.remove("library", source)
        self.assertEqual(Projects(Store(settings.database)).members("library"), [])
