import json
import os
from pathlib import Path
import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import required_models
from backend.app import create_app
from backend.config import Settings
from backend.engine import Engine
from test_ingestion import Encoder


def make_model(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for name in files:
        (path / name).write_text("x", encoding="utf-8")
    return path


def wait(downloads):
    deadline = time.monotonic() + 10
    while downloads.status()["status"] == "downloading" and time.monotonic() < deadline:
        time.sleep(0.02)
    return downloads.status()


class RequiredModelTests(TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cache = self.root / "models" / "clip"
        self.env = patch.dict(os.environ, {"VIDEO_SEMANTIC_MODEL": ""}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = Settings(database=self.root / "models.sqlite3", clip_cache=self.cache)

    def seed_all(self):
        paths = {}
        for name in required_models.REQUIRED:
            spec = required_models.SNAPSHOTS[name]
            paths[name] = make_model(required_models.target_dir(self.settings, spec), spec["files"])
        return paths

    def test_overview_reports_missing_models_and_total_size(self):
        view = required_models.overview(self.settings, required_models.Downloads())
        self.assertFalse(view["installed"])
        self.assertEqual(view["size_bytes"], 696_176_343)
        self.assertEqual(view["download"], {"status": "idle", "error": None})
        self.assertEqual([model["name"] for model in view["models"]], list(required_models.REQUIRED))
        self.assertTrue(all(not model["installed"] for model in view["models"]))
        self.assertEqual({model["repository"] for model in view["models"]},
                         {"Qdrant/clip-ViT-B-32-vision", "Qdrant/clip-ViT-B-32-text",
                          "Qdrant/all-MiniLM-L6-v2-onnx"})

    def test_existing_caches_are_reused_without_download(self):
        paths = self.seed_all()
        downloads = required_models.Downloads()
        with patch("huggingface_hub.snapshot_download") as fetch:
            downloads.start(self.settings)
        fetch.assert_not_called()
        self.assertEqual(downloads.status()["status"], "ready")
        for name in required_models.REQUIRED:
            self.assertEqual(required_models.locate(name, self.settings), paths[name])
        self.assertTrue(required_models.overview(self.settings, downloads)["installed"])

    def test_pinned_revisions_download_to_staging_then_rename(self):
        downloads = required_models.Downloads()
        calls = []

        def fetch(repo_id, revision, local_dir, allow_patterns):
            calls.append((repo_id, revision, tuple(sorted(allow_patterns))))
            spec = next(item for item in required_models.SNAPSHOTS.values()
                        if item["repo"] == repo_id and item["revision"] == revision)
            make_model(Path(local_dir), spec["files"])

        with patch("huggingface_hub.snapshot_download", side_effect=fetch):
            downloads.start(self.settings)
            downloads.start(self.settings)
            status = wait(downloads)
        self.assertEqual(status["status"], "ready", status)
        expected = sorted((spec["repo"], spec["revision"], tuple(sorted(spec["files"])))
                          for spec in required_models.SNAPSHOTS.values())
        self.assertEqual(sorted(calls), expected)
        self.assertTrue(required_models.installed(self.settings))
        for name in required_models.REQUIRED:
            spec = required_models.SNAPSHOTS[name]
            target = required_models.target_dir(self.settings, spec)
            self.assertEqual(required_models.locate(name, self.settings), target)
            self.assertFalse((self.cache / ("." + name + ".partial")).exists())
            self.assertEqual((required_models.repo_dir(self.settings, spec) / "refs" / "main").read_text(), spec["revision"])

    def test_failed_download_keeps_existing_state_and_rejects_incomplete_files(self):
        paths = self.seed_all()
        missing = required_models.SNAPSHOTS["minilm"]
        target = required_models.target_dir(self.settings, missing)
        import shutil

        shutil.rmtree(target)
        downloads = required_models.Downloads()

        def fail(repo_id, revision, local_dir, allow_patterns):
            raise OSError("network unreachable")

        with patch("huggingface_hub.snapshot_download", side_effect=fail):
            downloads.start(self.settings)
            status = wait(downloads)
        self.assertEqual(status["status"], "failed")
        self.assertIn("network unreachable", status["error"])
        self.assertIsNone(required_models.locate("minilm", self.settings))
        self.assertFalse(target.exists())
        for name in ("clip-vision", "clip-text"):
            self.assertEqual(required_models.locate(name, self.settings), paths[name])
        self.assertFalse(required_models.installed(self.settings))

        incomplete = required_models.Downloads()

        def partial(repo_id, revision, local_dir, allow_patterns):
            make_model(Path(local_dir), ["config.json"])

        with patch("huggingface_hub.snapshot_download", side_effect=partial):
            incomplete.start(self.settings)
            status = wait(incomplete)
        self.assertEqual(status["status"], "failed")
        self.assertIn("required model files", status["error"])
        self.assertIsNone(required_models.locate("minilm", self.settings))

    def test_failed_bundle_does_not_partially_install_new_models(self):
        downloads = required_models.Downloads()
        calls = []

        def fail_second(repo_id, revision, local_dir, allow_patterns):
            calls.append(repo_id)
            spec = next(item for item in required_models.SNAPSHOTS.values() if item["repo"] == repo_id)
            make_model(Path(local_dir), spec["files"])
            if len(calls) == 2:
                raise OSError("second snapshot failed")

        with patch("huggingface_hub.snapshot_download", side_effect=fail_second):
            downloads.start(self.settings)
            status = wait(downloads)
        self.assertEqual(status["status"], "failed")
        self.assertIn("second snapshot failed", status["error"])
        self.assertFalse(required_models.installed(self.settings))
        for name in required_models.REQUIRED:
            spec = required_models.SNAPSHOTS[name]
            self.assertIsNone(required_models.locate(name, self.settings))
            self.assertFalse(required_models.target_dir(self.settings, spec).exists())
            self.assertFalse((self.cache / ("." + name + ".partial")).exists())

    def test_downloading_status_is_indeterminate(self):
        downloads = required_models.Downloads()
        downloads.jobs["required"] = dict(status="downloading", error=None)
        view = required_models.overview(self.settings, downloads)
        self.assertEqual(view["download"], {"status": "downloading", "error": None})

    def test_required_models_endpoints_and_diagnostics(self):
        settings = Settings(database=self.root / "endpoints.sqlite3", clip_cache=self.cache, auto_index=False)
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        with patch("backend.app.Engine", return_value=engine), \
                TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            view = client.get("/api/system/setup/required-models")
            self.assertEqual(view.status_code, 200)
            self.assertFalse(view.json()["installed"])
            self.assertEqual(client.get("/api/system/setup/models").json()["size_bytes"], 696_176_343)
            diagnostics = client.get("/api/system/setup/diagnostics").json()
            self.assertFalse(diagnostics["models"]["required_models_installed"])
            rejected = client.post("/api/system/setup/required-models/download", json={})
            self.assertEqual(rejected.status_code, 403)
            with patch.object(required_models.DOWNLOADS, "start") as start:
                started = client.post("/api/system/setup/required-models/download", json={},
                                      headers={"Origin": "http://127.0.0.1"})
                self.assertEqual(started.status_code, 202, started.text)
                start.assert_called_once()
                alias = client.post("/api/system/setup/models/download", json={},
                                    headers={"Origin": "http://127.0.0.1"})
                self.assertEqual(alias.status_code, 202, alias.text)
        self.assertTrue((self.root / "endpoints.sqlite3").exists())
