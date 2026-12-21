import json
import os
from hashlib import sha256
from pathlib import Path
import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import required_models, semantic
from backend.app import create_app
from backend.config import Settings
from backend.encoder import ClipEncoder
from backend.engine import Engine
from backend.paths import semantic_model
from test_ingestion import Encoder


def make_model(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for name in files:
        (path / name).write_text("{}" if name.endswith(".json") else "x", encoding="utf-8")
    return path


def mock_model_hashes():
    return patch.dict(required_models.SNAPSHOTS, {
        name: dict(spec, sha256=sha256(b"x").hexdigest())
        for name, spec in required_models.SNAPSHOTS.items()
    })


def wait(downloads):
    deadline = time.monotonic() + 10
    while downloads.status()["status"] == "downloading" and time.monotonic() < deadline:
        time.sleep(0.02)
    return downloads.status()


class RequiredModelTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "models" / "clip"
        self.env = patch.dict(os.environ, {"VIDEO_SEMANTIC_MODEL": "", "VIDEO_CLIP_CACHE": str(self.cache)}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.enterContext(mock_model_hashes())
        self.addCleanup(semantic._load_encoder.cache_clear)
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

    def fetch_model(self, repo_id, revision, local_dir, allow_patterns, **kwargs):
        spec = next(spec for spec in required_models.SNAPSHOTS.values() if spec["repo"] == repo_id)
        self.assertEqual(revision, spec["revision"])
        make_model(Path(local_dir), spec["files"])

    def test_semantic_encoder_loads_after_onboarding_and_follows_override(self):
        with patch("src.retrieval.Encoder", side_effect=lambda path: object()) as load:
            self.assertIsNone(semantic.encoder())
            downloads = required_models.Downloads()
            with patch("huggingface_hub.snapshot_download", side_effect=self.fetch_model):
                downloads.start(self.settings)
                self.assertEqual(wait(downloads)["status"], "ready")
            first = semantic.encoder()
            self.assertIsNotNone(first)
            self.assertIs(semantic.encoder(), first)
            load.assert_called_once_with(semantic_model())

            override = make_model(self.root / "custom", ("model.onnx", "tokenizer.json"))
            with patch.dict(os.environ, {"VIDEO_SEMANTIC_MODEL": str(override)}):
                self.assertEqual(required_models.locate("minilm", self.settings), override)
                second = semantic.encoder()
                self.assertIsNot(first, second)
                self.assertIs(semantic.encoder(), second)
                load.assert_called_with(override)
                (override / "model.onnx").write_bytes(b"replacement")
                self.assertIsNot(semantic.encoder(), second)
            self.assertIsNotNone(semantic.encoder())
            load.assert_called_with(semantic_model())

    def test_minilm_uses_only_runtime_path(self):
        spec = required_models.SNAPSHOTS["minilm"]
        repo = required_models.repo_dir(self.settings, spec)
        alternate = make_model(repo / "snapshots" / "alternate", spec["files"])
        ref = repo / "refs" / "main"
        ref.parent.mkdir()
        ref.write_text("alternate")
        self.assertIsNone(required_models.locate("minilm", self.settings))
        self.assertIsNone(semantic.encoder())
        pinned = make_model(required_models.target_dir(self.settings, spec), spec["files"])
        self.assertEqual(required_models.locate("minilm", self.settings), pinned)
        with patch.dict(os.environ, {"VIDEO_SEMANTIC_MODEL": str(alternate)}):
            self.assertEqual(required_models.locate("minilm", self.settings), alternate)
        with patch.dict(os.environ, {"VIDEO_SEMANTIC_MODEL": str(self.root / "missing")}):
            self.assertIsNone(required_models.locate("minilm", self.settings))
            self.assertIsNone(semantic.encoder())

    def test_clip_readiness_and_encoder_resolve_same_snapshot(self):
        spec = required_models.SNAPSHOTS["clip-vision"]
        repo = required_models.repo_dir(self.settings, spec)
        alternate = make_model(repo / "snapshots" / "alternate", spec["files"])
        other = make_model(repo / "snapshots" / "other", spec["files"])
        encoder = ClipEncoder(self.cache)
        self.assertIsNone(required_models.locate("clip-vision", self.settings))
        with self.assertRaises(RuntimeError):
            encoder.snapshot(spec["repo"])
        pinned = make_model(required_models.target_dir(self.settings, spec), spec["files"])
        self.assertEqual(required_models.locate("clip-vision", self.settings), pinned)
        self.assertEqual(encoder.snapshot(spec["repo"]), pinned)
        ref = repo / "refs" / "main"
        ref.parent.mkdir()
        ref.write_text("alternate")
        self.assertEqual(required_models.locate("clip-vision", self.settings), alternate)
        self.assertEqual(encoder.snapshot(spec["repo"]), alternate)
        (alternate / "config.json").unlink()
        self.assertEqual(required_models.locate("clip-vision", self.settings), pinned)
        self.assertEqual(encoder.snapshot(spec["repo"]), pinned)
        self.assertTrue(other.is_dir())

    def test_retry_repairs_incomplete_and_corrupt_targets_preserves_old_data(self):
        paths = self.seed_all()
        (paths["clip-vision"] / "config.json").unlink()
        (paths["clip-vision"] / "user-note.txt").write_text("keep")
        # A same-size change must also fail the pinned weight checksum.
        (paths["minilm"] / "model.onnx").write_bytes(b"y")
        self.assertFalse(required_models.installed(self.settings))
        downloads = required_models.Downloads()
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch_model) as fetch:
            downloads.start(self.settings)
            self.assertEqual(wait(downloads)["status"], "ready")
            self.assertEqual(fetch.call_count, 2)
        self.assertTrue(required_models.installed(self.settings))
        self.assertEqual((paths["minilm"] / "model.onnx").read_bytes(), b"x")
        self.assertEqual([file.read_text() for file in self.cache.glob(".required-models-*/previous/clip-vision/user-note.txt")], ["keep"])
        self.assertEqual([file.read_bytes() for file in self.cache.glob(".required-models-*/previous/minilm/model.onnx")], [b"y"])

    def test_placement_failure_rolls_back_incomplete_target_and_ref(self):
        spec = required_models.SNAPSHOTS["clip-vision"]
        target = make_model(required_models.target_dir(self.settings, spec), ("config.json",))
        ref = required_models.repo_dir(self.settings, spec) / "refs" / "main"
        ref.parent.mkdir()
        ref.write_text("previous-revision")
        write_text = Path.write_text

        def fail_second(path, *args, **kwargs):
            if path.name == "clip-text.ref":
                raise OSError("reference update failed")
            return write_text(path, *args, **kwargs)

        downloads = required_models.Downloads()
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch_model), \
                patch.object(Path, "write_text", fail_second):
            downloads.start(self.settings)
            self.assertEqual(wait(downloads)["status"], "failed")
        self.assertEqual(list(target.iterdir()), [target / "config.json"])
        self.assertEqual(ref.read_text(), "previous-revision")
        for name in ("clip-text", "minilm"):
            self.assertFalse(required_models.target_dir(self.settings, required_models.SNAPSHOTS[name]).exists())
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch_model):
            downloads.start(self.settings)
            self.assertEqual(wait(downloads)["status"], "ready")

    def test_two_downloaders_sharing_cache_install_only_once(self):
        first, second = required_models.Downloads(), required_models.Downloads()
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch_model) as fetch:
            first.start(self.settings)
            second.start(self.settings)
            self.assertEqual(wait(first)["status"], "ready")
            self.assertEqual(wait(second)["status"], "ready")
            self.assertEqual(fetch.call_count, len(required_models.REQUIRED))

    def test_pinned_revisions_download_to_staging_then_rename(self):
        downloads = required_models.Downloads()
        calls = []

        def fetch(repo_id, revision, local_dir, allow_patterns, **kwargs):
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

        def fail(repo_id, revision, local_dir, allow_patterns, **kwargs):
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

        def partial(repo_id, revision, local_dir, allow_patterns, **kwargs):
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

        def fail_second(repo_id, revision, local_dir, allow_patterns, **kwargs):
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
