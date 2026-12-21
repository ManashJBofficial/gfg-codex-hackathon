import contextlib
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import recommended_models, required_models, speech_models
from backend.app import create_app
from backend.config import Settings
from backend.engine import Engine
from test_ingestion import Encoder
from test_required_models import mock_model_hashes
from test_speech_models import mock_speech_hashes


def make_model(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for name in files:
        (path / name).write_text("{}" if name.endswith(".json") else "x", encoding="utf-8")
    return path


def wait_all(required_downloads, speech_downloads, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        required = required_downloads.status().get("status")
        speech = speech_downloads.status("large-v3-turbo").get("status")
        if required != "downloading" and speech != "downloading":
            return required, speech
        time.sleep(0.02)
    raise AssertionError("downloads did not finish")


class RecommendedModelTests(TestCase):
    def setUp(self):
        self.enterContext(mock_model_hashes())
        self.enterContext(mock_speech_hashes())
        self.root = Path(tempfile.mkdtemp())
        self.env = patch.dict(os.environ, {
            "VIDEO_MODEL_DIR": str(self.root / "models"),
            "VIDEO_SEMANTIC_MODEL": "",
            "HF_HUB_CACHE": str(self.root / "hub"),
        }, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.preferences = self.root / "settings" / "transcription.json"
        self.settings = Settings(database=self.root / "w.sqlite3", clip_cache=self.root / "models" / "clip",
                                 speech_preferences=self.preferences)

    def fetch(self, calls, fail_repo=None):
        required_specs = {spec["repo"]: spec for spec in required_models.SNAPSHOTS.values()}
        speech_specs = {spec["repo"]: spec for spec in speech_models.CATALOG.values()}

        def download(repo_id, revision, local_dir=None, cache_dir=None, allow_patterns=None, **kwargs):
            calls.append(dict(repo_id=repo_id, revision=revision, local_dir=local_dir,
                              cache_dir=cache_dir, allow_patterns=tuple(allow_patterns or ())))
            if repo_id == fail_repo:
                raise OSError("Turbo network unavailable")
            spec = required_specs.get(repo_id) or speech_specs.get(repo_id)
            assert spec is not None, repo_id
            assert revision == spec["revision"]
            make_model(Path(local_dir), spec["files"])
        return download

    def seed_small(self, in_models=True):
        files = speech_models.CATALOG["small"]["files"]
        if in_models:
            return make_model(self.root / "models" / "whisper" / "small", files)
        return make_model(self.root / "hub" / "models--Systran--faster-whisper-small" / "snapshots"
                          / speech_models.CATALOG["small"]["revision"], files)

    def test_recommended_download_installs_and_selects_turbo(self):
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        before = recommended_models.overview(self.settings, required_downloads, speech_downloads)
        self.assertEqual(before["transcription"]["preselected"], "large-v3-turbo")
        self.assertTrue(before["select_turbo"])
        self.assertEqual(before["transcription"]["active"]["source"], "none")
        calls = []
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch(calls)):
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "ready"))
        self.assertEqual(len(calls), 4)
        self.assertEqual({call["repo_id"] for call in calls},
                         {spec["repo"] for spec in required_models.SNAPSHOTS.values()}
                         | {speech_models.CATALOG["large-v3-turbo"]["repo"]})
        self.assertTrue(required_models.installed(self.settings))
        self.assertEqual(speech_models.locate("large-v3-turbo", self.settings),
                         speech_models.download_dir("large-v3-turbo"))
        self.assertEqual(speech_models.read_preference(self.settings), "large-v3-turbo")
        active = speech_models.active(self.settings)
        self.assertEqual((active["name"], active["source"], active["installed"]),
                         ("large-v3-turbo", "selected", True))
        after = recommended_models.overview(self.settings, required_downloads, speech_downloads)
        self.assertFalse(after["select_turbo"])
        self.assertIsNone(after["transcription"]["preselected"])
        turbo = next(item for item in after["transcription"]["models"] if item["name"] == "large-v3-turbo")
        small = next(item for item in after["transcription"]["models"] if item["name"] == "small")
        self.assertEqual((turbo["installed"], turbo["active"], turbo["recommended"]), (True, True, True))
        self.assertEqual((small["installed"], small["active"], small["recommended"]), (False, False, False))

    def test_existing_saved_preference_stays_unchanged(self):
        small = self.seed_small()
        speech_models.write_preference(self.settings, "small")
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        calls = []
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch(calls)):
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "ready"))
        self.assertEqual(speech_models.read_preference(self.settings), "small")
        active = speech_models.active(self.settings)
        self.assertEqual((active["name"], active["source"], active["path"]), ("small", "selected", small))
        self.assertIsNotNone(speech_models.locate("large-v3-turbo", self.settings))
        self.assertFalse(recommended_models.overview(self.settings, required_downloads, speech_downloads)["select_turbo"])

    def test_existing_launcher_small_stays_active(self):
        small = self.seed_small(in_models=False)
        settings = Settings(database=self.root / "launcher.sqlite3", clip_cache=self.root / "models" / "clip",
                            whisper=small, speech_preferences=self.preferences)
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        calls = []
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch(calls)):
            recommended_models.start(settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "ready"))
        self.assertIsNone(speech_models.read_preference(settings))
        active = speech_models.active(settings)
        self.assertEqual((active["name"], active["source"], active["path"]), ("small", "launcher", small))
        overview = recommended_models.overview(settings, required_downloads, speech_downloads)
        self.assertFalse(overview["select_turbo"])
        self.assertIsNone(overview["transcription"]["preselected"])
        self.assertIsNotNone(speech_models.locate("large-v3-turbo", settings))

    def test_failed_turbo_download_keeps_current_model_and_required_models_complete(self):
        small = self.seed_small()
        speech_models.write_preference(self.settings, "small")
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        calls = []
        turbo_repo = speech_models.CATALOG["large-v3-turbo"]["repo"]
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch(calls, fail_repo=turbo_repo)):
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "failed"))
        self.assertTrue(required_models.installed(self.settings))
        status = speech_downloads.status("large-v3-turbo")
        self.assertIn("Turbo network unavailable", status["error"])
        self.assertIsNone(speech_models.locate("large-v3-turbo", self.settings))
        self.assertEqual(speech_models.read_preference(self.settings), "small")
        active = speech_models.active(self.settings)
        self.assertEqual((active["name"], active["source"], active["path"]), ("small", "selected", small))
        overview = recommended_models.overview(self.settings, required_downloads, speech_downloads)
        turbo = next(item for item in overview["transcription"]["models"] if item["name"] == "large-v3-turbo")
        self.assertEqual(turbo["download"]["status"], "failed")
        self.assertTrue(overview["required"]["installed"])

    def test_failed_turbo_download_does_not_select_turbo_on_fresh_install(self):
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        turbo_repo = speech_models.CATALOG["large-v3-turbo"]["repo"]
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch([], fail_repo=turbo_repo)):
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "failed"))
        self.assertTrue(required_models.installed(self.settings))
        self.assertIsNone(speech_models.read_preference(self.settings))
        self.assertEqual(speech_models.active(self.settings)["source"], "none")

    def test_already_installed_models_are_skipped(self):
        for spec in required_models.SNAPSHOTS.values():
            make_model(required_models.target_dir(self.settings, spec), spec["files"])
        required_downloads = required_models.Downloads()
        speech_downloads = speech_models.Downloads()
        calls = []
        with patch("huggingface_hub.snapshot_download", side_effect=self.fetch(calls)):
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "ready"))
            self.assertEqual([call["repo_id"] for call in calls],
                             [speech_models.CATALOG["large-v3-turbo"]["repo"]])
            self.assertEqual(speech_models.read_preference(self.settings), "large-v3-turbo")
            recommended_models.start(self.settings, required_downloads, speech_downloads)
            self.assertEqual(len(calls), 1)
        self.assertEqual(speech_models.read_preference(self.settings), "large-v3-turbo")
        self.assertEqual(required_downloads.status().get("status"), "ready")
        self.assertEqual(speech_models.active(self.settings)["name"], "large-v3-turbo")

    def test_import_existing_models_is_offline_and_keeps_source_cache(self):
        source = self.root / "existing models"
        for spec in required_models.SNAPSHOTS.values():
            make_model(source / "clip" / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"], spec["files"])
        turbo = speech_models.CATALOG["large-v3-turbo"]
        make_model(source / "whisper" / "large-v3-turbo", turbo["files"])
        before = {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
        required_downloads, speech_downloads = required_models.Downloads(), speech_models.Downloads()
        with patch("huggingface_hub.snapshot_download") as fetch:
            recommended_models.import_existing(self.settings, source, "large-v3-turbo", required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("ready", "ready"))
            fetch.assert_not_called()
        self.assertTrue(required_models.installed(self.settings))
        self.assertTrue(speech_models.active(self.settings)["installed"])
        self.assertEqual(before, {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()})

    def test_missing_offline_source_fails_without_network(self):
        source = self.root / "empty"
        source.mkdir()
        required_downloads, speech_downloads = required_models.Downloads(), speech_models.Downloads()
        with patch("huggingface_hub.snapshot_download") as fetch:
            recommended_models.import_existing(self.settings, source, "large-v3-turbo", required_downloads, speech_downloads)
            self.assertEqual(wait_all(required_downloads, speech_downloads), ("failed", "failed"))
            fetch.assert_not_called()
        self.assertFalse(required_models.installed(self.settings))
        self.assertIsNone(speech_models.read_preference(self.settings))

    def test_cached_small_without_selection_is_reported_as_installed_files_only(self):
        self.seed_small(in_models=False)
        settings = Settings(database=self.root / "cached.sqlite3", clip_cache=self.root / "models" / "clip",
                            speech_preferences=self.preferences, auto_index=False)
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        with patch("backend.app.Engine", return_value=engine), \
                TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            capabilities = client.get("/api/system/capabilities").json()
            self.assertFalse(capabilities["models"]["whisper_snapshot"])
            self.assertTrue(capabilities["models"]["whisper_files_installed"])
            self.assertIn("No transcription model is selected", " ".join(capabilities["issues"]))
            diagnostics = client.get("/api/system/setup/diagnostics").json()
            self.assertFalse(diagnostics["models"]["whisper_snapshot"])
            self.assertTrue(diagnostics["models"]["whisper_files_installed"])
        overview = speech_models.overview(settings)
        small = next(model for model in overview["models"] if model["name"] == "small")
        self.assertEqual((small["installed"], small["active"]), (True, False))
        self.assertEqual(overview["active"]["source"], "none")
        self.assertEqual(overview["preselected"], "large-v3-turbo")

    def test_recommended_models_endpoints(self):
        settings = Settings(database=self.root / "api.sqlite3", clip_cache=self.root / "models" / "clip",
                            speech_preferences=self.preferences, auto_index=False)
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        with patch("backend.app.Engine", return_value=engine), \
                TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            view = client.get("/api/system/setup/recommended-models")
            self.assertEqual(view.status_code, 200)
            self.assertEqual(view.json()["transcription"]["preselected"], "large-v3-turbo")
            self.assertFalse(view.json()["required"]["installed"])
            rejected = client.post("/api/system/setup/recommended-models/download", json={})
            self.assertEqual(rejected.status_code, 403)
            with patch("backend.recommended_models.start") as start:
                started = client.post("/api/system/setup/recommended-models/download", json={},
                                      headers={"Origin": "http://127.0.0.1"})
                self.assertEqual(started.status_code, 202, started.text)
                start.assert_called_once()


class DownloadModelsScriptTests(TestCase):
    def run_cli(self, argv, root, files=None):
        import scripts.download_models as downloads
        calls = []

        def snapshot_download(**kwargs):
            calls.append(kwargs)
            if kwargs.get("local_dir"):
                target = Path(kwargs["local_dir"])
                target.mkdir(parents=True, exist_ok=True)
                for name in files or []:
                    (target / name).write_text("x", encoding="utf-8")

        with patch.object(downloads, "ROOT", root), \
                patch.object(downloads, "snapshot_download", side_effect=snapshot_download), \
                patch.object(sys, "argv", ["download_models.py", *argv]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(downloads.main(), 0)
        return calls

    def test_whisper_downloads_pinned_turbo_to_its_model_directory(self):
        root = Path(tempfile.mkdtemp())
        spec = speech_models.CATALOG["large-v3-turbo"]
        calls = self.run_cli(["--whisper"], root, spec["files"])
        target = root / "models" / "whisper" / "large-v3-turbo"
        self.assertEqual(calls, [dict(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(target))])
        self.assertTrue((target / "model.bin").is_file())

    def test_all_downloads_clip_and_turbo_but_not_small(self):
        root = Path(tempfile.mkdtemp())
        spec = speech_models.CATALOG["large-v3-turbo"]
        calls = self.run_cli(["--all"], root, spec["files"])
        clip_target = str(root / "models" / "clip")
        turbo_target = str(root / "models" / "whisper" / "large-v3-turbo")
        self.assertEqual(calls[:3], [dict(repo_id=repo, revision=revision, cache_dir=clip_target)
                                     for repo, revision in downloads_clip_models()])
        self.assertEqual(calls[3], dict(repo_id=spec["repo"], revision=spec["revision"], local_dir=turbo_target))
        self.assertEqual(len(calls), 4)
        self.assertFalse(any(call["repo_id"] == speech_models.CATALOG["small"]["repo"] for call in calls))

    def test_whisper_small_downloads_pinned_small_to_legacy_layout(self):
        root = Path(tempfile.mkdtemp())
        spec = speech_models.CATALOG["small"]
        calls = self.run_cli(["--whisper-small"], root, spec["files"])
        target = root / "models" / "whisper"
        self.assertEqual(calls, [dict(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(target))])
        self.assertTrue((target / "model.bin").is_file())


def downloads_clip_models():
    import scripts.download_models as downloads
    return downloads.CLIP_MODELS
