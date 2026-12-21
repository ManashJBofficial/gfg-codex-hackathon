import json
import os
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from backend import speech_models
from backend.config import Settings


def make_model(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for name in files:
        (path / name).write_text("{}" if name.endswith(".json") else "x", encoding="utf-8")
    return path


def mock_speech_hashes():
    return patch.dict(speech_models.CATALOG, {
        name: dict(spec, sha256=sha256(b"x").hexdigest())
        for name, spec in speech_models.CATALOG.items()
    })


def wait(downloads, name):
    deadline = time.monotonic() + 10
    while downloads.status(name).get("status") == "downloading" and time.monotonic() < deadline:
        time.sleep(0.02)
    return downloads.status(name)


class SpeechModelTests(TestCase):
    def setUp(self):
        self.enterContext(mock_speech_hashes())
        self.root = Path(tempfile.mkdtemp())
        self.env = patch.dict(os.environ, {"VIDEO_MODEL_DIR": str(self.root / "models"),
                                           "HF_HUB_CACHE": str(self.root / "hub")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.small_env = make_model(self.root / "hub" / "models--Systran--faster-whisper-small" / "snapshots"
                                    / speech_models.CATALOG["small"]["revision"], speech_models.CATALOG["small"]["files"])
        self.preferences = self.root / "settings" / "transcription.json"
        self.settings = Settings(database=self.root / "w.sqlite3", whisper=self.small_env,
                                 speech_preferences=self.preferences)

    def turbo_files(self):
        return speech_models.CATALOG["large-v3-turbo"]["files"]

    def test_without_preference_the_launcher_model_stays_active(self):
        model = speech_models.active(self.settings)
        self.assertEqual((model["name"], model["source"], model["path"]), ("small", "launcher", self.small_env))
        self.assertIsNone(speech_models.read_preference(Settings(whisper=self.small_env)))
        self.assertEqual(speech_models.transcriber(self.settings)["path"], self.small_env)

    def test_selected_model_persists_and_is_used(self):
        turbo = make_model(speech_models.download_dir("large-v3-turbo"), self.turbo_files())
        speech_models.write_preference(self.settings, "large-v3-turbo")
        self.assertEqual(json.loads(self.preferences.read_text()), {"model": "large-v3-turbo"})
        reloaded = Settings(database=self.root / "w.sqlite3", whisper=self.small_env, speech_preferences=self.preferences)
        model = speech_models.transcriber(reloaded)
        self.assertEqual((model["name"], model["path"], model["source"]), ("large-v3-turbo", turbo, "selected"))
        overview = speech_models.overview(reloaded, speech_models.Downloads())
        self.assertEqual([item["name"] for item in overview["models"] if item["active"]], ["large-v3-turbo"])
        self.assertTrue(next(item for item in overview["models"] if item["name"] == "large-v3-turbo")["recommended"])

    def test_missing_selected_model_is_never_substituted(self):
        speech_models.write_preference(self.settings, "large-v3-turbo")
        with self.assertRaisesRegex(ValueError, "Large-v3-Turbo is selected for transcription but is not installed"):
            speech_models.transcriber(self.settings)
        self.assertTrue(speech_models.configured(Settings(speech_preferences=self.preferences)))

    def test_incomplete_turbo_folder_is_not_installed(self):
        make_model(speech_models.download_dir("large-v3-turbo"), speech_models.REQUIRED)
        self.assertIsNone(speech_models.locate("large-v3-turbo", self.settings))

    def test_existing_caches_are_reused(self):
        self.assertEqual(speech_models.locate("small", Settings(speech_preferences=self.preferences)), self.small_env)
        other = make_model(self.root / "hub" / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots"
                           / "other", self.turbo_files())
        self.assertEqual(speech_models.locate("large-v3-turbo", self.settings), other)
        legacy = make_model(self.root / "models" / "whisper", speech_models.CATALOG["small"]["files"])
        self.assertEqual(speech_models.locate("small", self.settings), legacy)

    def test_invalid_preferences_are_ignored(self):
        self.preferences.parent.mkdir(parents=True)
        self.preferences.write_text('{"model": "medium"}')
        self.assertIsNone(speech_models.read_preference(self.settings))
        self.preferences.write_text("not json")
        self.assertEqual(speech_models.active(self.settings)["source"], "launcher")
        with self.assertRaises(ValueError):
            speech_models.write_preference(self.settings, "medium")

    def test_selection_does_not_change_the_audio_version(self):
        before = (self.settings.audio_version, self.settings.context_version, self.settings.visual_context_version)
        make_model(speech_models.download_dir("large-v3-turbo"), self.turbo_files())
        speech_models.write_preference(self.settings, "large-v3-turbo")
        self.assertEqual((self.settings.audio_version, self.settings.context_version,
                          self.settings.visual_context_version), before)

    def test_installed_model_is_selected_without_downloading(self):
        downloads = speech_models.Downloads()
        with patch("huggingface_hub.snapshot_download") as fetch:
            downloads.start(self.settings, "small", activate=True)
        fetch.assert_not_called()
        self.assertEqual(speech_models.read_preference(self.settings), "small")

    def test_download_installs_then_activates(self):
        downloads = speech_models.Downloads()
        calls = []

        def fetch(repo_id, revision, local_dir, allow_patterns, **kwargs):
            calls.append((repo_id, revision, sorted(allow_patterns)))
            make_model(Path(local_dir), allow_patterns)

        with patch("huggingface_hub.snapshot_download", side_effect=fetch):
            downloads.start(self.settings, "large-v3-turbo", activate=True)
            downloads.start(self.settings, "large-v3-turbo", activate=True)
            self.assertEqual(wait(downloads, "large-v3-turbo")["status"], "ready")
        spec = speech_models.CATALOG["large-v3-turbo"]
        self.assertEqual(calls, [(spec["repo"], spec["revision"], sorted(spec["files"]))])
        self.assertEqual(speech_models.locate("large-v3-turbo", self.settings), speech_models.download_dir("large-v3-turbo"))
        self.assertFalse(speech_models.download_dir("large-v3-turbo").with_name(".large-v3-turbo.partial").exists())
        self.assertEqual(speech_models.read_preference(self.settings), "large-v3-turbo")

    def test_failed_download_keeps_the_current_model(self):
        downloads = speech_models.Downloads()
        with patch("huggingface_hub.snapshot_download", side_effect=OSError("network unreachable")):
            downloads.start(self.settings, "large-v3-turbo", activate=True)
            status = wait(downloads, "large-v3-turbo")
        self.assertEqual(status["status"], "failed")
        self.assertIn("network unreachable", status["error"])
        self.assertIsNone(speech_models.read_preference(self.settings))
        self.assertEqual(speech_models.active(self.settings)["name"], "small")

    def test_incomplete_download_is_rejected(self):
        downloads = speech_models.Downloads()

        def fetch(repo_id, revision, local_dir, allow_patterns, **kwargs):
            make_model(Path(local_dir), ["config.json"])

        with patch("huggingface_hub.snapshot_download", side_effect=fetch):
            downloads.start(self.settings, "large-v3-turbo", activate=True)
            status = wait(downloads, "large-v3-turbo")
        self.assertEqual(status["status"], "failed")
        self.assertIsNone(speech_models.locate("large-v3-turbo", self.settings))
        self.assertIsNone(speech_models.read_preference(self.settings))

    def test_incomplete_target_can_be_repaired_without_losing_previous_files(self):
        target = make_model(speech_models.download_dir("large-v3-turbo"), speech_models.REQUIRED)
        (target / "user-note.txt").write_text("keep", encoding="utf-8")
        downloads = speech_models.Downloads()

        def fetch(repo_id, revision, local_dir, allow_patterns, **kwargs):
            make_model(Path(local_dir), allow_patterns)

        with patch("huggingface_hub.snapshot_download", side_effect=fetch):
            downloads.start(self.settings, "large-v3-turbo", activate=True)
            self.assertEqual(wait(downloads, "large-v3-turbo")["status"], "ready")
        self.assertEqual(speech_models.locate("large-v3-turbo", self.settings), target)
        notes = list(target.parent.glob(".previous-large-v3-turbo-*/user-note.txt"))
        self.assertEqual([note.read_text(encoding="utf-8") for note in notes], ["keep"])

    def test_progress_tqdm_reports_snapshot_download_bytes(self):
        from backend.model_download import progress_tqdm

        updates = []
        bar_class = progress_tqdm(lambda done, total: updates.append((done, total)))
        bar = bar_class(name="huggingface_hub.snapshot_download", total=100, initial=0, disable=True)
        bar.total = 200
        bar.update(25)
        bar.update(50)
        bar.close()
        self.assertEqual(updates[-1], (75, 200))

    def test_status_reports_byte_progress(self):
        downloads = speech_models.Downloads()
        staging = self.root / "partial"
        staging.mkdir()
        (staging / "config.json").write_text("{}", encoding="utf-8")
        downloads.jobs["large-v3-turbo"] = dict(
            status="downloading", error=None, activate=True, staging=staging, operation="download",
            bytes_completed=1234, bytes_total=4096)
        progress = downloads.status("large-v3-turbo")["progress"]
        self.assertEqual((progress["bytes_completed"], progress["bytes_total"]), (1234, 4096))
        self.assertEqual((progress["completed"], progress["total"]), (1, len(self.turbo_files())))


class SpeechAttributionTests(TestCase):
    def test_labels_follow_the_window_that_produced_each_transcript(self):
        import sqlite3
        from backend.audio_index import speech_windows

        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE speech_checkpoint (source, track, start, end, status, details)")
        rows = [("s", 1, 0, 30, "transcribed", json.dumps({"speech_model": "small"})),
                ("s", 1, 30, 60, "transcribed", json.dumps({"speech_model": "large-v3-turbo"})),
                ("s", 1, 60, 90, "transcribed", json.dumps({"segments": 3})),
                ("s", 2, 0, 30, "duplicate", json.dumps({"speech_model": "large-v3-turbo"})),
                ("other", 1, 90, 120, "transcribed", json.dumps({"speech_model": "small"}))]
        db.executemany("INSERT INTO speech_checkpoint VALUES (?,?,?,?,?,?)", rows)
        windows = speech_windows(db, "s")
        label = speech_models.speech_label
        self.assertEqual(label(windows, 1, 5), "Faster Whisper Small")
        self.assertEqual(label(windows, 1, 45), "Faster Whisper Large-v3-Turbo")
        self.assertEqual(label(windows, 1, 75), "Faster Whisper")
        self.assertEqual(label(windows, 2, 5), "Faster Whisper")
        self.assertEqual(label(windows, 1, 95), "Faster Whisper")

    def test_overview_reports_download_state_without_invented_progress(self):
        downloads = speech_models.Downloads()
        downloads.jobs["large-v3-turbo"] = dict(status="downloading", error=None, activate=True)
        root = Path(tempfile.mkdtemp())
        with patch.dict(os.environ, {"VIDEO_MODEL_DIR": str(root / "models"), "HF_HUB_CACHE": str(root / "hub")}):
            view = speech_models.overview(Settings(speech_preferences=root / "t.json"), downloads)
        turbo = next(item for item in view["models"] if item["name"] == "large-v3-turbo")
        self.assertEqual(turbo["download"], {"status": "downloading", "error": None})
        self.assertEqual((view["active"]["source"], turbo["installed"], turbo["active"]), ("none", False, False))
