import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient

from types import SimpleNamespace

from backend import app, paths, setup_mcp
from backend.desktop_runtime import prepare_environment, resolve_ffmpeg
from src import cuda_runtime


class DesktopRuntimeTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="desktop fixture ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.install = self.root / "Program Files" / "AskYourFootage"
        self.bundle = self.install / "_internal"
        self.data = self.root / "user data"
        self.bundle.mkdir(parents=True)

    def frozen_environment(self):
        self.enterContext(patch.object(sys, "frozen", True, create=True))
        self.enterContext(patch.object(sys, "executable", str(self.install / "AskYourFootage.exe")))
        self.enterContext(patch.object(paths, "ROOT", self.bundle))
        self.enterContext(patch.dict(os.environ, {"ASKYOURFOOTAGE_DATA_DIR": str(self.data), "LOCALAPPDATA": str(self.root),
                                                "VIDEO_DATA_DIR": str(self.install / "runtime"), "VIDEO_MODEL_DIR": str(self.install / "models"),
                                                "ASKYOURFOOTAGE_FFMPEG_DIR": ""}))

    def test_frozen_state_and_assets_use_different_roots(self):
        self.frozen_environment()
        self.assertEqual(paths.data_root(), self.data)
        self.assertEqual(paths.model_root(), self.data / "models")
        self.assertEqual(paths.clip_cache(), self.data / "models" / "clip")
        self.assertEqual(paths.database_path(), self.data / "workspaces" / "library.sqlite3")
        self.assertEqual(paths.speech_settings(), self.data / "settings" / "transcription.json")
        self.assertEqual(paths.media_root(), self.data / "media")
        self.assertEqual(paths.dist_root(), self.bundle / "frontend" / "dist")
        self.assertEqual(paths.research_root(), self.bundle)
        with patch.dict(os.environ, {"ASKYOURFOOTAGE_DATA_DIR": ""}):
            self.assertEqual(paths.data_root(), self.root / "AskYourFootage")
        with patch.dict(os.environ, {"ASKYOURFOOTAGE_DATA_DIR": str(self.install / "data")}):
            with self.assertRaisesRegex(RuntimeError, "outside the installation"):
                paths.data_root()

    def test_development_defaults_remain_checkout_relative(self):
        with patch.object(sys, "frozen", False, create=True), patch.object(paths, "ROOT", self.root), \
                patch.dict(os.environ, {key: "" for key in ("ASKYOURFOOTAGE_DATA_DIR", "VIDEO_DATA_DIR", "VIDEO_MODEL_DIR", "VIDEO_MEDIA_DIR", "VIDEO_CLIP_CACHE", "VIDEO_DIST_DIR")}):
            self.assertEqual(paths.data_root(), self.root / "runtime")
            self.assertEqual(paths.model_root(), self.root / "models")
            self.assertEqual(paths.media_root(), self.root / "media")
            self.assertEqual(paths.dist_root(), self.root / "frontend" / "dist")

    def test_ffmpeg_priority_and_preparation_never_write_bundle(self):
        self.frozen_environment()
        directory = self.bundle / "resources" / "ffmpeg"
        directory.mkdir(parents=True)
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            (directory / name).write_bytes(b"fixture")
        frontend = self.bundle / "frontend" / "dist"
        frontend.mkdir(parents=True)
        (frontend / "index.html").write_text("fixture", encoding="utf-8")
        before = {path.relative_to(self.bundle): path.read_bytes() for path in self.bundle.rglob("*") if path.is_file()}
        self.assertEqual(prepare_environment(), self.data)
        self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], str(directory))
        self.assertEqual(os.environ["HF_HOME"], str(self.data / "cache" / "huggingface"))
        self.assertEqual(os.environ["TEMP"], str(self.data / "temp"))
        self.assertEqual(os.environ["VIDEO_DB"], str(self.data / "workspaces" / "library.sqlite3"))
        self.assertEqual(os.environ["VIDEO_AUDIO_DEVICE"], "cpu")
        self.assertEqual(before, {path.relative_to(self.bundle): path.read_bytes() for path in self.bundle.rglob("*") if path.is_file()})
        with self.assertRaisesRegex(RuntimeError, "must contain"):
            resolve_ffmpeg(self.bundle, self.root / "missing")
        with patch("backend.desktop_runtime.shutil.which", side_effect=lambda name: str(directory / (name + ".exe"))):
            self.assertEqual(resolve_ffmpeg(self.root), (directory / "ffmpeg.exe", directory / "ffprobe.exe"))
        with patch("backend.desktop_runtime.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "missing"):
                resolve_ffmpeg(self.root)

    @skipUnless(os.name == "nt", "Windows DLL loading")
    def test_cuda_package_registers_dlls_and_enables_only_speech(self):
        self.frozen_environment()
        cuda = self.bundle / "resources" / "cuda"
        cuda.mkdir(parents=True)
        with patch.object(sys, "_MEIPASS", str(self.bundle), create=True), \
                patch("backend.config.load_research"), patch.object(cuda_runtime, "_handles", {}), \
                patch.object(cuda_runtime.os, "add_dll_directory", create=True) as register:
            prepare_environment(check_ffmpeg=False)
            self.assertEqual(os.environ["VIDEO_AUDIO_DEVICE"], "auto")
            self.assertEqual(os.environ["VIDEO_CLIP_DEVICE"], "cpu")
            self.assertEqual(os.environ["VIDEO_DECODE_BACKEND"], "cpu")
            self.assertEqual(cuda_runtime.configure_cuda_libraries(), (str(cuda),))
            register.assert_called_once_with(str(cuda))
            self.assertEqual(os.environ["PATH"].split(os.pathsep).count(str(cuda)), 1)

    @skipUnless(os.name == "nt", "Windows DLL loading")
    def test_cuda_dll_registration_failure_keeps_cpu(self):
        self.frozen_environment()
        (self.bundle / "resources" / "cuda").mkdir(parents=True)
        with patch.object(sys, "_MEIPASS", str(self.bundle), create=True), \
                patch("backend.config.load_research"), patch.object(cuda_runtime, "_handles", {}), \
                patch.object(cuda_runtime.os, "add_dll_directory", side_effect=OSError("unavailable"), create=True):
            prepare_environment(check_ffmpeg=False)
            self.assertEqual(os.environ["VIDEO_AUDIO_DEVICE"], "cpu")

    def test_packaged_spa_and_docs_preserve_api_routing(self):
        frontend = self.bundle / "frontend" / "dist"
        docs = self.bundle / "resources" / "api-docs"
        frontend.mkdir(parents=True)
        docs.mkdir(parents=True)
        (frontend / "index.html").write_text("<html>studio fixture</html>", encoding="utf-8")
        for name in ("swagger-ui-bundle.js", "swagger-ui.css", "redoc.standalone.js"):
            (docs / name).write_text("asset fixture", encoding="utf-8")
        with patch.object(app, "ROOT", self.bundle), patch.object(app, "DIST_ROOT", frontend), \
                patch.object(app, "frozen", return_value=True), patch.dict(os.environ, {"VIDEO_SERVE_FRONTEND": "1"}):
            client = TestClient(app.create_app(), base_url="http://127.0.0.1")
            for route in ("/", "/projects", "/c/example", "/projects/library/library", "/projects/library/recording/example"):
                self.assertIn("studio fixture", client.get(route).text, route)
            self.assertIn("/docs-assets/swagger-ui-bundle.js", client.get("/docs").text)
            self.assertIn("disable-telemetry", client.get("/redoc").text)
            self.assertEqual(client.get("/docs-assets/swagger-ui-bundle.js").text, "asset fixture")
            self.assertIn("/api/system/capabilities", client.get("/openapi.json").json()["paths"])
            self.assertEqual(client.get("/api/unknown").status_code, 404)
            self.assertEqual(client.get("/missing.js").status_code, 404)
            self.assertEqual(client.get("/", headers={"Origin": "https://example.invalid"}).status_code, 403)

    def test_packaged_mcp_command_keeps_the_selected_data_root(self):
        executable = self.install / "AskYourFootage-MCP.exe"
        executable.touch()
        engine = SimpleNamespace(settings=SimpleNamespace(database=self.data / "workspaces" / "library.sqlite3"))
        with patch.object(setup_mcp, "frozen", return_value=True), \
                patch.object(setup_mcp, "install_root", return_value=self.install), \
                patch.object(setup_mcp, "DATA_ROOT", self.data):
            view = setup_mcp.configuration(engine, 49152)
        command = view["config"]["mcpServers"]["askyourfootage"]
        self.assertEqual(command["command"], str(executable))
        self.assertEqual(command["args"], ["--mcp-stdio"])
        self.assertEqual(command["env"]["ASKYOURFOOTAGE_DATA_DIR"], str(self.data))
        self.assertEqual(command["env"]["VIDEO_MCP_URL"], "http://127.0.0.1:49152/api")
