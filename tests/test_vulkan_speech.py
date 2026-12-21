from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from backend import speech_models, vulkan_speech
from backend.audio_processing import SpeechProcessor, cpu_beam_size, cpu_threads, RATE
from backend.config import DATA_ROOT, Settings, US, load_research
from backend.ingestion_resources import IngestionResources
from backend.vulkan_speech import SpeechStopped, WorkerError, WhisperCppWorker, normalized_segments
from test_speech_models import wait

load_research()
from src.media import Asset


def payload():
    return {"language": "english", "segments": [{"start": -.0, "end": 1.0, "text": " Hello world",
            "no_speech_prob": .1, "words": [{"word": " Hel", "start": .1, "end": .2, "probability": .98},
                                            {"word": "lo", "start": .18, "end": .4, "probability": .95},
                                            {"word": " world", "start": .4, "end": 1.7, "probability": .9}]}]}


class CpuSpeechTests(TestCase):
    def test_threads_are_core_aware_with_validated_override(self):
        with patch("backend.audio_processing.os.process_cpu_count", return_value=12), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cpu_threads(), 6)
            self.assertEqual(cpu_beam_size(), 5)
            with patch.dict(os.environ, {"VIDEO_SPEECH_CPU_THREADS": "8", "VIDEO_SPEECH_CPU_BEAM_SIZE": "1"}):
                self.assertEqual(cpu_threads(), 8)
                self.assertEqual(cpu_beam_size(), 1)
            with patch.dict(os.environ, {"VIDEO_SPEECH_CPU_THREADS": "0"}), self.assertRaises(ValueError):
                cpu_threads()
            with patch.dict(os.environ, {"VIDEO_SPEECH_CPU_BEAM_SIZE": "6"}), self.assertRaises(ValueError):
                cpu_beam_size()

    def test_cpu_threads_do_not_change_cuda_threads(self):
        from src.speech import Recognizer

        def model(path, *, device, **options):
            self.assertEqual(options["cpu_threads"], 2 if device == "cuda" else 6)
            if device == "cuda":
                raise RuntimeError("fixture CUDA failure")
            return SimpleNamespace(transcribe=lambda *a, **k: (iter(()), None))

        with patch("src.speech.configure_cuda_libraries"), patch("faster_whisper.WhisperModel", side_effect=model):
            self.assertEqual(Recognizer(Path("."), "auto", 2, cpu_threads=6).device, "cpu")

    def test_fast_profile_keeps_timestamps_and_only_changes_cpu_beam(self):
        asset = Asset("fixture", "version", "", 0, US, [])
        with patch.dict(os.environ, {"VIDEO_SPEECH_CPU_BEAM_SIZE": "1"}):
            processor = SpeechProcessor(Path("."))
            for device, expected in (("cpu", 1), ("cuda", 5)):
                model = Mock()
                model.transcribe.return_value = (iter(()), None)
                processor.recognizer = SimpleNamespace(model=model, device=device)
                processor.infer(asset, 1, np.ones(RATE, dtype=np.float32), [dict(start=0, end=RATE)], 0, US)
                options = model.transcribe.call_args.kwargs
                self.assertEqual(options["beam_size"], expected)
                self.assertTrue(options["word_timestamps"])
                self.assertFalse(options["vad_filter"])


class VulkanWorkerTests(TestCase):
    def test_admission_checks_vulkan_independently_of_nvidia(self):
        settings = Settings(audio_device="vulkan", ingest_reasoning=False, clip_device="cpu")
        with patch("backend.ingestion_resources.probe_vulkan", return_value="ok"):
            self.assertEqual(IngestionResources.choose(settings, memory=(0, 0)).audio_device, "vulkan")
        with patch("backend.ingestion_resources.probe_vulkan", return_value="vulkan_driver_unavailable"):
            resources = IngestionResources.choose(settings, memory=(0, 0))
            self.assertEqual(resources.audio_device, "cpu")
            self.assertEqual(resources.admission["speech"]["reason"], "vulkan_driver_unavailable")
        with patch("backend.vulkan_speech.server_path", return_value=Path("missing-worker.exe")):
            self.assertEqual(vulkan_speech.probe_vulkan(), "whisper_cpp_runtime_missing")
        self.assertTrue(vulkan_speech.gpu_initialized(["whisper_backend_init_gpu: using Vulkan0 backend"]))
        self.assertFalse(vulkan_speech.gpu_initialized(["whisper_backend_init_gpu: no GPU found"]))
        self.assertFalse(vulkan_speech.gpu_initialized(["whisper_backend_init_gpu: using Vulkan0 backend",
                                                       "whisper_backend_init_gpu: failed to initialize Vulkan0 backend"]))

    def worker_fixture(self, root, *, stopped=lambda: False, gpu=True):
        executable = root / "whisper-server.exe"
        executable.touch()
        model = root / "model.bin"
        model.touch()
        process = Mock()
        process.poll.return_value = None
        log = "whisper_backend_init_gpu: using Vulkan0 backend\n" if gpu else "whisper_backend_init_gpu: no GPU found\n"
        process.stdout = io.StringIO(log)
        self.enterContext(patch("backend.vulkan_speech.server_path", return_value=executable))
        self.enterContext(patch("backend.vulkan_speech.probe_vulkan", return_value="ok"))
        spawn = self.enterContext(patch("backend.vulkan_speech.subprocess.Popen", return_value=process))
        request = self.enterContext(patch.object(WhisperCppWorker, "request", side_effect=lambda method, *a, **k:
                                               {"status": "ok"} if method == "GET" else payload()))
        worker = WhisperCppWorker(model, "vulkan", 4, stopped=stopped)
        return worker, process, spawn, request

    def test_one_worker_serves_multiple_windows_and_closes_on_pause(self):
        paused = False
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            worker, process, spawn, request = self.worker_fixture(Path(directory), stopped=lambda: paused)
            command = spawn.call_args.args[0]
            self.assertIn("127.0.0.1", command)
            self.assertIn("--request-path", command)
            self.assertNotIn("--vad", command)
            self.assertEqual(worker.transcribe(np.ones(RATE, dtype=np.float32)), payload())
            self.assertEqual(worker.transcribe(np.ones(RATE, dtype=np.float32)), payload())
            spawn.assert_called_once()
            self.assertEqual(request.call_count, 3)
            paused = True
            with self.assertRaises(SpeechStopped):
                worker.transcribe(np.ones(RATE, dtype=np.float32))
            worker.close()
            process.terminate.assert_called_once()
            self.assertIsNone(worker.process)

    def test_inference_timeout_and_worker_exit(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            worker, process, _, _ = self.worker_fixture(Path(directory))
            worker.inference_timeout = 0
            with self.assertRaisesRegex(WorkerError, "timed out"):
                worker.transcribe(np.ones(RATE, dtype=np.float32))
            process.poll.return_value = 1
            with self.assertRaisesRegex(WorkerError, "exited"):
                worker.transcribe(np.ones(RATE, dtype=np.float32))
            worker.close()

    def test_worker_refuses_silent_cpu_fallback(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            with self.assertRaisesRegex(WorkerError, "did not initialize a Vulkan GPU"):
                self.worker_fixture(Path(directory), gpu=False)

    def test_failed_native_runtime_initializes_faster_whisper_cpu(self):
        processor = SpeechProcessor(Path("model.bin"), device="vulkan", model_name=speech_models.VULKAN_MODEL,
                                    fallback_model={"name": "small", "path": Path("offline-small")})
        recognizer = SimpleNamespace(device="cpu")
        with patch("backend.audio_processing.WhisperCppWorker", side_effect=WorkerError("missing runtime")) as worker, \
                patch("src.speech.Recognizer", return_value=recognizer) as load:
            processor.load("vulkan")
            self.assertEqual(worker.call_count, 2)
            self.assertEqual(load.call_args.args[:2], (Path("offline-small"), "cpu"))
            self.assertEqual(processor.active_model, "small")
            self.assertEqual(processor.backend, "faster_whisper")

    def test_normalization_and_source_window_offsets(self):
        segments, _ = normalized_segments(payload(), 1.0)
        self.assertEqual([(w.word, w.start, w.end) for w in segments[0].words],
                         [(" Hello", .1, .4), (" world", .4, 1.0)])
        processor = SpeechProcessor(Path("model.bin"), device="vulkan", model_name=speech_models.VULKAN_MODEL)
        processor.recognizer = SimpleNamespace(device="vulkan", transcribe=lambda signal: payload())
        asset = Asset("fixture", "version", "", 0, 60 * US, [])
        rows, mode = processor.infer(asset, 1, np.ones(30 * RATE, dtype=np.float32),
                                    [dict(start=2 * RATE, end=3 * RATE)], 30 * US, 60 * US)
        details = json.loads(rows[0][8])
        self.assertEqual(mode, "whisper_cpp")
        self.assertEqual(details["device"], "vulkan")
        self.assertEqual([(w["start"], w["end"]) for w in details["words"]],
                         [(32_100_000, 32_400_000), (32_400_000, 33_000_000)])

    def test_failed_vulkan_inference_retries_same_window_on_cpu(self):
        gpu = Mock(device="vulkan")
        gpu.transcribe.side_effect = WorkerError("fixture GPU timeout")
        cpu = Mock(device="cpu")
        cpu.transcribe.return_value = payload()
        processor = SpeechProcessor(Path("model.bin"), device="vulkan", model_name=speech_models.VULKAN_MODEL)
        asset = Asset("fixture", "version", "", 0, US, [])
        with patch("backend.audio_processing.WhisperCppWorker", side_effect=[gpu, cpu]) as worker:
            rows, metrics = processor.recognize(asset, 1, np.ones(RATE, dtype=np.float32),
                                               [dict(start=0, end=RATE)], 0, US)
            self.assertEqual(worker.call_count, 2)
            self.assertTrue(rows)
            self.assertEqual(metrics["device"], "cpu")
            self.assertEqual(metrics["speech_backend"], "whisper_cpp")
            self.assertEqual(metrics["speech_model"], speech_models.VULKAN_MODEL)
            self.assertEqual(metrics["fallback"], "fixture GPU timeout")
            gpu.close.assert_called_once()
            processor.close()
            cpu.close.assert_called_once()


class VulkanModelTests(TestCase):
    def test_verified_offline_import_and_separate_cpu_preference(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            root = Path(directory)
            name = speech_models.VULKAN_MODEL
            spec = speech_models.CATALOG[name]
            source = root / "source"
            source.mkdir()
            model = source / spec["weight_name"]
            model.write_bytes(b"test model")
            settings = Settings(speech_backend="whisper_cpp", audio_device="vulkan",
                                speech_preferences=root / "preferences.json")
            cpu = Settings(speech_preferences=settings.speech_preferences)
            with patch.dict(os.environ, {"VIDEO_MODEL_DIR": str(root / "models"), "HF_HUB_CACHE": str(root / "hub")}), \
                    patch.dict(speech_models.CATALOG, {name: spec | {"size": model.stat().st_size,
                                                                    "sha256": sha256(model.read_bytes()).hexdigest()}}):
                speech_models.write_preference(cpu, "small")
                download = speech_models.Downloads()
                with patch("huggingface_hub.snapshot_download") as fetch:
                    download.start(settings, name, activate=True, source=source)
                    self.assertEqual(wait(download, name)["status"], "ready")
                    fetch.assert_not_called()
                installed = speech_models.transcriber(settings)["path"]
                self.assertEqual(installed.name, model.name)
                self.assertEqual(speech_models.read_preference(cpu), "small")
                self.assertEqual(speech_models.read_preference(settings), name)
                installed.write_bytes(b"bad model!")
                self.assertIsNone(speech_models.locate(name, settings))
                self.assertEqual(model.read_bytes(), b"test model")

    def test_missing_ggml_uses_existing_faster_whisper_cpu(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            root = Path(directory)
            for filename in speech_models.REQUIRED:
                (root / filename).write_text("x")
            settings = Settings(whisper=root, audio_device="vulkan", speech_backend="whisper_cpp")
            with patch.dict(os.environ, {"VIDEO_MODEL_DIR": str(root / "models"), "HF_HUB_CACHE": str(root / "hub")}):
                model = speech_models.transcriber(settings)
                self.assertEqual(model["path"], root)
                self.assertIn("GGML model is missing", model["fallback_reason"])
