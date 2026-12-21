"""Regression coverage for the GPU admission probe's cold-start timeout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
from unittest import TestCase
from unittest.mock import patch

from backend import runtime
from backend.ingestion_resources import IngestionResources, probe_gpu


class GPUProbeTests(TestCase):
    def test_cold_start_allows_a_slow_first_nvidia_smi_call(self):
        with patch(
            "backend.ingestion_resources.subprocess.run",
            return_value=SimpleNamespace(stdout="NVIDIA GeForce RTX 2050, 3965, 4096\n"),
        ) as run:
            probe = probe_gpu()
        self.assertEqual(probe.status, "ok")
        self.assertEqual(probe.name, "NVIDIA GeForce RTX 2050")
        self.assertEqual((probe.free_mib, probe.total_mib), (3965, 4096))
        self.assertGreaterEqual(run.call_args.kwargs["timeout"], 3)

    def test_two_column_nvidia_smi_output_remains_supported(self):
        with patch("backend.ingestion_resources.subprocess.run",
                   return_value=SimpleNamespace(stdout="3965, 4096\n")):
            probe = probe_gpu()
        self.assertEqual(probe.status, "ok")
        self.assertIsNone(probe.name)
        self.assertEqual((probe.free_mib, probe.total_mib), (3965, 4096))

    def test_frozen_speech_variant_follows_bundled_resources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("backend.paths.frozen", return_value=True), patch("backend.paths.ROOT", root):
                self.assertEqual(runtime.speech_variant(), "cpu")
                (root / "resources" / "cuda").mkdir(parents=True)
                self.assertEqual(runtime.speech_variant(), "cuda")
                (root / "resources" / "whisper-vulkan").mkdir(parents=True)
                self.assertEqual(runtime.speech_variant(), "vulkan")

    def test_hidden_gpu_is_not_admitted(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}), \
                patch("backend.ingestion_resources.subprocess.run") as run:
            probe = probe_gpu()
        self.assertEqual(probe.status, "cuda_disabled")
        self.assertIsNone(probe.free_mib)
        run.assert_not_called()

    def test_cuda_speech_admission_requires_free_vram(self):
        settings = SimpleNamespace(audio_device="auto", speech_backend="auto", clip_device="cpu", decode_backend="cpu",
                                   ingest_reasoning=False, cloud=False, gpu_schedule="auto", context_workers=2, clip_batch=4)
        self.assertEqual(IngestionResources.choose(settings, memory=(2303, 4096)).audio_device, "cpu")
        self.assertEqual(IngestionResources.choose(settings, memory=(2304, 4096)).audio_device, "auto")
