"""Regression coverage for the GPU admission probe's cold-start timeout."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from backend.ingestion_resources import probe_gpu


class GPUProbeTests(TestCase):
    def test_cold_start_allows_a_slow_first_nvidia_smi_call(self):
        with patch(
            "backend.ingestion_resources.subprocess.run",
            return_value=SimpleNamespace(stdout="3965, 4096\n"),
        ) as run:
            probe = probe_gpu()
        self.assertEqual(probe.status, "ok")
        self.assertEqual((probe.free_mib, probe.total_mib), (3965, 4096))
        self.assertGreaterEqual(run.call_args.kwargs["timeout"], 3)
