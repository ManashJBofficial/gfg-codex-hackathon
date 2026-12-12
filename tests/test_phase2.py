from dataclasses import replace
from pathlib import Path
import unittest

from backend.config import ConfigurationError, Settings, US
from backend.context import Packet
from backend.media import Frame
from backend.reasoner import InvalidModelOutput
from backend.query import finalize_investigation
from backend.temporal import packet_times, phase_positions, validate_pair
from backend.telemetry import Profile, active, stage


class TemporalEvidenceTests(unittest.TestCase):
    def test_packet_allocates_context_and_denser_transition(self):
        before, start, end, after = (second * US for second in (2, 4, 12, 14))
        plain = packet_times(start, end, before, after, 7)
        adaptive = packet_times(start, end, before, after, 7, 9 * US)
        self.assertEqual(plain, sorted(set(plain)))
        self.assertEqual(adaptive, sorted(set(adaptive)))
        self.assertLess(plain[0], start)
        self.assertGreater(plain[-1], end)
        self.assertEqual(len(adaptive), 7)
        self.assertIn(9_120_000, adaptive)
        self.assertIn(9_450_000, adaptive)

    def test_reverse_duplicate_and_out_of_core_references_are_rejected(self):
        items = [Frame(str(t), t * US, t, "1", image, b"", 0)
                 for t, image in [(0, "a"), (2, "b"), (4, "c"), (6, "a")]]
        packet = Packet(items, [])
        core = dict(start=2 * US, end=5 * US)
        left, right = validate_pair(packet, core, "F01", "F03", "F02")
        self.assertEqual((left.pts, right.pts), (0, 4))
        self.assertEqual(phase_positions(packet, **core),
                         {"F01": "before", "F02": "during", "F03": "during", "F04": "after"})
        for aliases in [("F03", "F01"), ("F01", "F04"), ("F03", "F03"), ("F09", "F03"),
                        ("F02", "F03", "F04")]:
            with self.assertRaises(InvalidModelOutput):
                validate_pair(packet, core, *aliases)
        with self.assertRaises(InvalidModelOutput):
            validate_pair(packet, {"start": 0, "end": 7 * US}, "F01", "F04")

    def test_multiple_claim_needs_distinct_intervals_and_excludes_uncorroborated_frames(self):
        clip = {"start": 1, "end": 5, "before_us": 2, "evidence":
                [{"phase": "before"}, {"phase": "during"}, {"phase": "after"}]}
        request = dict(query="Show multiple times the doors open", verdict="supported",
                       clips=[clip, clip | {"start": 2, "end": 6}], checked=[], answer="Two.")
        result = finalize_investigation(request)
        self.assertEqual(result["verdict"], "insufficient")
        self.assertTrue(result["partial"])
        self.assertEqual([row["phase"] for row in result["clips"][0]["evidence"]], ["before", "after"])
        request["clips"].append(clip | {"start": 10, "end": 14})
        self.assertEqual(finalize_investigation(request)["verdict"], "supported")

    def test_model_packet_options_are_explicit(self):
        baseline = replace(Settings(), packet_strategy="baseline", image_pixels=448, image_tokens=128)
        self.assertEqual(baseline.verification_config["frames"], 10)
        self.assertEqual(baseline.context_version, Settings().context_version)
        self.assertNotEqual(baseline.verification_config, Settings().verification_config)
        with self.assertRaises(ConfigurationError):
            replace(Settings(), initial_candidates=8, max_candidates=4)

    def test_profile_is_request_scoped_and_private_paths_are_restricted(self):
        measurement = Profile()
        self.assertIsNone(active())
        with measurement.use(), stage("test"):
            self.assertIs(active(), measurement)
        self.assertGreaterEqual(measurement.metrics()["stages_ms"]["test"], 0)
        self.assertIsNone(active())
        with self.assertRaises(ValueError):
            Profile(Path("outside"))
