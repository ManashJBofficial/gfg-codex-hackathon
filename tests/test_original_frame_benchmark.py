from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import av
from PIL import Image

from backend import media
from backend.config import US, encode
from backend import original_frames
from backend.reaction_verification import sample_originals
from backend.reasoner_errors import QueryStopped
from backend.store import db_asset
from scripts.original_frame_benchmark import (
    Cancelled, FrameCache, Output, audit_comparisons, cache_key, extract_request, groups,
)


class OriginalFrameBenchmarkTests(TestCase):
    def comparison_row(self, pass_number, *, case="day8-nearby", error=None, pixels="baseline"):
        return {"case": case, "pass": pass_number, "phase": "repeat" if pass_number else "first_pass",
                "wall_ms": 12, "cpu_ms": 10, "counts": {}, "error": error,
                "frames": [] if error else [{"source_id": "video", "id": "frame", "requested_us": 3000,
                            "requested_pts": 3, "requested_time_base": "1/1000", "timestamp_error_us": 0,
                            "result": {"time": 3000, "pts": 3, "time_base": "1/1000",
                                       "dimensions": [64, 48], "pixel_sha256": pixels}}]}

    def test_cancelled_baseline_is_an_execution_failure_only(self):
        first, later = (self.comparison_row(n) for n in (0, 1))
        cancelled = self.comparison_row(1, error="Cancelled")
        audit = audit_comparisons({"A": [first, cancelled], "B": [first, later], "C": [first, later]},
                                  {("day8-nearby", n) for n in (0, 1)})
        self.assertEqual(audit["execution_failures"], [["A", "day8-nearby", 1, "Cancelled"]])
        self.assertEqual(audit["regressions"], [])
        self.assertEqual(len(audit["unavailable_same_pass_comparisons"]), 2)
        self.assertTrue(all(row["equivalent"] for row in audit["supplementary_earlier_pass_comparisons"]))
        self.assertEqual(audit["matched_workload"]["requests_per_arm"], 1)
        self.assertEqual(audit["matched_workload"]["total_ms"], {"A": 12, "B": 12, "C": 12})

    def test_missing_rows_are_detected_from_the_planned_workload(self):
        first, later = (self.comparison_row(n, case="roundtable-cluster") for n in (0, 1))
        audit = audit_comparisons({"A": [first], "B": [first, later], "C": [first]},
                                  {("roundtable-cluster", n) for n in (0, 1, 2)})
        self.assertIn(["A", "roundtable-cluster", 1], audit["unexecuted_requests"])
        self.assertIn(["B", "roundtable-cluster", 2], audit["unexecuted_requests"])
        self.assertIn(["C", "roundtable-cluster", 2], audit["unexecuted_requests"])
        self.assertEqual(audit["unavailable_same_pass_comparisons"],
                         [["B", "roundtable-cluster", 1, "same_pass_baseline_unavailable"]])
        self.assertEqual(audit["regressions"], [])
        latency = audit["matched_workload"]["nearby_and_clustered"]["B"]["roundtable"]
        self.assertEqual(latency["cluster"]["first_pass"]["median_ms"], 12)
        self.assertIsNone(latency["nearby"]["first_pass"]["median_ms"])

    def test_actual_same_pass_pixel_mismatch_is_a_regression(self):
        first, later = (self.comparison_row(n) for n in (0, 1))
        changed = self.comparison_row(1, pixels="different")
        audit = audit_comparisons({"A": [first, later], "B": [first, changed], "C": [first, later]},
                                  {("day8-nearby", n) for n in (0, 1)})
        self.assertEqual(audit["regressions"], [["B", "day8-nearby", 1, "different_evidence_or_pixels"]])
        self.assertEqual(audit["unavailable_same_pass_comparisons"], [])
        self.assertEqual(audit["supplementary_earlier_pass_comparisons"], [])
        self.assertEqual(audit["matched_workload"]["requests_per_arm"], 1)

    def fixture(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "offset-vfr.mkv"
        clock = Fraction(1, 1000)
        with av.open(str(path), "w", format="matroska") as container:
            stream = container.add_stream("ffv1", rate=25)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            stream.time_base = stream.codec_context.time_base = clock
            for i, pts in enumerate((2000, 2040, 2160, 2200, 2440)):
                frame = av.VideoFrame.from_image(Image.new("RGB", (64, 48), (i * 45, 90, 100)))
                frame.pts, frame.time_base = pts, clock
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        with av.open(str(path)) as container:
            stream = container.streams.video[0].index
            origin = container.start_time
            end = max(round(frame.pts * frame.time_base * US) for frame in container.decode(video=0))
        self.assertIsNotNone(origin)
        self.assertNotEqual(origin, 0)
        stat = path.stat()
        source = dict(id="fixture-offset-vfr", fingerprint=sha256(path.read_bytes()).hexdigest(), path=str(path),
                      size=stat.st_size, mtime_ns=stat.st_mtime_ns, video_stream=stream,
                      origin=origin, duration=end-origin+1, streams=encode([]))
        asset = db_asset(source)
        refs = []
        for at, frame in media.frames(db_asset(source), 0, source["duration"], stream, threads=2):
            record = media.frame_record(asset, at, frame)
            refs.append(record.reference() | {"image": record.image, "flags": record.flags})
        self.assertGreaterEqual(len(refs), 4)
        intervals = [b["time"] - a["time"] for a, b in zip(refs, refs[1:])]
        self.assertGreater(len(set(intervals)), 1)
        return source, refs

    def test_grouping_must_obey_gap_span_and_count(self):
        refs = [{"time": t} for t in (4 * US, 1000, 10, 1900, 2200)]
        grouped = list(groups(refs, gap_us=1000, span_us=1800, limit=4))
        self.assertEqual([[row["time"] for row in group] for group in grouped],
                         [[10, 1000], [1900, 2200], [4 * US]])
        self.assertEqual([len(group) for group in groups(refs[:3], gap_us=5 * US, span_us=5 * US, limit=2)], [2, 1])

    def test_vfr_offset_pixels_native_identity_and_duplicate_delivery(self):
        source, refs = self.fixture()
        cache = FrameCache(512 * 1024)
        batch = [refs[0], refs[2], refs[2], refs[-1]]
        for route in ("single", "editorial"):
            with self.subTest(route=route):
                a, _ = extract_request(source, batch, route, "A", None, lambda: False)
                b, _ = extract_request(source, batch, route, "B", None, lambda: False)
                c, _ = extract_request(source, batch, route, "C", cache, lambda: False)
                again, counts = extract_request(source, batch, route, "C", cache, lambda: False)
                self.assertEqual(a, b)
                self.assertEqual(a, c)
                self.assertEqual(a, again)
                self.assertEqual([result.time for result in a], [ref["time"] for ref in batch])
                self.assertEqual([result.pts for result in a], [ref["pts"] for ref in batch])
                self.assertEqual(counts["cache_hits"], 3)
                self.assertEqual(counts["duplicate_requests"], 1)
                self.assertEqual(counts.get("video_open", 0), 0)

    def test_production_grouped_and_cached_results_equal_originals(self):
        source, refs = self.fixture()
        refs = [refs[2], refs[0]]
        cache = original_frames.OriginalFrameCache()
        for native in (False, True):
            expected = [media.original_evidence(source, ref, native=native) for ref in refs]
            with patch.object(original_frames, "original_evidence_batch",
                              wraps=media.original_evidence_batch) as grouped:
                first = original_frames.load_original_frames(source, refs, cache=cache, native=native)
                again = original_frames.load_original_frames(source, refs, cache=cache, native=native)
                self.assertEqual(grouped.call_count, 1)
            for ref, value in zip(refs, expected):
                a, b = first[ref["id"]], again[ref["id"]]
                if native:
                    self.assertEqual((a.size, a.tobytes()), (value.size, value.tobytes()))
                    a.putpixel((0, 0), (1, 2, 3))
                    self.assertEqual((b.size, b.tobytes()), (value.size, value.tobytes()))
                else:
                    self.assertEqual(a, value)
                    self.assertEqual(b, value)
        with patch.object(original_frames, "CACHE", cache):
            grouped = sample_originals(source, refs)
        self.assertEqual(list(grouped), [ref["id"] for ref in refs])
        self.assertEqual([frame.pts for frame in grouped.values()], [ref["pts"] for ref in refs])

    def test_production_missing_group_member_falls_back_to_exact_seek(self):
        source, refs = self.fixture()
        cache = original_frames.OriginalFrameCache()
        with patch.object(original_frames, "original_evidence_batch", return_value={}), patch.object(
                original_frames, "original_evidence", wraps=media.original_evidence) as single:
            results = original_frames.load_original_frames(source, refs[:2], cache=cache)
            self.assertEqual(single.call_count, 2)
        self.assertEqual(set(results), {ref["id"] for ref in refs[:2]})
        invalid = refs[0] | {"image": "invalid-indexed-hash"}
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            original_frames.load_original_frame(source, invalid, cache=cache)

    def test_production_cache_respects_source_changes_and_cancellation(self):
        source, refs = self.fixture()
        cache = original_frames.OriginalFrameCache()
        original_frames.load_original_frames(source, refs[:1], cache=cache)

        class Budget:
            def check(self):
                raise QueryStopped("Cancelled")

        with self.assertRaises(QueryStopped):
            original_frames.load_original_frames(source, refs[:1], cache=cache, budget=Budget())
        with Path(source["path"]).open("ab") as out:
            out.write(b"changed")
        with self.assertRaisesRegex(ValueError, "original video changed"):
            original_frames.load_original_frames(source, refs[:1], cache=cache)

    def test_incomplete_group_uses_only_exact_seek_and_rejects_wrong_identity(self):
        source, refs = self.fixture()
        pair = refs[:2]
        baseline, _ = extract_request(source, pair, "single", "A", None, lambda: False)
        with patch("scripts.original_frame_benchmark.extract_group", return_value={}):
            recovered, counts = extract_request(source, pair, "single", "B", None, lambda: False)
        self.assertEqual(recovered, baseline)
        self.assertEqual(counts["exact_seek_fallbacks"], 2)
        with self.assertRaises(ValueError):
            extract_request(source, [pair[0] | {"id": "wrong"}], "single", "B", None, lambda: False)

    def test_source_mutation_and_missing_media_block_cached_evidence(self):
        source, refs = self.fixture()
        cache = FrameCache(512 * 1024)
        extract_request(source, refs[:1], "single", "C", cache, lambda: False)
        with Path(source["path"]).open("ab") as out:
            out.write(b"changed")
        with self.assertRaises(ValueError):
            extract_request(source, refs[:1], "single", "C", cache, lambda: False)
        Path(source["path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            extract_request(source, refs[:1], "single", "C", cache, lambda: False)
        with self.assertRaises(Cancelled):
            extract_request(source, refs[:1], "single", "B", None, lambda: True)

    def test_cache_keys_isolate_source_stream_and_output_and_bound_payload(self):
        source = dict(id="source", fingerprint="fingerprint", path="local", size=1, mtime_ns=2, video_stream=0, origin=0)
        ref = dict(id="frame", time=30, pts=3, time_base="1/100")
        key = cache_key(source, ref, "native-rgb")
        self.assertNotEqual(key, cache_key(source | {"fingerprint": "new"}, ref, "native-rgb"))
        self.assertNotEqual(key, cache_key(source | {"video_stream": 1}, ref, "native-rgb"))
        self.assertNotEqual(key, cache_key(source, ref, "jpeg960-q88"))
        cache = FrameCache(7, entry_limit=2)
        item = Output(30, 3, "1/100", (1, 1), b"rgb")
        for i in range(3):
            cache.put(i, item)
        self.assertIsNone(cache.get(0))
        self.assertEqual(cache.bytes, 6)
        self.assertEqual(cache.evictions, 1)

    def test_in_flight_cancellation_does_not_publish_cache_entries(self):
        source, refs = self.fixture()
        cache = FrameCache(512 * 1024)
        callbacks = 0

        def cancelled():
            nonlocal callbacks
            callbacks += 1
            return callbacks >= 5

        with self.assertRaises(Cancelled):
            extract_request(source, refs[:2], "single", "C", cache, cancelled)
        self.assertEqual(cache.bytes, 0)
