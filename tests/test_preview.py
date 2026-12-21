"""On-demand HLS previews for recordings WebView2 cannot decode directly."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import preview
from backend.app import create_app
from backend.config import DATA_ROOT, Settings, US

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=DATA_ROOT, prefix="preview-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "recording.mkv"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
            "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-preset", "ultrafast",
            "-x265-params", "log-level=error", "-c:a", "aac", "-shortest", str(self.video),
        ], check=True, timeout=60)

    def probe(self, path):
        return json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
        ]))

    def test_playlist_and_segment_are_browser_compatible_and_cached(self):
        info = self.probe(self.video)
        source = {
            "id": "preview-fixture", "path": str(self.video), "fingerprint": "fingerprint",
            "size": self.video.stat().st_size, "mtime_ns": self.video.stat().st_mtime_ns,
            "origin": 0, "duration": round(float(info["format"]["duration"]) * US),
            "streams": info["streams"],
            "video_stream": next(row["index"] for row in info["streams"] if row["codec_type"] == "video"),
        }
        playlist = preview.preview_playlist(source)
        self.assertIn("#EXTM3U", playlist)
        self.assertIn("#EXT-X-ENDLIST", playlist)
        self.assertIn("seg/0", playlist)
        self.assertIn("seg/1", playlist)
        self.assertNotIn("seg/2", playlist)
        self.assertIn("#EXT-X-TARGETDURATION:4", playlist)

        with patch("backend.preview.paths.data_root", return_value=self.root):
            segment = preview.preview_segment(source, self.video, 0)
            self.assertTrue(segment.is_relative_to(self.root / "media" / "preview"))
            self.assertGreater(segment.stat().st_size, 0)
            segment_info = self.probe(segment)
            video = next(row for row in segment_info["streams"] if row["codec_type"] == "video")
            audio = next(row for row in segment_info["streams"] if row["codec_type"] == "audio")
            self.assertEqual((video["codec_name"], video["pix_fmt"]), ("h264", "yuv420p"))
            self.assertEqual(audio["codec_name"], "aac")
            self.assertLess(abs(float(segment_info["format"]["start_time"])), 0.1)
            self.assertLess(float(segment_info["format"]["duration"]), 4.3)
            with patch("backend.preview.subprocess.run", side_effect=AssertionError("Segment should be cached")):
                self.assertEqual(preview.preview_segment(source, self.video, 0), segment)
            with self.assertRaises(IndexError):
                preview.preview_segment(source, self.video, 2)

    def test_api_serves_preview_playlist_and_segment(self):
        settings = replace(Settings(database=self.root / "preview.sqlite3", auto_index=False,
                                    ingest_reasoning=False, cloud_enabled=False, api_key=""),
                           decode_backend="cpu")
        with patch("backend.preview.paths.data_root", return_value=self.root), \
                TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            registered = client.post("/api/sources", json={"path": str(self.video)})
            self.assertEqual(registered.status_code, 202, registered.text)
            source_id = registered.json()["id"]
            playlist = client.get(f"/api/sources/{source_id}/preview/playlist.m3u8")
            self.assertEqual(playlist.status_code, 200, playlist.text)
            self.assertEqual(playlist.headers["content-type"].split(";")[0], "application/vnd.apple.mpegurl")
            self.assertIn("seg/0", playlist.text)
            segment = client.get(f"/api/sources/{source_id}/preview/seg/0")
            self.assertEqual(segment.status_code, 200, segment.text)
            self.assertEqual(segment.headers["content-type"], "video/mp2t")
            output = self.root / "served.ts"
            output.write_bytes(segment.content)
            info = self.probe(output)
            self.assertEqual(next(row["codec_name"] for row in info["streams"] if row["codec_type"] == "video"), "h264")
            self.assertEqual(client.get(f"/api/sources/{source_id}/preview/seg/9").status_code, 404)
            self.assertEqual(client.get("/api/sources/missing/preview/playlist.m3u8").status_code, 404)

    def test_playlist_requires_a_video_stream(self):
        with self.assertRaises(preview.PreviewError):
            preview.preview_playlist({"duration": US, "streams": [{"index": 0, "codec_type": "audio"}]})

    def test_tiny_trailing_remainder_is_folded_into_last_segment(self):
        source = {"duration": 8_023_000, "streams": [{"index": 0, "codec_type": "video", "codec_name": "hevc"}]}
        self.assertEqual(preview.segment_count(source), 2)
        playlist = preview.preview_playlist(source)
        self.assertIn("#EXT-X-TARGETDURATION:5", playlist)
        self.assertIn("#EXTINF:4.000000,", playlist)
        self.assertIn("#EXTINF:4.023000,", playlist)
        self.assertNotIn("seg/2", playlist)
