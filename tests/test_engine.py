import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, ROOT, Settings, US
from backend.context import Packet
from backend.media import ANCHOR, CHANGE, evidence_packet, register_metadata, sample_chunks
from backend.reasoner import InvalidModelOutput, Reasoner, conforms
from backend.retrieval import Timeline, fuse, lexical_ranks, reformulate
from backend.store import Store


class TimelineTests(unittest.TestCase):
    def test_reformulations_keep_the_action_and_entity_forms(self):
        query = "Did the player fight a crocodile by the beach?"
        self.assertEqual(reformulate(query), [query, "player fight crocodile beach", "crocodile beach"])

    def test_temporal_fusion_deduplicates_and_preserves_visual_candidates(self):
        timeline = Timeline(40 * US)
        ranked = fuse({
            "visual": {0: 1, 1: 2, 4: 3, 6: 4, 8: 5},
            "transcript": {1: 1, 4: 2},
            "keyword": {1: 1, 4: 1},
        }, timeline, limit=3)
        self.assertEqual(ranked[0]["start"], 4 * US)
        self.assertTrue(any(item["ranks"].keys() == {"visual"} for item in ranked))
        near_duplicates = Timeline(24 * US)
        near_duplicates.windows = [(0, 8 * US), (2 * US, 10 * US), (8 * US, 16 * US)]
        repeated = fuse({"visual": {0: 1, 1: 1, 2: 2}}, near_duplicates)
        self.assertEqual([item["start"] for item in repeated], [0, 8 * US])
        distinct = fuse({"visual": {0: 1, 1: 2}}, timeline)
        self.assertEqual([item["start"] for item in distinct], [0, 4 * US])

    def test_fts_channels_and_safe_query_terms(self):
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.executescript((ROOT / "backend/schema.sql").read_text(encoding="utf-8"))
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,
                          streams,video_stream,visual_version,encoder,context_version)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                       ("a", "fixture", "media", 0, 0, 0, 24 * US, "[]", 0, "visual", "encoder", "active"))
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       ("obs", "a", 0, 4 * US, "{}", "fixture", "active"))
            db.executemany("INSERT INTO search VALUES (?,?,?,?,?,?)", [
                ("blue tent campfire", "observation", "a", "obs", 0, 4 * US),
                ("someone says blue tent", "transcript", "a", "words", 11 * US, 15 * US),
                ("blue tent collapses", "event", "b", "event", 12 * US, 20 * US),
            ])
            timeline = Timeline(24 * US)
            self.assertEqual(lexical_ranks(db, "a", ['blue "tent"'], timeline, "observation"), {0: 1})
            self.assertEqual(set(lexical_ranks(db, "a", ['"blue" tent'], timeline, "transcript")), {1, 2, 3})
            self.assertFalse(lexical_ranks(db, "a", ["blue tent"], timeline, "event"))


class MediaAndAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = DATA_ROOT
        scratch.mkdir(exist_ok=True)
        cls.temp = TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.video = cls.root / "two-colors.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
            "color=red:size=160x90:rate=10:duration=2",
            "-f", "lavfi", "-i", "color=blue:size=160x90:rate=10:duration=2",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
            "-an", "-c:v", "libx264", "-movflags", "+faststart", str(cls.video),
        ], check=True)

    def test_pts_coverage_change_and_deduplication(self):
        asset, stream, _ = register_metadata(self.video)
        chunks = list(sample_chunks(asset, stream, 0, 2 * US, 250_000, 0.03))
        records = [frame for _, _, frames in chunks for frame in frames]
        unique = {frame.id: frame for frame in records}
        anchored = [frame for frame in records if frame.flags & ANCHOR]
        self.assertEqual([frame.at for frame in anchored], [0, US, 2 * US, 3 * US])
        self.assertTrue(any(frame.at == 2 * US and frame.flags & CHANGE for frame in records))
        self.assertEqual(len({frame.image for frame in unique.values()}), 2)
        self.assertGreater(len(unique), 2)
        resumed = list(sample_chunks(asset, stream, 2 * US, 2 * US, 250_000, 0.03))
        self.assertEqual([frame.id for frame in chunks[-1][2]], [frame.id for frame in resumed[0][2]])

    def test_positive_container_origin_maps_to_original_pts(self):
        video = self.root / "offset.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(self.video), "-c", "copy",
            "-output_ts_offset", "2", str(video),
        ], check=True)
        asset, stream, _ = register_metadata(video)
        first = evidence_packet(asset, stream, 0, US, 4)[0]
        self.assertGreaterEqual(asset.origin, 2 * US)
        self.assertEqual(first.at, 0)
        self.assertGreater(first.pts, 0)

    def test_original_range_persistent_anchors_and_resume(self):
        settings = Settings(database=self.root / "api.sqlite3", chunk_seconds=2,
                            reasoner_url="http://127.0.0.1:1/v1")
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            response = client.post("/api/sources", json={"path": str(self.video)})
            self.assertEqual(response.status_code, 202, response.text)
            source_id = response.json()["id"]
            media_path = f"/api/sources/{source_id}/media"
            payload = client.get(media_path, headers={"Range": "bytes=5-31"})
            self.assertEqual(payload.status_code, 206)
            self.assertEqual(payload.content, self.video.read_bytes()[5:32])
            self.assertEqual(client.get(media_path, headers={"Origin": "https://example.invalid"}).status_code, 403)
            source = self.wait_until_indexed(client, source_id)
            self.assertEqual(source["audio_status"], "silent")
            self.assertTrue(source["search_ready"])
            self.assertFalse(source["context_ready"])
            self.assertEqual(source["coverage"]["anchors"], 4)

        store = Store(settings.database)
        with store.connect() as db:
            embedding_count = db.execute("SELECT COUNT(*) FROM embedding").fetchone()[0]
            self.assertEqual(embedding_count, 2)
            row = db.execute("SELECT id FROM frame WHERE time=2000000").fetchone()
            frame_id = row["id"]
            db.execute("DELETE FROM chunk WHERE source=? AND start=?", (source_id, 2 * US))
            db.execute("UPDATE source SET status='indexing' WHERE id=?", (source_id,))
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            resumed = self.wait_until_indexed(client, source_id)
            self.assertEqual(resumed["coverage"]["anchors"], 4)
            self.assertEqual(resumed["fingerprint"], source["fingerprint"])
            self.assertEqual(client.get("/api/evidence/" + frame_id).content[:3], b"\xff\xd8\xff")
            with store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM embedding").fetchone()[0], embedding_count)

    def wait_until_indexed(self, client, source_id):
        for _ in range(120):
            response = client.get(f"/api/sources/{source_id}").json()
            self.assertNotEqual(response["status"], "error", response.get("visual_error"))
            if response["status"] == "complete" and response["audio_status"] == "silent":
                return response
            time.sleep(0.1)
        self.fail("Index did not complete within 12 seconds.")

    def test_evidence_schema_rejects_unknown_ids(self):
        asset, stream, _ = register_metadata(self.video)
        frames = evidence_packet(asset, stream, 0, US, 4)
        packet = Packet(frames, [])
        self.assertTrue(conforms(["F01", "F02"], packet.schema()))
        self.assertFalse(conforms(["F80"], packet.schema()))
        with self.assertRaises(InvalidModelOutput):
            packet.references(["F80"])
        self.assertEqual(packet.references(["F01", "F01"])[0]["id"], frames[0].id)

    def test_cloud_requires_source_version_endpoint_and_modalities(self):
        settings = Settings(database=self.root / "cloud.sqlite3",
                            provider="openai-compatible", cloud_enabled=True, reasoner_url="https://example.invalid/v1",
                            reasoner_model="test-configuration", reasoner_version="revision", api_key="test")
        store = Store(settings.database)
        reasoner = Reasoner(settings, store)
        self.addCleanup(reasoner.close)
        source = {"id": "a", "fingerprint": "media-sha"}
        with self.assertRaises(ConfigurationError):
            reasoner.authorize(source, {"frames", "context"})
        with store.connect() as db:
            db.execute("""INSERT INTO source (id,path,fingerprint,size,mtime_ns,origin,duration,
                       streams,video_stream,visual_version,encoder) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                       ("a", "unused", "media-sha", 1, 0, 0, 1, "[]", 0, "v", "m"))
            db.execute("INSERT INTO consent VALUES (?,?,?,?)",
                       ("a", "media-sha", settings.model_scope, json.dumps(["frames", "context"])))
        reasoner.authorize(source, {"frames", "context"})
        with self.assertRaises(ConfigurationError):
            reasoner.authorize(source, {"frames", "transcripts"})
        with self.assertRaises(ConfigurationError):
            reasoner.authorize({"id": "a", "fingerprint": "changed"}, {"frames"})
        with self.assertRaises(ConfigurationError):
            Settings(reasoner_url="http://example.invalid/v1")


if __name__ == "__main__":
    unittest.main()
