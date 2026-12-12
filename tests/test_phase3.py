from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from backend.config import DATA_ROOT, ROOT, US
from backend.context import observation_starts
from backend.intent import interpret, polar_question, requested_clock, scene_confirmation, searched_scope, unresolved_uncertainty
from backend.media import Frame
from backend.query import TRANSITION_TERMS, SPEECH_TERMS
from backend.store import Store, save_frames


class PhaseThreeTests(unittest.TestCase):
    def test_query_intents_and_merged_inspected_scope(self):
        cases = [
            ("Where is a wooden chest?", "scene", None),
            ("When does the player open the door?", "action", None),
            ("What is visible before the doorway?", "relative", "before"),
            ("What happens after the large map appears?", "relative", "after"),
            ("Give me a summary of the full video.", "summary", None),
            ("What did the speaker say?", "speech", None),
        ]
        for question, kind, direction in cases:
            with self.subTest(question=question):
                intent = interpret(question, TRANSITION_TERMS, SPEECH_TERMS)
                self.assertEqual((intent.kind, intent.direction), (kind, direction))
        intervals = [{"candidate": {"start": a * US, "end": b * US}} for a, b in [(0, 8), (4, 12), (0, 8), (20, 28)]]
        result = searched_scope(intervals, {"duration": 40 * US}, 30 * US)
        self.assertEqual(result["candidate_count"], 3)
        self.assertEqual(result["inspected_core_us"], 20 * US)
        self.assertEqual(result["visual_indexed_us"], 30 * US)

    def test_polar_presence_and_clock_reference_are_explicit(self):
        self.assertTrue(polar_question("Does a visible marker appear?"))
        self.assertFalse(polar_question("Where is the visible marker?"))
        self.assertIsNone(scene_confirmation("Where is the violet marker?"))
        self.assertEqual(scene_confirmation("Where can I see a marker and a doorway?"), "joint-state-confirm-v1")
        self.assertTrue(unresolved_uncertainty("The image is not clear enough to confirm a match."))
        self.assertEqual(requested_clock("Near 56:00 what is visible?"), 3360 * US)
        self.assertEqual(requested_clock("What is visible around 1:05:37?"), 3937 * US)
        self.assertIsNone(requested_clock("The offset is 1:05 in the notes."))

    def test_partial_observation_budget_spans_source(self):
        self.assertEqual(list(observation_starts(95, 30)), [0, 30, 60, 90])
        self.assertEqual(list(observation_starts(95, 30, 3)), [0, 30, 90])
        self.assertEqual(list(observation_starts(95, 30, 1)), [0])

    def test_legacy_schema_readable_and_new_storage_keeps_native_refs(self):
        workspace = DATA_ROOT
        workspace.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=workspace) as directory:
            path = Path(directory) / "legacy.sqlite3"
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript(
                    "CREATE TABLE image(hash TEXT PRIMARY KEY,jpeg BLOB NOT NULL);"
                    "CREATE TABLE embedding(image TEXT REFERENCES image,model TEXT,vector BLOB NOT NULL,"
                    "PRIMARY KEY(image,model));"
                )
                db.execute("INSERT INTO image VALUES (?,?)", ("old", b"old-jpeg"))
                db.execute("INSERT INTO embedding VALUES (?,?,?)", ("old", "clip", np.ones(4, dtype="<f4").tobytes()))
            store = Store(path)
            asset = {"id": "asset", "encoder": "clip"}
            stream = BytesIO()
            Image.new("RGB", (960, 540), (20, 80, 40)).save(stream, "JPEG")
            jpeg = stream.getvalue()
            digest = sha256(jpeg).hexdigest()
            new = Frame("n1", 45, 7, "1/30000", digest, jpeg, 1)
            repeated = Frame("n2", 78, 8, "1/30000", digest, jpeg, 1)
            with store.connect() as db:
                db.execute("""INSERT INTO source (id,path,fingerprint,size,mtime_ns,origin,duration,
                           streams,video_stream,visual_version,encoder) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                           ("asset", "fixture", "revision", 1, 0, 0, 100, "[]", 0, "new", "clip"))
                save_frames(db, asset, [new, repeated], {digest: np.ones(4, dtype="<f2").tobytes()})
                old = db.execute("SELECT dtype FROM embedding WHERE image='old'").fetchone()
                self.assertEqual(old[0], "f32")
                frame = db.execute("SELECT * FROM frame ORDER BY time").fetchall()
                self.assertEqual([(row["pts"], row["time_base"], row["image"]) for row in frame],
                                 [(7, "1/30000", digest), (8, "1/30000", digest)])
                saved = db.execute("SELECT jpeg,is_thumbnail FROM image WHERE hash=?", (digest,)).fetchone()
                self.assertEqual(saved["is_thumbnail"], 1)
                with Image.open(BytesIO(saved["jpeg"])) as image:
                    self.assertEqual(image.size, (320, 180))
                self.assertEqual(db.execute("SELECT length(vector),dtype FROM embedding WHERE image=?",
                                            (digest,)).fetchone()[:], (8, "f16"))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM image WHERE hash=?", (digest,)).fetchone()[0], 1)
