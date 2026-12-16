from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from backend.config import DATA_ROOT, encode
from backend.conversations import coverage_snapshot
from backend.store import Store, add_text
from scripts.consolidate_catalogs import consolidate

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class CatalogConsolidationTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=DATA_ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.destination = Store(self.root / "library.sqlite3")

    def catalog(self, label, sid, *, fingerprint=None):
        store = Store(self.root / f"{label}.sqlite3")
        with store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                    visual_version,encoder,status,created)
                    VALUES (?,?,?,?,0,0,20,'[]',0,'visual','mock','complete','2026-10-15 00:00:00')""",
                       (sid, f"{sid}.mp4", fingerprint or sid, 10))
            db.execute("INSERT INTO project_video(project,source,position,recorded_on) VALUES ('library',?,1,'2026-10-15')",
                       (sid,))
            db.execute("INSERT INTO project(id,name) VALUES ('series-project',?)", (label,))
            db.execute("INSERT INTO project_video(project,source,position) VALUES ('series-project',?,1)", (sid,))
            db.execute("INSERT INTO image(hash,jpeg) VALUES ('shared',x'1234')")
            db.execute("INSERT INTO embedding(image,model,vector) VALUES ('shared','clip',x'01020304')")
            db.execute("INSERT INTO frame(id,source,time,pts,time_base,image,flags) VALUES (?,?,1,1,'1/1000','shared',1)",
                       (f"{sid}-frame", sid))
            db.execute("INSERT INTO transcript VALUES (?,?,1,2,8,'Indexed lantern speech','{}')", (f"{sid}-words", sid))
            db.execute("INSERT INTO transcript_embedding VALUES (?,'minilm',x'04030201')", (f"{sid}-words",))
            add_text(db, "transcript", sid, f"{sid}-words", 2, 8, "Indexed lantern speech")
            db.execute("INSERT INTO knowledge_source VALUES (?)", (sid,))
            db.execute("INSERT INTO knowledge_item VALUES (?,?, 'transcript',2,8,'Indexed lantern speech','{}',1)",
                       (f"{sid}-knowledge", sid))
            db.execute("INSERT INTO project_knowledge_seen VALUES ('library',?,?)", (sid, f"{sid}-knowledge"))
            db.execute("INSERT INTO conversation(id,project,name,scope,video_ids,include_speech) "
                       "VALUES ('chat','library',?,'project','[]',1)", (label,))
            snapshot = coverage_snapshot(db, dict(project="library", scope="project", video_ids=[]))
            refs = dict(citations=[dict(video_id=sid, evidence=[dict(id=f"{sid}-words", kind="transcript")])])
            db.execute("INSERT INTO conversation_turn(conversation,turn,user_text,assistant,snapshot) VALUES ('chat',1,?,?,?)",
                       ("Find speech", encode(refs), encode(snapshot)))
            db.execute("INSERT INTO consent VALUES (?,?, 'scope','[\"transcripts\"]')", (sid, fingerprint or sid))
            db.execute("INSERT INTO workspace_cloud_consent VALUES (1,'remote','https://example.com','alias','version','[\"context\"]')")
        return store.path, snapshot

    def test_dry_run_transactional_merge_and_idempotence(self):
        series, first_snapshot = self.catalog("series", "a")
        roundtable, second_snapshot = self.catalog("roundtable", "b")
        with Store(series).connect() as db:
            db.execute("""INSERT INTO conversation_stream_request(conversation,request_key,digest,payload,state)
                          VALUES ('chat','failed-test','digest','{}','failed')""")
            db.execute("INSERT INTO conversation_failure_diagnostics VALUES ('chat','failed-test',?)",
                       (encode({"failures": [{"phase": "synthesis", "reason": "deadline"}]}),))
        with Store(roundtable).connect() as db:
            db.execute("DROP TABLE conversation_failure_diagnostics")
        catalogs = [("series", series), ("roundtable", roundtable)]
        digests = {path: sha256(path.read_bytes()).digest() for _, path in catalogs}
        plan = consolidate(self.destination.path, catalogs)
        self.assertEqual([entry["state"] for entry in plan["catalogs"]], ["merged", "merged"])
        self.assertEqual(self.destination.sources(), [])
        report = consolidate(self.destination.path, catalogs, apply=True, backup_dir=self.root / "backups")
        self.assertEqual(Store(Path(report["backup"])).sources(), [])
        projects = [entry["remapped"]["projects"]["library"] for entry in report["catalogs"]]
        self.assertEqual(len(set(projects)), 2)
        with self.destination.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM consent").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM workspace_cloud_consent").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM image").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM transcript_embedding").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT vector FROM embedding").fetchone()[0], b"\x01\x02\x03\x04")
            self.assertEqual([row[0] for row in db.execute("SELECT ref FROM search WHERE search MATCH 'lantern' ORDER BY ref")],
                             ["a-words", "b-words"])
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            failure = db.execute("""SELECT c.project,d.body FROM conversation_failure_diagnostics d
                                    JOIN conversation c ON c.id=d.conversation""").fetchone()
            self.assertEqual(tuple(failure), (projects[0], encode({"failures": [
                {"phase": "synthesis", "reason": "deadline"}]})))
            for project, expected in zip(projects, (first_snapshot, second_snapshot), strict=True):
                self.assertEqual(coverage_snapshot(db, dict(project=project, scope="project", video_ids=[])), expected)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM conversation_turn t JOIN conversation c "
                                            "ON t.conversation=c.id WHERE c.project=?", (project,)).fetchone()[0], 1)
        again = consolidate(self.destination.path, catalogs, apply=True, backup_dir=self.root / "backups")
        self.assertEqual([entry["state"] for entry in again["catalogs"]], ["already_imported", "already_imported"])
        self.assertEqual({path: sha256(path.read_bytes()).digest() for _, path in catalogs}, digests)

    def test_duplicate_identity_conflict_rolls_back_both_catalogs(self):
        first, _ = self.catalog("series", "a")
        second, _ = self.catalog("roundtable", "b", fingerprint="a")
        with self.assertRaisesRegex(ValueError, "different source IDs"):
            consolidate(self.destination.path, [("series", first), ("roundtable", second)],
                        apply=True, backup_dir=self.root / "backups")
        self.assertEqual(self.destination.sources(), [])
        with self.destination.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM search").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM project").fetchone()[0], 1)

    def test_identical_source_identity_is_shared_across_imported_projects(self):
        first, _ = self.catalog("series", "a")
        second, _ = self.catalog("roundtable", "a")
        report = consolidate(self.destination.path, [("series", first), ("roundtable", second)],
                             apply=True, backup_dir=self.root / "backups")
        self.assertEqual(report["catalogs"][1]["inserted"]["source"], 0)
        with self.destination.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM frame").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM search").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM project_video WHERE source='a'").fetchone()[0], 4)

    def test_active_destination_consent_blocks_inheritance(self):
        first, _ = self.catalog("series", "a")
        with self.destination.connect() as db:
            db.execute("INSERT INTO workspace_cloud_consent VALUES (1,'remote','https://example.com','alias','version','[\"context\"]')")
        with self.assertRaisesRegex(ValueError, "Revoke the destination workspace grant"):
            consolidate(self.destination.path, [("series", first)])
        self.assertEqual(self.destination.sources(), [])
