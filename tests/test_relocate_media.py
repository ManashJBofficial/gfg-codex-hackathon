from contextlib import closing
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import relocate_media as relocation


class RelocationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=relocation.ROOT / "runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.db = self.root / "series.sqlite3"
        self.backup = self.root / "runtime/relocation/series-before.sqlite3"
        self.old = self.root / "old"
        self.new = self.root / "new"
        self.new.mkdir()
        self.new_file = self.new / "clip.mp4"
        self.new_file.write_bytes(b"fixture-media")
        self.original = dict(id="source", path=str(self.old / self.new_file.name),
                             fingerprint=sha256(b"fixture-media").hexdigest(), size=13, mtime_ns=1)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE source (id TEXT PRIMARY KEY,path TEXT,fingerprint TEXT,size INTEGER,mtime_ns INTEGER)")
            db.execute("CREATE TABLE consent (source TEXT PRIMARY KEY,modalities TEXT)")
            db.execute("INSERT INTO consent VALUES ('source','frames')")
            db.execute("INSERT INTO source VALUES (:id,:path,:fingerprint,:size,:mtime_ns)", self.original)
        patches = (patch.object(relocation, "ROOT", self.root), patch.dict(relocation.CATALOGS, series=self.db))
        for override in patches:
            override.start()
            self.addCleanup(override.stop)

    def call(self, action):
        return relocation.run(SimpleNamespace(action=action, catalog="series", backup=self.backup,
                                              old_root=PureWindowsPath(self.old), new_root=self.new))

    def source(self, database=None):
        with closing(relocation.open_db(database or self.db, "ro")) as db:
            return relocation.registry(db)["source"]

    def test_verify_backup_and_path_only_rollback(self):
        self.assertEqual(self.call("inspect")["paths"][0]["state"], "ready")
        self.assertEqual(self.source(), self.original)
        self.assertFalse(self.backup.exists())
        self.assertEqual(self.call("apply")["state"], "applied")
        self.assertEqual(self.source(), self.original | {"path": str(self.new_file),
                                                         "mtime_ns": self.new_file.stat().st_mtime_ns})
        self.assertEqual(self.source(self.backup), self.original)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE consent SET modalities='context'")
        self.assertEqual(self.call("rollback")["state"], "rolled_back")
        self.assertEqual(self.source(), self.original)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT modalities FROM consent").fetchone()[0], "context")

    def test_same_size_wrong_contents_block_all_updates(self):
        self.new_file.write_bytes(b"wrong-content")
        self.assertEqual(self.call("apply")["state"], "blocked")
        self.assertEqual(self.source(), self.original)
        self.assertFalse(self.backup.exists())

    def test_rollback_refuses_an_intervening_source_change(self):
        self.call("apply")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE source SET mtime_ns=2 WHERE id='source'")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.call("rollback")
        self.assertEqual(self.source()["mtime_ns"], 2)
