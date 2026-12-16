"""Observation ranking regressions without a model or an original recording."""
from contextlib import closing
import json
import sqlite3
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from backend.indexed_lookup import indexed_findings


class IndexedLookupTests(TestCase):
    def test_variant_and_partial_matches_are_related_with_native_evidence(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE VIRTUAL TABLE search USING fts5(text,kind UNINDEXED,source UNINDEXED,ref UNINDEXED,start UNINDEXED);
                CREATE TABLE observation(id,source,start,end,body,model,context_key);
                CREATE TABLE event(id,source,start,end,body,model,claim);
            """)
            ref = {"id": "image", "kind": "frame", "time": 0}
            for oid,text in (("wrench", "A wrench lies on a workbench."),
                             ("pair", "Two red wrenches lie on the workbench."),
                             ("other", "A workbench has several screws.")):
                body = json.dumps({"environment": text, "evidence": [ref]})
                db.execute("INSERT INTO observation VALUES (?,'source',0,1000000,?,'fixture','active')", (oid,body))
                db.execute("INSERT INTO search VALUES (?,'observation','source',?,0)", (text,oid))
            source = {"id": "source", "context_version": "active"}
            with patch("backend.indexed_lookup.semantic_encoder", return_value=None):
                variant = indexed_findings(db, source, "Find the wrenches.", False)
                partial = indexed_findings(db, source, "Find the red wrenches on a crowded workbench.", False)
                unrelated = indexed_findings(db, source, "Find a bicycle past the workbench.", False)
            self.assertEqual([(row["id"], row["match"]) for row in variant],
                             [("pair", "direct"), ("wrench", "related")])
            self.assertEqual((partial[0]["id"], partial[0]["match"], partial[0]["verdict"], partial[0]["evidence"]),
                             ("pair", "related", "indexed", [ref]))
            self.assertEqual(unrelated, [])

    def test_single_generic_overlap_does_not_confirm_a_missing_subject(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE VIRTUAL TABLE search USING fts5(text,kind UNINDEXED,source UNINDEXED,ref UNINDEXED,start UNINDEXED);
                CREATE TABLE observation(id,source,start,end,body,model,context_key);
                CREATE TABLE event(id,source,start,end,body,model,claim);
                INSERT INTO observation VALUES ('other','source',0,1000000,
                    '{"environment":"Empty auditorium","evidence":[{"id":"image","kind":"frame"}]}','fixture','active');
                INSERT INTO search VALUES ('Empty auditorium','observation','source','other',0);
            """)
            with patch("backend.indexed_lookup.semantic_encoder", return_value=None):
                result = indexed_findings(db, {"id": "source", "context_version": "active"},
                                          "Find the violin in the auditorium.", False)
            self.assertEqual(result, [])

    def test_generic_retrieval_does_not_use_hardcoded_concept_aliases(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE VIRTUAL TABLE search USING fts5(text,kind UNINDEXED,source UNINDEXED,ref UNINDEXED,start UNINDEXED);
                CREATE TABLE observation(id,source,start,end,body,model,context_key);
                CREATE TABLE event(id,source,start,end,body,model,claim);
                CREATE TABLE observation_embedding(observation,model,vector);
            """)
            ref = {"id": "image", "kind": "frame", "time": 0}
            body = json.dumps({"environment": "A miner holds a luminous gem inside an underground chamber.",
                               "evidence": [ref]})
            db.execute("INSERT INTO observation VALUES ('other','source',0,1000000,?,'fixture','active')", (body,))
            db.execute("INSERT INTO search VALUES (?, 'observation', 'source', 'other', 0)",
                       ("A miner holds a luminous gem inside an underground chamber.",))
            model = Mock(id="mock")
            model.encode.side_effect = lambda phrases, query=False: np.tile(
                np.asarray([[1, 0]], dtype="<f4"), (len(phrases), 1))
            source = {"id": "source", "context_version": "active"}
            query = "Find glowing crystals in a cave."

            db.execute("INSERT INTO observation_embedding VALUES ('other',?,?)",
                       (model.id, np.asarray([0.35, 0.9367], dtype="<f4").tobytes()))
            with patch("backend.indexed_lookup.semantic_encoder", return_value=model):
                self.assertEqual(indexed_findings(db, source, query, False), [])

            db.execute("UPDATE observation_embedding SET vector=? WHERE observation='other'",
                       (np.asarray([0.8, 0.6], dtype="<f4").tobytes(),))
            with patch("backend.indexed_lookup.semantic_encoder", return_value=model):
                result = indexed_findings(db, source, query, False)
            self.assertEqual((result[0]["id"], result[0]["match"], result[0]["verdict"]),
                             ("other", "related", "indexed"))
