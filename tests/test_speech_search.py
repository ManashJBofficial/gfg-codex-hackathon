"""Focused regression tests for local speech query expansion."""
import sqlite3
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from backend.audio_index import speech_findings, word_variants
from backend.conversational import review_claims


SCHEMA = """
CREATE VIRTUAL TABLE search USING fts5(
    text, kind UNINDEXED, source UNINDEXED, ref UNINDEXED, start UNINDEXED, end UNINDEXED
);
CREATE TABLE transcript (
    id TEXT PRIMARY KEY, source TEXT, track INTEGER, start INTEGER, end INTEGER, text TEXT
);
CREATE TABLE transcript_embedding (transcript TEXT, model TEXT, vector BLOB);
"""


class SpeechSearchTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.at = 0

    def add(self, ref, text):
        self.at += 1_000_000
        self.db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?)",
                        (ref, "source", 1, self.at, self.at + 500_000, text))
        self.db.execute("INSERT INTO search VALUES (?,?,?,?,?,?)",
                        (text, "transcript", "source", ref, self.at, self.at + 500_000))

    def test_request_instruction_words_do_not_drive_speech_matches(self):
        self.add("uses", "You will use two. Two only.")
        self.add("filter", "Do you know how to use the filter?")
        query = "When does someone say they defeated a dragon? Use only the transcript."
        self.assertEqual(speech_findings(self.db, "source", query), [])
        self.add("dragon", "The dragon was defeated near the bridge.")
        rows = speech_findings(self.db, "source", query)
        self.assertEqual([row["id"] for row in rows], ["dragon"])
        self.assertIn("dragon", rows[0]["answer"])

    def test_word_variants_cover_inflected_queries(self):
        expected = {
            "researched": "research",
            "roles": "role",
            "prepared": "prepare",
            "running": "run",
            "using": "use",
            "used": "use",
            "studied": "study",
            "watched": "watch",
            "boxes": "box",
        }
        for word, variant in expected.items():
            with self.subTest(word=word):
                self.assertIn(variant, word_variants(word))

    def test_word_variants_cover_restored_final_e_and_plural_forms(self):
        self.assertIn("dance", word_variants("dancing"))
        self.assertIn("notice", word_variants("noticed"))
        self.assertIn("irons", word_variants("iron"))
        self.assertEqual(word_variants("prepared"), {"prepared", "prepare"})

    def test_request_frames_do_not_override_distinctive_speech_terms(self):
        self.add("noise", "I cannot find my body either.")
        self.add("hide", "hide hide hide hide hide hide.")
        rows = speech_findings(
            self.db, "source",
            "Find the moment in either recording where someone repeatedly shouts 'hide' in panic.")
        self.assertEqual([row["id"] for row in rows], ["hide"])
        self.add("dance", "What was it like to get back to dance?")
        self.add("felt", "I felt like it was a good day.")
        self.add("felt2", "I felt like it was a long day.")
        self.add("felt3", "They felt like leaving.")
        rows = speech_findings(
            self.db, "source",
            "What did a performer say it felt like to return to dancing?")
        self.assertEqual(rows[0]["id"], "dance")

    def test_speech_search_matches_base_forms_and_ignores_pronouns(self):
        self.add("a", "The role was difficult to leave behind.")
        self.add("b", "Their decision was difficult.")
        self.add("c", "I prepare by rehearsing every morning.")

        rows = speech_findings(self.db, "source", "How did the panel talk about their roles?")
        self.assertEqual([row["id"] for row in rows], ["a"])

        rows = speech_findings(self.db, "source", "What did the speaker say about preparing?")
        self.assertEqual([row["id"] for row in rows], ["c"])

        rows = speech_findings(self.db, "source", "How did the speaker say they prepared?")
        self.assertEqual([row["id"] for row in rows], ["c"])

    def test_speech_search_ranks_two_topic_matches_ahead_of_one(self):
        self.add("a", "The period was difficult.")
        self.add("b", "We research the period for weeks.")
        self.add("c", "Their decision was difficult.")

        rows = speech_findings(self.db, "source", "What did the speaker say about the researched period?")
        self.assertEqual(rows[0]["id"], "b")
        self.assertEqual([row["id"] for row in rows], ["b", "a"])

    def test_suffixes_do_not_generate_unrelated_words(self):
        self.assertEqual(word_variants("news"), {"news"})
        self.assertEqual(word_variants("during"), {"during"})
        self.assertEqual(word_variants("prepared"), {"prepared", "prepare"})
        self.add("unrelated", "The new path will remain open.")
        self.add("exact", "The news arrived this morning.")
        self.assertEqual([row["id"] for row in speech_findings(self.db, "source", "news")], ["exact"])

    def test_repeated_forms_count_as_one_topic(self):
        self.add("forms", "I researched and research and researched the papers.")
        self.add("two", "We research the period together.")
        self.assertEqual(speech_findings(self.db, "source", "research researched period")[0]["id"], "two")

    def test_exact_terms_are_kept_before_suffix_expansions(self):
        others = " ".join(f"term{i}" for i in range(26))
        self.add("exact", "The zebras walked beside us.")
        self.assertEqual([row["id"] for row in speech_findings(self.db, "source", "researched " + others + " zebras")],
                         ["exact"])

    def test_targeted_speech_can_reserve_space_for_a_dense_only_passage(self):
        self.add("literal", "The artist is a well known violinist.")
        self.add("another", "The violinist returned next spring.")
        self.add("paraphrase", "She loosened the bow before packing up.")
        self.add("unrelated", "An electric fan cooled the office.")
        for ref, vector in (("paraphrase", [1, 0]), ("unrelated", [0, 1])):
            self.db.execute("INSERT INTO transcript_embedding VALUES (?,?,?)",
                            (ref, "mock", np.asarray(vector, dtype="<f4").tobytes()))
        model = Mock(id="mock")
        model.encode.return_value = np.asarray([[1, 0]], dtype="<f4")
        with patch("backend.audio_index.encoder", return_value=model):
            direct = speech_findings(self.db, "source", "What did the violinist do?", limit=2)
            hybrid = speech_findings(self.db, "source", "What did the violinist do?", limit=2, semantic_quota=1)
        self.assertEqual({row["id"] for row in direct}, {"literal", "another"})
        self.assertEqual(hybrid[0]["id"], direct[0]["id"])
        self.assertEqual((hybrid[1]["id"], hybrid[1]["match"]), ("paraphrase", "related"))

    def test_short_specific_exclamation_outranks_repeated_generic_mentions(self):
        for index in range(7):
            self.add(f"common-{index}", "Hallway hallway hallway again." if index == 0 else "Another hallway here.")
        self.add("short", "Obsidian!")
        self.add("filler", "Okay, yeah.")
        query = "When did we find obsidian in the hallway?"
        dense = Mock(id="fixture")
        dense.encode.return_value = np.asarray([[1, 0]], dtype="<f4")
        for model in (None, dense):
            with self.subTest(embeddings=model is not None), patch("backend.audio_index.encoder", return_value=model):
                if model:
                    self.db.execute("INSERT INTO transcript_embedding VALUES (?,?,?)",
                                    ("short", model.id, np.asarray([1, 0], dtype="<f4").tobytes()))
                for lexical_only in (False, True):
                    rows = speech_findings(self.db, "source", query, lexical_only=lexical_only)
                    self.assertEqual(rows[0]["id"], "short")
                    self.assertEqual(rows[0]["evidence"], [
                        dict(id="short", track=1, start=8_000_000, end=8_500_000, text="Obsidian!", kind="transcript")])
                    self.assertNotIn("filler", {row["id"] for row in rows})

    def test_native_speech_segments_rank_before_episode_summaries(self):
        from contextlib import nullcontext
        from backend.conversation_context import conversation_records, conversation_reply

        self.add("native", "They joke about handmade pots on the table.")
        self.add("other", "Unrelated hallway chatter.")
        self.db.execute("CREATE TABLE source(id TEXT, duration INTEGER)")
        self.db.execute("INSERT INTO source VALUES ('source', 3000000)")
        episode = {"start": 0, "end": 2_000_000, "title": "Pottery discussion",
                   "discussion": {"text": "Speakers work like handmade pottery and joke about their work.",
                                  "references": [{"kind": "transcript", "id": "other"}]}}

        class Store:
            def __init__(self, db):
                self.db = db

            def connect(self):
                return nullcontext(self.db)

            def multimodal(self, *args):
                return {"episodes": [episode]}

        store = Store(self.db)
        source = {"id": "source", "context_version": "active"}
        query = "When do they joke about handmade pots?"
        rows = conversation_records(store, source, query)
        self.assertEqual([row["kind"] for row in rows], ["transcript", "episode_discussion"])
        self.assertEqual(rows[0]["id"], "native")
        answer, selected = conversation_reply(rows, False)
        self.assertIn("handmade pots", answer)
        self.assertEqual(selected[0]["id"], "native")

    def test_packet_gap_is_not_an_answer_but_a_speakers_denial_can_be(self):
        aliases = {"E1": dict(video_id="source", id="one", answer="I did not remove the violin strings.")}
        draft = {"claims": [
            {"refs": ["E1"], "text": "The supplied excerpts do not establish how the bow was packed; they mention strings."},
            {"refs": ["E1"], "text": aliases["E1"]["answer"]},
        ]}
        invoke = Mock()
        claims, diagnostics, _ = review_claims(draft, aliases, {}, invoke, 0, None, targeted_speech=True)
        self.assertEqual([claim["text"] for claim in claims], [aliases["E1"]["answer"]])
        self.assertIn({"claim": 1, "reason": "non_answer"}, diagnostics)
        invoke.assert_not_called()

    def test_exact_extract_from_semantic_context_still_requires_relevance_review(self):
        row = dict(video_id="source", id="one", start=0, end=1, kind="transcript",
                   answer="She loosened the bow before packing up.", semantic_speech_candidate=True)
        draft = {"claims": [{"text": row["answer"], "refs": ["E1"]}]}
        reviewer = Mock(return_value={"verdicts": [{"claim": 1, "status": "off_topic"}]})
        claims, diagnostics, _ = review_claims(
            draft, {"E1": row}, {}, reviewer, 0, None, targeted_speech=True)
        self.assertEqual(claims, [])
        self.assertIn({"claim": 1, "reason": "off_topic"}, diagnostics)
        reviewer.assert_called_once()
