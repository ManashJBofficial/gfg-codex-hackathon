from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.retrieval_baseline import Case, US, approved_cases, evidence_rows, resolve_cases, score, summarize, unsupported_local_operation


class RetrievalBaselineTests(unittest.TestCase):
    def setUp(self):
        self.source = {"id": "fixture", "duration": 100 * US}
        self.case = Case("moment", "sample.mp4", "video", "Where is the desk?", "moment", "visual_only",
                         ((20 * US, 24 * US),))

    def row(self, start, end, source="fixture", kind="frame", **ref):
        return dict(video_id=source, start=start * US, end=end * US, kind=kind,
                    evidence=[dict(id=f"{kind}-{start}", kind=kind, **ref)])

    def test_only_approved_shape_and_distinct_case_ids(self):
        row = dict(id="known", recording="sample.mp4", scope="video", question="Where is the desk?",
                   type="moment", modality="any", gold=[{"start_s": 20, "end_s": 24}])
        with TemporaryDirectory() as directory:
            file = Path(directory) / "questions.json"
            with self.assertRaisesRegex(ValueError, "Approved development questions are missing"):
                approved_cases(file)

            def write(data):
                file.write_text(json.dumps(data), encoding="utf-8")

            write([row])
            cases, _ = approved_cases(file)
            self.assertEqual(cases[0].gold, ((20 * US, 24 * US),))
            for data, message in (
                ([row, row], "duplicate case ID"),
                ([row | {"scope": "project"}], "source-aware gold schema"),
                ([row | {"status": "proposed"}], "unexpected"),
                ([row | {"type": "negative"}], "invalid gold list"),
                ([row | {"gold": [{"start_s": True, "end_s": 24}]}], "invalid gold time"),
                ([row | {"gold": [{"start_s": 30, "end_s": 24}]}], "invalid gold interval"),
            ):
                with self.subTest(message=message):
                    write(data)
                    with self.assertRaisesRegex(ValueError, message):
                        approved_cases(file)

    def test_provisional_data_is_unapproved_and_pairs_speech_with_auto(self):
        row = dict(id="proposal", recording="sample.mp4", scope="video", question="Where was it mentioned?",
                   type="moment", modality="speech_only", gold=[{"start_s": 4, "end_s": 5}],
                   status="unapproved", index_evidence=[{"excerpt": "private lead"}])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            path.write_text(json.dumps([row]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                approved_cases(path)
            speech, auto = approved_cases(path, provisional=True)[0]
            self.assertEqual((auto.id, auto.modality), ("proposal-auto", "any"))
            self.assertEqual((auto.question, auto.gold), (speech.question, speech.gold))

    def test_resolver_checks_current_member_duration_and_duplicate_filenames(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE TABLE source(id,path,fingerprint,duration,revision);
                CREATE TABLE project_video(project,source);
                INSERT INTO source VALUES ('fixture','C:/source/sample.mp4','a',25000000,1);
                INSERT INTO project_video VALUES ('library','fixture');
            """)
            self.assertEqual(resolve_cases(db, "library", [self.case])[0]["id"], "fixture")
            with self.assertRaisesRegex(ValueError, "not a member"):
                resolve_cases(db, "other", [self.case])
            db.execute("UPDATE source SET duration=21000000")
            with self.assertRaisesRegex(ValueError, "outside the source timeline"):
                resolve_cases(db, "library", [self.case])
            db.execute("INSERT INTO source VALUES ('second','C:/other/SAMPLE.MP4','b',25000000,1)")
            with self.assertRaisesRegex(ValueError, "2 matches"):
                resolve_cases(db, "library", [self.case])

    def test_ranks_cannot_pass_by_broad_overlap_wrong_source_or_wrong_modality(self):
        ranked = [self.row(0, 90), self.row(20, 24, source="other"), self.row(20, 24, kind="transcript"),
                  self.row(35, 36), self.row(40, 41), self.row(25, 27)]
        citations = [ranked[0], ranked[-1], ranked[2]]
        metrics = score(self.case, self.source, ranked, citations, {}, [])
        self.assertEqual([metrics[f"recall_at_{k}"] for k in (5, 10, 20)], [0, 1, 1])
        self.assertAlmostEqual(metrics["citation_interval_precision"], 1 / 3)
        self.assertFalse(metrics["source_scope_compliant"])
        self.assertFalse(metrics["modality_compliant"])
        self.assertEqual(score(self.case, self.source, None, citations, {}, [])["recall_at_5"], None)
        self.assertEqual(len(evidence_rows([ranked[-1], ranked[-1]])), 1)

    def test_exact_timing_requires_frame_identity_and_summaries_have_separate_coverage(self):
        exact = Case("exact", "sample.mp4", "video", "Show the desk at 0:20.", "exact_frame", "visual_only",
                     ((20 * US, 20 * US),))
        ref = self.row(20, 21, time=20 * US + 90_000, pts=200, time_base="1/10")
        self.assertTrue(score(exact, self.source, [], [ref], {}, [])["exact_frame_hit"])
        ref["evidence"][0]["time"] += 20_000
        self.assertFalse(score(exact, self.source, [], [ref], {}, [])["exact_frame_hit"])
        summary = Case("summary", "sample.mp4", "video", "What changed?", "summary", "any", ())
        self.assertEqual(score(summary, self.source, [], [self.row(1, 3), self.row(70, 73)], {}, [])["summary_thirds"],
                         [0, 2])

    def test_negative_must_abstain_and_execution_errors_do_not_count(self):
        case = Case("negative", "sample.mp4", "video", "Where is the desk?", "negative", "any", ())
        result = dict(outcome="insufficient_evidence", answer="No matching evidence.", claims=[], tools=["search"])
        good = score(case, self.source, [], [], result, [])
        self.assertTrue(good["abstained"])
        self.assertFalse(score(case, self.source, [], [], result, [{"reason": "deadline"}])["abstained"])
        self.assertFalse(score(case, self.source, [], [self.row(1, 2)], result, [])["abstained"])
        self.assertFalse(score(case, self.source, [], [], result | {"tools": []}, [])["abstained"])
        summary = summarize([dict(type="negative", elapsed_ms=i, failures=[], metrics=good) for i in range(1, 21)])
        self.assertEqual((summary["p50_ms"], summary["p95_ms"]), (10, 19))


    def test_end_to_end_counts_all_eligible_positives_and_requires_every_gold_interval(self):
        case = Case("two", "sample.mp4", "video", "Find both views.", "moment", "visual_only",
                    ((20 * US, 24 * US), (60 * US, 64 * US)))
        ranked = [self.row(20, 24), self.row(60, 64)]
        timeout = [{"reason": "deadline"}]
        failure = [{"reason": "RuntimeError"}]
        incomplete = [{"state": "not_indexed"}]

        def attempt(citations, errors=(), **status):
            unsupported = status.get("unsupported_operation")
            return dict(type="moment", elapsed_ms=25, failures=errors, **status,
                        metrics=score(case, self.source, ranked, citations, {}, errors, unsupported_operation=unsupported))

        rows = [
            attempt(ranked),
            attempt(ranked[:1]),
            attempt(ranked, timeout, timed_out=True),
            attempt(ranked, failure, execution_failed=True),
            attempt(ranked, incomplete, incomplete=True),
            attempt([], unsupported_operation="visual_occurrence_verification"),
        ]
        report = summarize(rows)
        self.assertEqual(report["recall_at_5"], {"mean": 1, "scored": 2})
        self.assertEqual(report["end_to_end_retrieval_success"], {"mean": 1 / 6, "scored": 6})
        self.assertEqual(report["completed_moment_attempts"], 2)
        for field in ("execution_failed", "timed_out", "incomplete"):
            self.assertEqual(report[field], {"count": 1, "rate": 1 / 6})
        self.assertEqual(report["unsupported_operations"],
                         {"count": 1, "by_reason": {"visual_occurrence_verification": 1}})

    def test_unsupported_operations_do_not_score_as_abstentions(self):
        negative = Case("negative", "sample.mp4", "video", "Is there a bell?", "negative", "visual_only", ())
        result = dict(outcome="insufficient_evidence", answer="No verified match.", claims=[], tools=["search"])
        for tool, required, reason in (
            ("search", ["visual"], "visual_negative_verification"),
            ("acoustic_event", [], "acoustic_event_verification"),
            ("occurrences", ["visual", "speech"], "visual_occurrence_verification"),
        ):
            with self.subTest(tool=tool):
                plan = {"tasks": ["search"], "execution": {"tool": tool, "required": required}}
                unsupported = unsupported_local_operation(negative, plan, ["search"])
                self.assertEqual(unsupported, reason)
                self.assertIsNone(score(negative, self.source, [], [], result, [],
                                        unsupported_operation=unsupported)["abstained"])
        speech = Case("speech", "sample.mp4", "video", "Was a bell mentioned?", "negative", "speech_only", ())
        self.assertIsNone(unsupported_local_operation(speech, {"tasks": ["occurrences"], "modalities": ["speech"]}, []))


    def test_ordinary_location_planning_preserves_the_callers_speech_permission(self):
        from backend.conversational import initial_planning

        question = "When did the technicians replace the circuit breaker?"
        for allowed in (True, False):
            with self.subTest(allowed=allowed):
                _, tool, _, _, search_speech = initial_planning(question, None, allowed)
                self.assertEqual(tool, "search")
                self.assertEqual(search_speech, allowed)
