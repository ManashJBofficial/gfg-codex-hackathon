from unittest import TestCase
from unittest.mock import Mock, patch

from backend.config import US
from backend.conversational import local_plan, tool_records
from backend.production_planning import local_execution


class PlannerGeneralizationTests(TestCase):
    def test_short_adjective_does_not_route_editorial_discovery(self):
        for question in (
            "When does a performer describe turning a long take into a short introduction to their character?",
            "Give me a short overview of this recording.",
            "Why does the dough need a short rest?",
            "Give me a short summary of the discussion.",
        ):
            with self.subTest(question=question):
                self.assertNotEqual(local_plan(question)[0]["tool"], "discovery")
        for question in (
            "Pitch two shorts about decisive changes with a hook for each.",
            "Give me five interesting YouTube Shorts ideas from this footage, with timestamps and reasons.",
            "Suggest eleven short clips.",
        ):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "discovery")

    def test_ordinary_moment_requests_use_shared_retrieval_not_editorial_discovery(self):
        for question in (
            "Find the moment where the score changes.",
            "Show me the scene where the runner crosses the line.",
            "Find the moment where the speaker gets emotional.",
        ):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "search")
        self.assertEqual(local_plan("Find three moments worth including in a gameplay recap.")[0]["tool"], "discovery")

    def test_generic_visual_comparison_passes_only_the_user_query_to_general_ranking(self):
        query = "Compare the locations shown in both recordings."
        ranked_row = {"id": "kitchen", "video_id": "a", "start": 0, "end": US,
                      "kind": "ai_observation", "answer": "A chef stands at a counter.",
                      "evidence": [{"id": "frame-a", "kind": "frame", "time": 0}]}
        captured = []

        def rank(rows, durations, limit, rank_query):
            captured.append(rank_query)
            return [ranked_row], 1

        command = {"tool": "visual_comparison", "part": "none", "seconds": 0, "span_seconds": 0,
                   "video": 0, "query": query, "targets": [query]}
        sources = {"a": {"id": "a", "duration": 60 * US}}
        with patch("backend.conversational.discovery_pool", return_value=[]), \
                patch("backend.conversational.playable_rows", return_value=[]), \
                patch("backend.conversational.rank_shortlist", side_effect=rank):
            rows, _ = tool_records(Mock(), "library", command, sources, True, None, Mock(), Mock())
        self.assertEqual(captured, [query])
        self.assertEqual(rows, [ranked_row | {"comparison_target": query}])

    def test_test_derived_equipment_keyword_does_not_override_general_search(self):
        self.assertEqual(local_plan("What equipment is needed?")[0]["tool"], "search")
        self.assertEqual(local_plan("What tools are needed?")[0]["tool"], "search")
        self.assertEqual(local_plan("What equipment did they discuss?")[0]["tool"], "speech")

    def test_why_does_not_route_ordinary_questions_to_speech_only(self):
        for question in ("Why does the soup boil over?", "Why do they look worried?"):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "search")
        for question in ("Why did they say that?",
                         "What did the speaker say about the visible damage?"):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "speech")

    def test_objective_route_ignores_adjectival_finished_and_completed(self):
        for question in ("When does the finished dish appear?", "When does the completed dish appear?"):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "search")
        for question in ("What were they trying to accomplish?",
                         "Which earlier plans were completed later?",
                         "Did we finish the conduit?"):
            with self.subTest(question=question):
                self.assertEqual(local_plan(question)[0]["tool"], "relationships")

    def test_why_attempt_questions_do_not_route_to_an_unsupported_tool(self):
        for question in ("Why did the first attempt fail?", "Why did the initial approach work?"):
            with self.subTest(question=question):
                plan = local_plan(question)
                self.assertEqual(plan[0]["tool"], "search")

    def test_speech_inclusive_comparisons_are_not_forced_to_visual_only(self):
        sources = {"a": {"id": "a", "duration": 60 * US}, "b": {"id": "b", "duration": 60 * US}}
        for question in (
            "Compare the topics discussed in the two recordings.",
            "Compare the speakers in both recordings.",
            "Compare what the speakers say in both recordings.",
        ):
            with self.subTest(question=question):
                plan = local_plan(question)
                self.assertEqual(plan[0]["tool"], "cross_comparison")
                self.assertIsNone(local_execution(question, plan[0]["tool"], sources))
