import os
import unittest
from unittest.mock import patch

from backend.app import StreamingMessage
from backend.config import Settings
from backend.conversational import LONGER_BUDGET_SECONDS, answer_limits, comparison_overview_route, local_plan


class HybridSynthesisRouteTests(unittest.TestCase):
    def test_default_query_budget_is_32_seconds(self):
        self.assertEqual(Settings().query_seconds, 32)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Settings.environment().query_seconds, 32)
        self.assertEqual(LONGER_BUDGET_SECONDS, 60)

    def test_explicit_whole_session_comparison_phrasings_match(self):
        sources = {"a": {}, "b": {}}
        queries = [
            "Compare what happens across both recordings and explain how the two sessions differ.",
            "Contrast the two recordings and their activities.",
            "How do the two recordings differ?",
            "Explain the differences between the two recordings.",
            "Day 7 versus Day 8: which activities happen?",
            "Compare Day 7 vs. Day 8.",
            "Compare the main events between both recordings.",
            "How does the first recording differ from the second?",
        ]
        for query in queries:
            with self.subTest(query=query):
                self.assertTrue(comparison_overview_route(query, sources, "overview"))

    def test_comparison_route_excludes_terminal_targeted_and_single_recording_cases(self):
        sources = {"a": {}, "b": {}}
        ending = "Compare the final minutes of Day 7 and Day 8: how does each session end?"
        self.assertFalse(comparison_overview_route(ending, sources, "overview"))
        plan = local_plan(ending)[0]
        self.assertEqual((plan["tool"], plan["part"]), ("temporal", "ending"))
        self.assertFalse(comparison_overview_route("Compare the final minutes of both recordings.", sources, "overview"))
        self.assertFalse(comparison_overview_route("Compare the two sessions.", {"a": {}}, "overview"))
        self.assertFalse(comparison_overview_route("Summarize this recording.", {"a": {}}, "overview"))
        targeted = "Which recording discusses making a conduit—Day 7 or Day 8?"
        self.assertFalse(comparison_overview_route(targeted, sources, "overview"))
        self.assertFalse(comparison_overview_route(targeted, sources, "speech"))
        self.assertFalse(comparison_overview_route(
            "Compare the conduit discussion across both recordings.", sources, "cross_comparison"))
        self.assertFalse(comparison_overview_route(
            "Compare the conduit discussion across both recordings.", sources, "speech"))

    def test_answer_limits_cap_multi_recording_broad_answers(self):
        self.assertEqual(answer_limits(True, False, "Summarize the entire recording.", 1), (20, 4400))
        self.assertEqual(answer_limits(True, False, "Summarize both recordings.", 2), (10, 2000))
        self.assertEqual(answer_limits(True, False, "Give me a short guide to both recordings.", 2), (4, 620))
        self.assertEqual(answer_limits(False, False, "Describe the ending.", 2), (12, 1550))
        self.assertEqual(answer_limits(True, True, "Give me five interesting video ideas.", 2), (10, 2000))

    def test_streaming_message_accepts_longer_budget_flag(self):
        message = StreamingMessage(text="Compare both recordings.", request_id="budget-flag-1",
                                   longer_budget=True)
        self.assertTrue(message.longer_budget)
        self.assertFalse(StreamingMessage(text="Summarize this.", request_id="budget-flag-2").longer_budget)
