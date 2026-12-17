from threading import Event
import unittest

from backend.config import US
from backend.conversational import (converse, local_plan, objective_terms, semantic_layer, sequel_window, spoken_intentions,
                                    time_window, visual_condition, visual_discovery_request)
from backend.conversation_relevance import question_topics
from backend.evidence_plan import Operation
from test_product_reliability import Fixture


class TopicPrecedenceTests(unittest.TestCase):
    def test_scope_phrases_do_not_turn_topic_requests_into_overviews(self):
        for query in ("Find all discussions about the greenhouse across both recordings.",
                      "What did they say about the budget in all selected recordings?",
                      "Find every mention of the ferry across the project and include timestamps."):
            self.assertNotEqual(local_plan(query)[0]["tool"], "overview", query)
            self.assertNotIn("across", " ".join(question_topics(query, prefer_subjects=True)))

    def test_genuine_overviews_are_preserved(self):
        for query in ("Summarize both recordings.", "Give me an overview across all recordings.",
                      "Summarize the entire recording."):
            self.assertIn(local_plan(query)[0]["tool"], {"overview", "progression"}, query)

    def test_output_format_words_are_not_topics(self):
        topics = question_topics("Find all discussions about the greenhouse. Separate the results by recording and "
                                 "include timestamps.", prefer_subjects=True)
        self.assertEqual(topics, {"greenhouse"})


class AnchorTargetTests(unittest.TestCase):
    def test_eventual_outcome_searches_after_the_anchor_window(self):
        query = "Did they eventually repair the boat after talking about it during the first two minutes?"
        plan = local_plan(query)[0]
        self.assertEqual((plan["tool"], plan["part"], plan["seconds"]), ("temporal", "range", 120))
        self.assertEqual(plan["anchor_window"], [0, 120])
        self.assertIsNotNone(Operation.parse(plan, 1))

    def test_bounded_summaries_keep_their_window(self):
        plan = local_plan("Summarize the first ten minutes.")[0]
        self.assertEqual((plan["part"], plan["span_seconds"]), ("beginning", 600))
        self.assertNotIn("anchor_window", plan)

    def test_before_anchor_inside_a_range(self):
        text = "what did they prepare before the meeting between 10 and 12 minutes?"
        window = time_window(text)
        result = sequel_window(text, window)
        self.assertEqual((result["seconds"], result["span"], result["direction"]), (0, 600, "before"))


class VisualRoutingTests(unittest.TestCase):
    def test_visible_activity_discovery_is_not_speech(self):
        self.assertTrue(visual_discovery_request("Find moments where the cyclist was climbing a hill."))
        self.assertFalse(visual_discovery_request("Find moments where they talked about climbing."))

    def test_speech_conditioned_on_a_visible_state(self):
        self.assertEqual(visual_condition("What were they saying while the car was parked?"), "the car was parked")
        self.assertTrue(visual_condition("What did she talk about while underwater?").endswith("underwater"))
        self.assertIsNone(visual_condition("What did they say while talking to the guide?"))
        self.assertIsNone(visual_condition("What did they say about the guide?"))



class FollowUpTests(unittest.TestCase):
    def test_plural_demonstratives_continue_the_previous_topic(self):
        from backend.conversations import context_dependent_query

        self.assertTrue(context_dependent_query("Summarize those plans into a short checklist."))
        self.assertTrue(context_dependent_query("Which of these moments happened at night?"))
        self.assertFalse(context_dependent_query("Compare these recordings."))
        self.assertFalse(context_dependent_query("What plans did they discuss in this recording?"))

class PlanRetrievalTests(Fixture):
    def test_plan_scaffolding_does_not_restrict_topics(self):
        self.assertEqual(objective_terms("What plans did the players discuss in this recording? Include relevant evidence."), set())
        self.assertEqual(objective_terms("What did they plan for the greenhouse?"), {"greenhouse"})

    def test_spoken_intentions_are_retrieved_without_semantic_episodes(self):
        self.source("garden", duration=1200)
        self.speech("garden", 30, "We need to fix the greenhouse door before the frost arrives.")
        self.speech("garden", 400, "Lovely weather today, isn't it.")
        self.speech("garden", 700, "Next we will plant the tomato seedlings along the fence.")
        self.speech("garden", 1100, "Let's order more compost for the raised beds tomorrow.")
        self.ready()
        sources = {"garden": self.store.source("garden")}
        with self.store.connect() as db:
            rows = spoken_intentions(db, sources, ["garden"], set())
        self.assertEqual([row["start"] // US for row in rows], [30, 700, 1100])
        self.assertTrue(all(row["status"] == "spoken_plan" and row["evidence"][0]["kind"] == "transcript" for row in rows))
        self.assertFalse(semantic_layer(self.store, sources))
        result = converse(self.engine, self.project, None, "What plans did they discuss in this recording?", True, False,
                          Event(), persist=False)
        self.assertNotEqual(result.get("outcome"), "insufficient_evidence", result["answer"])
        cited = {row["start"] // US for row in result["findings"]}
        self.assertTrue(cited & {30, 700, 1100}, result["answer"])
        self.assertNotIn(400, cited)


if __name__ == "__main__":
    unittest.main()
