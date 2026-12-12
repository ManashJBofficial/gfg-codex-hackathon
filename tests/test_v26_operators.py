from unittest import TestCase

from backend.config import US
from backend.conversational import (answer_limits, local_plan, passage_terms,
                                    reciprocal_action, source_range)
from backend.evidence_plan import project_comparison
from backend.reaction_verification import omit_unrequested_reading


class V26OperatorTests(TestCase):
    def test_speech_passage_detects_repeated_action_by_two_subjects(self):
        terms = passage_terms("alternating hits")
        self.assertTrue(reciprocal_action("You hit it and come back. I hit it after that.", terms))
        self.assertFalse(reciprocal_action("We take turns. You hit it. I look outside.", terms))
        terms = passage_terms("taking turns stirring")
        self.assertTrue(reciprocal_action("You stir the mixture, then I stir while you prepare the bowl.", terms))

    def test_late_warning_keeps_source_and_ending_constraints(self):
        plan = local_plan("What warning was given late in the second session?")
        self.assertEqual((plan[0]["tool"], plan[0]["part"], plan[0]["video"]), ("temporal", "ending", 2))
        self.assertEqual(source_range(plan[0], {"duration": 300 * US}, None), (240 * US, 300 * US))

    def test_requested_artifact_remains_distinct_from_its_subject(self):
        self.assertEqual(local_plan("Give me a short guide to the range of topics in the interview.")[0]["tool"],
                         "overview")
        self.assertLess(answer_limits(True, False, "Give me a short guide.")[0],
                        answer_limits(True, False, "Summarize the entire recording.")[0])
        self.assertEqual(local_plan("Propose a two-clip comparison of how the sessions close.")[0]["tool"],
                         "discovery")
        self.assertEqual(local_plan("Find an indoor scene in one video and an outdoor scene in the other.")[0]["tool"],
                         "visual_comparison")

    def test_unrequested_label_is_removed_without_removing_the_object(self):
        shown = 'A worker points to a small label reading "MAIN CONTROL" next to an illuminated panel.'
        self.assertEqual(omit_unrequested_reading(shown),
                         "A worker points to a small label next to an illuminated panel.")

    def test_causal_and_identity_subjects_remain_independent(self):
        self.assertEqual(project_comparison(
            "Do the recordings show that the outage discussed in the first session led to the late shipment?"),
            ("causal", ("the outage discussed in the first session", "the late shipment")))
        self.assertEqual(project_comparison(
            "Were the samples in the two laboratory shots confirmed to be the same object?"),
            ("identity", ("the samples in laboratory shots",)))
        self.assertEqual(project_comparison(
            "How do the final slides of the two recordings differ?"), ("ending", ("the final slides",)))
