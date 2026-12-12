"""Plan contract and source-boundary regressions."""
import unittest

from backend.conversational import local_plan, tool_records
from unittest.mock import Mock
from backend.evidence_plan import Operation, QueryPlan, project_comparison
from backend.retrieval import narrow_visual_pool
from backend.source_units import build_unit


class EvidencePlanTests(unittest.TestCase):
    def test_natural_paraphrases_preserve_task_subject_and_time(self):
        expected = [
            ("Compare the displays visible near the ends of the two recordings.", "cross_comparison", "none"),
            ("Contrast the final views across both videos.", "cross_comparison", "none"),
            ("Which session mentions navigation, and which discusses shelter?", "cross_comparison", "none"),
            ("What was written at around 2:15?", "temporal", "clock"),
            ("Where does a speaker explain the budget?", "speech", "none"),
            ("What does this operator do around 3:55?", "temporal", "clock"),
        ]
        for question,task,period in expected:
            with self.subTest(question=question):
                plan=QueryPlan.build(local_plan(question),["a","b"],question,[],None,True,3)
                self.assertEqual((plan.operations[0].tool,plan.operations[0].part),(task,period))
                self.assertEqual(plan.sources,("a","b"))
        self.assertEqual(project_comparison(expected[0][0])[0],"ending")
        self.assertEqual(project_comparison(expected[2][0])[1],("mentions navigation","discusses shelter"))

    def test_bad_remote_operations_do_not_change_execution_scope(self):
        op=dict(tool="temporal",query="Find audio",part="clock",seconds=60,span_seconds=0,video=3)
        self.assertIsNone(Operation.parse(op,2))
        self.assertIsNone(Operation.parse(op | {"video":2,"seconds":True},2))
        self.assertIsNone(Operation.parse(op | {"video":2,"seconds":10**9},2))
        self.assertIsNone(Operation.parse(op | {"video":2,"part":"none"},2))

    def test_required_comparison_sources_and_primary_lanes(self):
        requests=local_plan("Which session mentions navigation, and which discusses shelter?")
        plan=QueryPlan.build(requests,["a","b"],"subject",[],None,True,2)
        self.assertEqual(plan.sufficiency([],limited=True),"budget_exhausted")
        one=dict(video_id="a",comparison_target="mentions navigation",evidence=[{"id":"native-a"}])
        two=dict(video_id="b",comparison_target="discusses shelter",evidence=[{"id":"native-b"}])
        self.assertEqual(plan.sufficiency([one]),"insufficient")
        self.assertEqual(plan.sufficiency([one,two]),"evidence_available")
        pool=[dict(start=0,end=8,ranks={"visual":1}),dict(start=1,end=9,ranks={"ocr":1}),
              dict(start=30,end=38,ranks={"semantic":1})]
        self.assertEqual([row["start"] for row in narrow_visual_pool(pool,2)],[1,30])

    def test_cross_dispatch_accepts_a_current_optional_anchor(self):
        command=local_plan("Compare the displays near the ends of the two recordings.")[0]
        self.assertEqual(tool_records(Mock(),"project",command,{},True,None,Mock(),Mock()),([],[]))

    def test_source_unit_beats_are_attached_to_native_intervals(self):
        unit=list(build_unit("a",[
            dict(id="x",track=1,start=0,end=4_000_000,text="I remember walking away from the empty village."),
            dict(id="y",track=1,start=4_200_000,end=8_000_000,text="But then a storm blocked the last ferry.")
        ]))[0]
        self.assertEqual(unit["kind"],"source_utterances")
        self.assertNotIn("episode_start",unit)
        self.assertEqual({beat["id"] for beat in unit["source_beats"]},{"x","y"})
        self.assertTrue(all(unit["start"]<=beat["start"]<beat["end"]<=unit["end"] for beat in unit["source_beats"]))
