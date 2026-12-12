import json
from sqlite3 import connect, Row
from unittest import TestCase

from backend.conversation_relevance import visual_reaction_query
from backend.contracts import answer_contract
from backend.conversational import local_plan
from backend.editorial_concepts import concept_rows, distinct_editorial, grounded_hook


class EditorialConceptTests(TestCase):
    def test_clip_packets_exclude_outside_cut_and_keep_reviewed_concepts(self):
        db=connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory=Row
        db.execute("CREATE TABLE transcript(source,id,track,start,end,text)")
        db.executemany("INSERT INTO transcript VALUES (?,?,?,?,?,?)",[
            ("v","inside",1,1,5,"I avoid watching the dailies."),
            ("v","outside",1,7,9,"This sentence is outside."),
            ("w","other",1,1,5,"This belongs to another video."),
        ])
        class Store:
            def connect(self):
                return db
        row=dict(video_id="v",answer="Indexed excerpt",recommended_clip=dict(video_id="v",start=0,end=6),
                 citations=[dict(id="inside",video_id="v",kind="transcript",start=1,end=5,
                                 evidence=[dict(kind="transcript",id="inside",start=1,end=5)])])
        steps=[]
        def invoke(prompt,schema,limit,kind):
            steps.append(kind)
            packet=json.loads(prompt.rsplit("In-cut evidence: ",1)[1])
            self.assertEqual([x["id"] for x in packet["C1"]["transcript"]],["inside"])
            if kind=="editorial_concept":
                return dict(concepts=[dict(id="C1",title="Why avoid the dailies?",description="A performer avoids watching dailies.",
                                           why="It offers a candid look at the work behind the performance.",hook="Ever avoid watching your own work?")])
            return dict(verdicts=[dict(id="C1",supported=True,duplicate_of="",refs=["T1"])])
        rows,diagnostics=concept_rows(Store(),[row],"A short clip",3,True,invoke)
        self.assertEqual(steps,["editorial_concept","editorial_containment_review"])
        self.assertEqual(diagnostics,[])
        self.assertEqual(rows[0]["title"],"Why avoid the dailies?")
        self.assertEqual(rows[0]["hook_kind"],"editorial_copy")
        self.assertEqual({name: rows[0]["recommended_clip"][name] for name in ("video_id", "start", "end")},
                         row["recommended_clip"])
        contract = answer_contract({"findings": rows}, [{"id": "v", "duration": 10}])
        self.assertEqual(contract.suggested_cuts[0].evidence_ids, ["inside"])
        self.assertEqual(concept_rows(Store(),[row],"A short clip",3,False,invoke),([],[]))

    def test_unsupported_hook_duration_is_removed(self):
        cut = {"transcript": [{"text": "We knew each other but never met."}]}
        self.assertEqual(grounded_hook("What is it like to know someone for years without meeting?", cut),
                         "What is it like to know someone without meeting?")
        cut["transcript"][0]["text"] = "We rehearsed for months before opening."
        self.assertEqual(grounded_hook("Why rehearse for months?", cut), "Why rehearse for months?")

    def test_review_preserves_valid_verdict_and_repairs_only_invalid_cuts(self):
        rows, packet = [], {}
        for index in range(1, 5):
            start = index * 30
            rows.append(dict(video_id="v", answer="Recorded discussion", citations=[],
                             recommended_clip=dict(video_id="v", start=start, end=start+20)))
            packet[f"C{index}"] = dict(transcript=[
                dict(ref=f"T{i}", id=f"cut{index}-line{i}", track=1, start=start+i, end=start+i+1,
                     text=f"Line {i}") for i in range(1, 15)], visual=[])

        def verdict(alias, refs, supported=True):
            return dict(id=alias, supported=supported, duplicate_of="", refs=refs)

        def invoke(prompt, schema, limit, kind):
            if kind == "editorial_concept":
                return dict(concepts=[dict(id=alias, title="A discussion", description="An idea is discussed.",
                            why="A concise change of perspective.", hook="How would you respond?") for alias in packet])
            return dict(verdicts=[verdict("C1", ["T1"]), verdict("C2", [f"T{i}" for i in range(1, 15)]),
                                  verdict("C3", ["T99"]), verdict("C4", [], supported=False)])

        repairs = []

        def repair(prompt, schema, limit):
            repairs.append(json.loads(prompt.rsplit("In-cut evidence: ", 1)[1]))
            return dict(verdicts=[verdict("C2", ["T3"]), verdict("C3", ["T99"])])

        initial, diagnostics = concept_rows(None, rows, "Suggest interview clips", 4, True, invoke, packet=packet)
        self.assertEqual(len(initial), 1)
        self.assertIn("maximum 12", next(row["reason"] for row in diagnostics if row["cut_id"] == "C2"))
        self.assertEqual(next(row["state"] for row in diagnostics if row["cut_id"] == "C3"), "unreviewed")
        reviewed, diagnostics = concept_rows(None, rows, "Suggest interview clips", 4, True, invoke,
                                             packet=packet, repair_review=repair)
        self.assertEqual([set(item) for item in repairs], [{"C2", "C3"}])
        self.assertEqual({row["cut_id"] for row in diagnostics}, {"C3", "C4"})
        self.assertEqual([cut.evidence_ids for cut in answer_contract(
            {"findings": reviewed}, [{"id": "v", "duration": 150}]).suggested_cuts],
            [["cut1-line1"], ["cut2-line3"]])

    def test_topic_deduplication_works_across_disjoint_cuts(self):
        one=dict(answer="performer watching dailies and hearing her voice",recommended_clip=dict(video_id="v",start=0,end=7))
        two=dict(answer="watching dailies and hearing her voice",recommended_clip=dict(video_id="v",start=11,end=17))
        three=dict(answer="train station reveal",recommended_clip=dict(video_id="v",start=11,end=17))
        self.assertFalse(distinct_editorial(two,[one]))
        self.assertTrue(distinct_editorial(three,[one]))

    def test_visible_response_reaches_reactions_without_changing_speech_query(self):
        self.assertTrue(visual_reaction_query("Show when the guests visibly respond to the discussion."))
        self.assertEqual(local_plan("Find moments where participants visibly respond to someone speaking.")[0]["tool"],"reactions")
        self.assertEqual(local_plan("What did the speaker say about the audience response?")[0]["tool"],"speech")
