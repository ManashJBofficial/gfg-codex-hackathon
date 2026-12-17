"""Regression tests for the interrupted production-intelligence recovery."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from backend.config import US, encode
from backend.clip_duration import episode_candidate_pool
from backend.conversations import contiguous_anchor
from backend.deadline import Budget
from backend.editorial_concepts import final_clips, review_counts
from backend.media import Frame
from backend.conversation_relevance import requested_count
from backend.conversational import (event_context_reply, format_claims, local_plan, location_qualifiers,
                                     occurrence_anchor_times, occurrence_predicate, overview_comparison_covered,
                                     progression_overview, visual_occurrence_rows)
from backend.evidence_plan import project_comparison
from backend.intent import scene_confirmation
from backend.production_planning import (Execution, episode_selection, individual_window, local_execution, project_execution,
                                         request_plan)
from backend.reaction_verification import VISUAL_REQUIREMENTS, verify_occurrence_frames
from backend.structured_plan import PlanValidationError, plan_fields, validate
from time import perf_counter


def provider_plan(**changes):
    base = dict(intent="discovery", scope="project", required_modalities=["visual"],
                optional_modalities=["speech", "audio"], excluded_modalities=[],
                reach="whole_scope", channels=["observations", "events", "visual",
                                                "ordered_frames", "transcript_fts", "audio_events"],
                source_ordinals=[1, 2], reference=0, count=5, count_min=0, count_max=0,
                window_position="none", each_mode="none", total_mode="none", distinct=True,
                chronological=False, non_overlap=True, disposition="plan",
                at=-1, start=-1, end=-1, each_min=-1, each_max=-1, each_preferred=-1,
                total_min=-1, total_max=-1, total_preferred=-1, window_seconds=-1)
    return validate(base | changes, source_count=2)


class ProductionRecoveryTests(TestCase):
    def test_visual_occurrence_shortlist_collapses_similar_runs_and_keeps_distinct_candidates(self):
        times = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 24, 25]) * US
        vectors = np.array([[1, 0]] * 11 + [[0, 1]] * 2)
        scores = np.array([.99, 1., .98, .96, .93, .91, .90, .89, .88, .87, .86, .80, .81])
        selected = occurrence_anchor_times(times, vectors, scores, 6)
        self.assertEqual([at for at, _ in selected], [US, 25*US])

    def test_visual_occurrence_rechecks_prior_scoped_citation_inside_the_existing_budget(self):
        prior = {"citations": [
            dict(video_id="other", kind="sampled_frame_observation", evidence=[dict(kind="frame", id="private", time=10*US)]),
            dict(video_id="a", kind="sampled_frame_observation", evidence=[dict(kind="frame", id="earlier", time=60*US)]),
        ]}
        times = [10, 60, 120, 180, 240, 300, 360, 420, 480]
        scores = [.90, .01, .99, .91, .89, .88, .87, .86, .85]
        records = [dict(time=at*US, dtype="f32", vector=np.array([score, 1-score], dtype=np.float32).tobytes())
                   for at, score in zip(times, scores)]
        db = Mock()
        db.execute.side_effect = [
            Mock(**{"fetchall.return_value": [dict(user_text="Find three moments where a blue circle is visible.",
                                                  assistant=encode(prior))]}),
            Mock(**{"fetchall.return_value": records}),
        ]
        store = SimpleNamespace(connect=lambda: nullcontext(db))
        engine = SimpleNamespace(store=store, reasoner=Mock(),
                                 encoder=SimpleNamespace(identity="fixture", text=lambda queries: [[1., 0.]]))
        inspection = dict(shortlisted=None, reviewed=0, failures=[])
        execution = Execution("occurrences", "occurrences", ("a",), count=3, required=("visual",))

        def verify(store, reasoner, source, start, end, predicate, budget, *, required, on_inspected, anchor_at):
            self.assertEqual(predicate, "a blue circle is visible.")
            self.assertEqual(anchor_at, 60*US if start == 56*US else None)
            on_inspected()
            return {"occurrence_verified": True}

        with (patch("backend.conversational.evidence_record", return_value={"kind": "frame", "time": 60*US}) as resolve,
              patch("backend.reaction_verification.verify_occurrence_frames", side_effect=verify)):
            rows, intervals = visual_occurrence_rows(
                engine, "project", {"a": dict(id="a", encoder="fixture", duration=500*US)},
                "Find three distinct moments where a blue circle is visible. Use visual evidence only.",
                SimpleNamespace(is_set=lambda: False), Budget(perf_counter()+5),
                execution=execution, focus=None, required=("presence",), inspection=inspection)
        resolve.assert_called_once_with(db, "a", "earlier", kind="frame")
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["start"] for row in intervals], [116*US, 56*US, 176*US])
        self.assertEqual(intervals[1]["origin"], "prior_frame_citation")
        self.assertEqual(inspection, dict(shortlisted=6, reviewed=3, failures=[]))

    def test_highlights_use_event_selection_even_with_a_why_clause(self):
        sources = {"a": {}, "b": {}}
        for query, count in (
            ("Pick four milestones in the restoration and explain why they mattered.", 4),
            ("Which two decisive changes shaped the expedition?", 2),
            ("What were the three biggest breakthroughs in the season?", 3),
            ("Identify two milestones in the conversation and explain their consequences.", 2),
        ):
            with self.subTest(query=query):
                route = local_plan(query)[0]["tool"]
                self.assertEqual(route, "events")
                execution = local_execution(query, route, sources)
                self.assertEqual((execution.count, execution.reach, execution.source_ids),
                                 (count, "whole_scope", ("a", "b")))
                proposal = provider_plan(intent="search", reach="targeted",
                                         required_modalities=["speech"], optional_modalities=["visual"],
                                         source_ordinals=[1])
                projected = project_execution(proposal, execution, sources, None)
                self.assertEqual((projected.tool, projected.required, projected.source_ids),
                                 ("events", (), ("a", "b")))
        for query in ("What did the team say about milestones?",
                      "Summarize the whole recording.",
                      "Pitch two shorts about decisive changes with a hook for each."):
            with self.subTest(query=query):
                self.assertNotEqual(local_plan(query)[0]["tool"], "events")

    def test_native_episode_pool_retains_a_feasible_sequence_outside_one_score_cluster(self):
        def row(start, end, score):
            return dict(video_id="a", id=f"{start}:{end}", answer=f"Native beat {start}",
                        start=start*US, end=end*US, score=score)

        clustered = [row(start, start+12, 100-start) for start in range(8)]
        pool = episode_candidate_pool(clustered + [row(24, 37, 2), row(49, 64, 1)], 5, 10*US)
        execution = Execution("episode_plan", "episode_plan", ("a",), count=3, distinct=True,
                              timing={"total_min": 39, "total_max": 41})
        sequence = episode_selection(pool, execution, {"a": {}}, Budget(perf_counter()+5))
        self.assertEqual([item["start"] for item in sequence], [0, 24*US, 49*US])

    def test_progression_requires_each_recap_and_cited_transition(self):
        sources = {"a": {}, "b": {}, "c": {}}
        self.assertTrue(progression_overview("Recap each talk and explain how the subjects changed between them.",
                                             sources, "overview"))
        aliases = {letter: dict(video_id=letter) for letter in sources}
        recaps = [{"refs": [letter]} for letter in sources]
        self.assertFalse(overview_comparison_covered(recaps + [{"refs": ["a", "b"]}], aliases, sources))
        self.assertTrue(overview_comparison_covered(
            recaps + [{"refs": ["a", "b"]}, {"refs": ["b", "c"]}], aliases, sources))

    def test_implicit_anchor_merges_contiguous_utterances_and_rejects_ambiguity(self):
        def cite(ref, start, end, track=1):
            return dict(id=ref, video_id="x", kind="transcript", text=ref, start=start*US, end=end*US,
                        evidence=[dict(id=ref, kind="transcript", track=track)])

        first, second = cite("first", 4, 7), cite("second", 8, 12)
        group = contiguous_anchor([first, second])
        self.assertEqual((group["start"], group["end"]), (4*US, 12*US))
        self.assertEqual([ref["id"] for ref in group["evidence"]], ["first", "second"])
        self.assertIsNone(contiguous_anchor([first, second, cite("separate", 50, 55)]))
        self.assertIsNone(contiguous_anchor([first, cite("other track", 8, 12, track=2)]))

    def test_qualified_comparison_does_not_match_the_category_alone(self):
        qualifier, = location_qualifiers("Compare the underwater structures across recordings.")
        self.assertIsNone(qualifier.search("A stone tower stands beside a pond."))
        self.assertIsNotNone(qualifier.search("A stone wall rises from the seabed."))

    def test_planner_scope_aliases_keep_explicit_source_restrictions(self):
        sources = {"a": {"duration": US}, "b": {"duration": US}}
        plan = provider_plan(source_ordinals=[2])
        payload = {field: plan[field] for field in plan_fields()} | {"count_min": 0, "count_max": 0}
        result = request_plan("Use the chosen recordings", sources, None,
                              lambda *_: payload | {"scope": " Selected Videos "})
        self.assertEqual(project_execution(result, None, sources, None).source_ids, ("b",))
        with self.assertRaises(PlanValidationError):
            request_plan("Find the relevant recording", sources, None,
                         lambda *_: payload | {"scope": "whole_scope"})

    def test_provider_plan_cannot_narrow_plural_comparison_scope(self):
        sources = {"a": {}, "b": {}}
        plan = provider_plan(intent="compare", scope="project",
                             required_modalities=["visual", "speech"], optional_modalities=[],
                             source_ordinals=[2], reach="whole_scope", count=0,
                             distinct=False, chronological=False, non_overlap=False)
        projected = project_execution(
            plan, None, sources, None, query="Compare what they're preparing for in each recording.")
        self.assertEqual(projected.tool, "cross_comparison")
        self.assertEqual(projected.source_ids, ("a", "b"))

    def test_provider_plan_preserves_speech_and_end_comparison_semantics(self):
        sources = {"a": {}, "b": {}}
        altar_query = ("Where in the series does a player use an amethyst altar, and what does it "
                       "help them survive?")
        plan = provider_plan(intent="search", scope="project", required_modalities=["visual"],
                             optional_modalities=["speech"], source_ordinals=[], reach="whole_scope",
                             count=0, distinct=False, chronological=False, non_overlap=False)
        projected = project_execution(plan, None, sources, None, query=altar_query, speech_allowed=True)
        self.assertEqual(projected.tool, "search")
        self.assertIn("speech", projected.required)
        visual_plan = provider_plan(intent="search", scope="project", required_modalities=["visual"],
                                    optional_modalities=["speech"], source_ordinals=[], reach="whole_scope",
                                    count=0, distinct=False, chronological=False, non_overlap=False)
        visual_only = project_execution(
            visual_plan, None, sources, None,
            query="Which recording shows a creeper? Use visual evidence only.", speech_allowed=True)
        self.assertEqual(visual_only.required, ("visual",))
        silent = project_execution(plan, None, sources, None, query=altar_query, speech_allowed=False)
        self.assertEqual(silent.required, ("visual",))
        compare = provider_plan(intent="compare", scope="project",
                                required_modalities=["visual", "speech"], optional_modalities=[],
                                source_ordinals=[], reach="whole_scope", count=0,
                                distinct=False, chronological=False, non_overlap=False)
        projected = project_execution(
            compare, None, sources, None,
            query="Compare the final minutes of Day 7 and Day 8: how does each session end?")
        self.assertEqual(projected.tool, "cross_comparison")
        episode = provider_plan(intent="episode_plan", scope="project",
                                required_modalities=["visual", "speech"], optional_modalities=[],
                                source_ordinals=[], reach="whole_scope", count=0,
                                distinct=False, chronological=False, non_overlap=False)
        self.assertIsNone(project_execution(
            episode, None, sources, None,
            query="Walk me through how Day 8 develops from its opening crafting to its ending."))

    def test_generic_summary_comparisons_are_not_forced_to_visual_lanes(self):
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        self.assertIsNone(project_comparison(query))
        self.assertEqual(local_plan(query)[0]["tool"], "overview")
        self.assertIsNone(local_execution(query, "overview", {"a": {}, "b": {}}))
        ending = local_plan("Compare the final minutes of Day 7 and Day 8: how does each session end?")[0]
        self.assertEqual((ending["tool"], ending["part"], ending["span_seconds"]),
                         ("temporal", "ending", 60))
        self.assertEqual(local_plan(
            "What appears on screen at the end of the program after the closing remarks? "
            "Use visual evidence only.")[0]["part"], "ending")

    def test_optional_audio_channel_does_not_force_acoustic_tool(self):
        plan = provider_plan()
        execution = project_execution(plan, None, {"a": {}, "b": {}}, None)
        self.assertEqual(execution.tool, "events")
        self.assertNotEqual(execution.tool, "acoustic_event")

    def test_scene_confirmation_ignores_second_request_clause(self):
        query = ("Find the tall wooden cross structure with a reddish platform. "
                 "Which recording contains it, and when does it appear?")
        self.assertIsNone(scene_confirmation(query))
        self.assertEqual(scene_confirmation("Find the red car and the blue bike."),
                         "joint-state-confirm-v1")
        self.assertEqual(scene_confirmation("The door is open and the chest is full."),
                         "joint-state-confirm-v1")

    def test_multi_event_temporal_request_is_not_a_single_sequence(self):
        query = ("Find three moments where the player encounters danger. Explain what happened "
                 "immediately before, during and after each encounter.")
        execution = local_execution(query, "search", {"a": {}, "b": {}})
        self.assertEqual((execution.tool, execution.temporal_context, execution.verification),
                         ("events", True, "events"))

    def test_visual_wording_does_not_override_an_explicit_speech_route(self):
        query = "What did the speaker say about the visible damage? Use only the transcript."
        self.assertEqual(local_plan(query)[0]["tool"], "speech")
        self.assertIsNone(local_execution(query, "speech", {"a": {}}))

    def test_shared_visual_comparison_is_not_speech_only(self):
        query = ("Find locations or structures that appear in both recordings. Compare them "
                 "and explain what changed between the two visits.")
        execution = local_execution(query, "search", {"a": {}, "b": {}})
        self.assertEqual((execution.tool, execution.required, execution.verification),
                         ("visual_comparison", ("visual",), "per_target"))

    def test_episode_plan_preserves_total_duration_not_clip_length(self):
        query = ("Create a 30-minute episode using both recordings. Select 10 distinct "
                 "continuous clips with a combined duration between 28 and 30 minutes.")
        execution = local_execution(query, "discovery", {"a": {}, "b": {}})
        self.assertEqual(execution.tool, "episode_plan")
        self.assertEqual(execution.count, 10)
        self.assertEqual((execution.timing["total_min"], execution.timing["total_max"]), (1680, 1800))

    def test_requested_count_does_not_silently_drop_to_five(self):
        self.assertEqual(requested_count("Suggest eleven short clips."), 11)
        self.assertEqual(requested_count("Give me 12 moments."), 12)

    def test_topic_summary_routes_to_speech_not_whole_overview(self):
        plan = local_plan("What does the panel discuss about the preparation or research an actor "
                          "does for a role? Summarize the positions and cite the relevant speech.")
        self.assertEqual(plan[0]["tool"], "speech")

    def test_first_minute_is_a_sixty_second_window(self):
        plan = local_plan("Describe the setting and the visible people in the first minute.")
        self.assertEqual(plan[0]["tool"], "temporal")
        self.assertEqual((plan[0]["part"], plan[0]["span_seconds"]), ("beginning", 60))

    def test_separate_overview_headings_survive_story_grouping(self):
        aliases = {"E1": {"video_id": "a"}, "E2": {"video_id": "b"}}
        sources = {"a": {"path": r"C:\videos\one.mp4"}, "b": {"path": r"C:\videos\two.mp4"}}
        claims = [
            {"type": "fact", "text": "First recording event.", "refs": ["E1"]},
            {"type": "fact", "text": "Second recording event.", "refs": ["E2"]},
        ]
        text = format_claims(claims, aliases, story=True, group_by_source=sources)
        self.assertIn("## one.mp4", text)
        self.assertIn("## two.mp4", text)
        self.assertIn("First recording event.", text)
        self.assertIn("Second recording event.", text)

    def test_occurrence_predicate_preserves_actor_actions_and_alternatives(self):
        predicate = "the player flies a helicopter or drives a modern car in either recording."
        self.assertEqual(occurrence_predicate("Find every moment where " + predicate), predicate)

    def test_occurrence_requires_predicate_support_and_distinct_frames(self):
        source = {"id": "a", "duration": 20*US}
        records = [dict(id=name, time=at*US) for name, at in (("one", 3), ("two", 4))]
        frames = {row["id"]: Frame(row["id"], row["time"], 0, "1/1", row["id"], b"", 1)
                  for row in records}
        db = Mock()
        db.execute.return_value.fetchall.return_value = records
        store = SimpleNamespace(connect=lambda: nullcontext(db))
        reasoner = Mock()
        question = "Find every moment where the masked performer turns the red valve."
        required = ("presence", "actor", "action")
        with patch("backend.reaction_verification.sample_originals", return_value=frames):
            for actor, action_refs, reviewed_actor, expected in [
                ("unresolved", ["F1", "F2"], "unresolved", False),
                ("contradicted", ["F1", "F2"], "contradicted", False),
                ("supported", ["F1", "F1"], "supported", False),
                ("supported", ["F1", "F9"], "supported", False),
                ("supported", ["F2", "F1"], "unresolved", False),
                ("supported", ["F2", "F1"], "supported", True),
            ]:
                checks = {name: dict(state="unresolved", observation="", refs=[]) for name in VISUAL_REQUIREMENTS}
                checks["presence"] = dict(state="supported", observation="The valve is visible.", refs=["F1"])
                checks["actor"] = dict(state=actor, observation="The performer is in view.", refs=["F1"])
                checks["action"] = dict(state="supported", observation="The valve turns.", refs=action_refs)
                reasoner.infer.reset_mock()
                reasoner.infer.side_effect = [{"checks": checks}, {"states": dict(
                    presence="supported", actor=reviewed_actor, action="supported")}]
                row = verify_occurrence_frames(store, reasoner, source, 2*US, 6*US, question,
                                               Budget(perf_counter()+5), required=required)
                self.assertEqual(row["occurrence_verified"], expected)
                prompt = reasoner.infer.call_args_list[0].args[1]
                self.assertIn(question, prompt)
                self.assertIn("An object sighting never establishes", prompt)
                if expected:
                    self.assertEqual([ref["id"] for ref in row["evidence"]], ["one", "two"])
                if actor != "supported":
                    self.assertEqual(row["predicate_requirements"]["actor"], actor)
                    self.assertNotIn("performer", row["answer"])
                if "F2" in action_refs and reviewed_actor == "unresolved":
                    self.assertEqual(row["predicate_requirements"]["actor"], "unresolved")

    def test_final_episode_checks_review_count_runtime_order_and_overlap(self):
        execution = Execution("episode_plan", "episode_plan", ("a", "b"), count=2,
                              timing={"each_min": 10, "each_max": 20, "total_min": 30, "total_max": 35},
                              chronological=True, non_overlap=True)
        sources = {"a": {"duration": 80*US}, "b": {"duration": 80*US}}

        def cut(sid, start, end, status="in_cut_semantically_reviewed"):
            return dict(video_id=sid, answer=f"Moment {sid}-{start}", editorial_status=status,
                        recommended_clip=dict(video_id=sid, start=start*US, end=end*US))

        unreviewed = cut("b", 40, 55, "unreviewed")
        rejected = cut("a", 20, 35, "rejected")
        short = cut("a", 45, 50)
        good = cut("a", 10, 26)
        overlapping = cut("a", 12, 29)
        last = cut("b", 0, 16)
        spec = individual_window(execution)
        selected, elapsed, complete = final_clips(
            [last, unreviewed, rejected, short, good, overlapping], sources, 2, execution=execution, spec=spec)
        self.assertEqual((selected, elapsed, complete), ([good, last], 32*US, True))
        selected, elapsed, complete = final_clips([good, overlapping, unreviewed, rejected],
                                                sources, 2, execution=execution, spec=spec)
        self.assertEqual((selected, elapsed, complete), ([good], 16*US, False))
        selected, elapsed, complete = final_clips([good, last], sources, 2, execution=execution,
                                                spec=spec, rejected=[("b", 0, 16*US)])
        self.assertEqual((selected, elapsed, complete), ([good], 16*US, False))
        self.assertEqual(review_counts([good, rejected, unreviewed], [good], [("a", 20*US, 35*US)], selected),
                         dict(verified=1, rejected=1, unreviewed=1, selected=1))

    def test_event_context_reply_groups_phases(self):
        text = event_context_reply([
            dict(event_index=1, sequence_phase="Before", answer="A bridge is crossed."),
            dict(event_index=1, sequence_phase="Before", answer="The lights go out."),
            dict(event_index=1, sequence_phase="During", answer="A mob attacks."),
            dict(event_index=1, sequence_phase="During", answer="The path is blocked."),
            dict(event_index=1, sequence_phase="After", answer="The player retreats."),
            dict(event_index=2, sequence_phase="Before", answer="The crew waits."),
            dict(event_index=1, sequence_phase="After", answer="The gate closes."),
        ])
        self.assertIn("**Event 1**", text)
        self.assertIn("Before: A bridge is crossed. / The lights go out.", text)
        self.assertIn("During: A mob attacks. / The path is blocked.", text)
        self.assertIn("After: The player retreats. / The gate closes.", text)
        self.assertIn("**Event 2**\n\nBefore: The crew waits.", text)
