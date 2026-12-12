import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import phase1_baseline as baseline
from scripts import phase1_planner as planner


class Phase1ValidationTests(TestCase):
    def prototype(self, **changes):
        return dict(intent="editorial", scope="current", reach="targeted", count=0,
                    count_min=0, count_max=0, reference=0, source_ordinals=[],
                    required_modalities=["visual"], optional_modalities=["speech"],
                    excluded_modalities=[], channels=["ordered_frames"], window_position="none",
                    each_mode="none", total_mode="none", distinct=False, chronological=False,
                    non_overlap=False, disposition="plan", **dict.fromkeys(planner.TIMING, -1)) | changes

    def test_duration_fields_stay_separate_from_source_time(self):
        raw = self.prototype(count=2, start=300, end=420, each_min=10, each_max=20, total_max=30,
                             each_mode="strict", total_mode="strict")
        self.assertEqual(planner.validate(raw)["timing"],
                         {"range": [300, 420], "each_min": 10, "each_max": 20, "total_max": 30,
                          "each_mode": "strict", "total_mode": "strict"})
        impossible = planner.validate(raw | {"total_max": 15})
        self.assertEqual(impossible["effective_disposition"], "infeasible")
        self.assertIn("combined_duration", impossible["conflicts"])
        self.assertEqual(impossible["timing"]["total_max"], 15)
        with self.assertRaises(ValueError):
            planner.validate(raw | {"start": -1})

    def test_case_ids_and_labels(self):
        cases = planner.load_cases()
        self.assertEqual(len(cases), len({case["id"] for case in cases}))
        self.assertEqual([sum(case["suite"] == suite for case in cases) for suite in ("original", "supplement")],
                         [104, 20])
        for case in cases:
            expected = case["expected"]
            self.assertEqual(set(expected), set(planner.FIELDS))
            self.assertIn(expected["intent"], planner.INTENTS)
            self.assertIn(expected["modality"], planner.MODALITIES)
            self.assertIn(expected["scope"], planner.SCOPES)

    def test_http_success_does_not_earn_correctness_before_review(self):
        with TemporaryDirectory() as folder, patch.object(baseline, "WORK", Path(folder)):
            target = Path(folder) / "fixture-round"
            target.mkdir()
            entry = dict(case="test", turn=1, status=200, latency_s=.5, response={})
            (target / "responses.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
            expected = {("test", 1): "factual"}
            unreviewed = baseline.report_turns("fixture", expected, None)
            self.assertEqual(unreviewed["status"], "awaiting_review")
            self.assertIsNone(unreviewed["overall"])
            reviewed = baseline.report_turns("fixture", expected, {("test", 1): ("incorrect", "Wrong")})
            self.assertEqual(reviewed["overall"], {"correct": 0, "total": 1})

    def test_production_planner_preserves_duration_and_scope_guards(self):
        fixture = planner.PlannerFixture(None, False)
        context = {"scope": "current"}
        sources = fixture.scope(context)
        tool, typed = planner.production_plan("Find a clip at least five minutes long.", context, sources)
        result = planner.project_production_plan(tool, typed, context)
        self.assertEqual((result["intent"], result["count"], result["timing"]["each_min"]),
                         ("editorial", 1, 300))
        tool, typed = planner.production_plan("Find four interesting moments across both recordings.",
                                              context, sources)
        self.assertEqual(tool, "clarify")
        self.assertTrue(typed.clarification)

    def test_production_provider_cannot_expand_an_explicit_source(self):
        from backend.conversational import provider_plan
        from backend.evidence_plan import QueryPlan

        sources = {"one": {"duration": 100_000_000}, "two": {"duration": 100_000_000}}
        command = {"tool": "search", "query": "Look for a door", "video": 2,
                   "part": "none", "seconds": 0, "span_seconds": 0}
        offline = [command]
        def make_plan(requests):
            return QueryPlan.build(requests, sources, command["query"], (), None, False, 5)

        def invoke(prompt, schema, tokens, kind):
            return {"requests": [command | {"video": 1}]}

        result = provider_plan(offline, "search", False, False, sources, make_plan,
                               command["query"], None, False, False, invoke)
        self.assertEqual(result, offline)

    def test_final_operations_override_initial_search_for_scoring(self):
        fixture = planner.PlannerFixture(None, False)
        context = {"scope": "project"}
        sources = fixture.scope(context)

        def invoke(*_):
            return {"requests": [{"tool": "speech", "query": "operator report", "video": 2,
                                  "part": "none", "seconds": 0, "span_seconds": 0}]}

        from backend.conversational import initial_planning

        query = "Identify the operator report."
        self.assertEqual(initial_planning(query, None, True)[1], "search")
        initial, typed = planner.production_plan(query, context, sources, invoke)
        result = planner.project_production_plan(initial, typed, context)
        self.assertEqual(result["initial_tool"], "search")
        self.assertEqual(result["operations"][0]["tool"], "speech")
        self.assertEqual(result["source_ids"], ["synthetic-2"])
        self.assertEqual(result["scope"], "selected")

    def test_semantic_optional_speech_and_unsupported_joint_requirement(self):
        case = {"expected": {"intent": "search", "scope": "current", "modality": "visual",
                             "count": None, "timing": {}}}
        result = {"intent": "search", "scope": "current", "reach": "targeted",
                  "available_modalities": ["visual", "speech"], "channels": ["ordered_frames"]}
        self.assertTrue(all(value == "correct" for value in planner.semantic_checks(case, result).values()))
        case["requirements"] = {"joint_modalities": ["visual", "speech"]}
        result["unsupported"] = ["mandatory_mixed"]
        self.assertEqual(planner.semantic_checks(case, result)["joint_modalities"], "unsupported")

    def test_flexible_count_relative_windows_and_approximation(self):
        plan = planner.validate(self.prototype(count_min=9, count_max=12, each_min=15,
                                               each_mode="strict", total_preferred=120,
                                               total_mode="approximate", window_position="ending",
                                               window_seconds=180, non_overlap=True))
        self.assertEqual(plan["effective_disposition"], "plan")
        self.assertEqual(plan["timing"]["relative"], ["ending", 180])
        self.assertEqual(plan["count_max"], 12)
        conflict = planner.validate(self.prototype(source_ordinals=[1, 3], disposition="scope_conflict"),
                                    source_count=2)
        self.assertEqual(conflict["effective_disposition"], "scope_conflict")

    def test_paid_interruption_does_not_repeat_a_reserved_request(self):
        class Fixture:
            def usage_after(self, marker):
                return {"calls": 1, "input_tokens": marker}

        with TemporaryDirectory() as folder:
            row = {"id": "case"}
            checkpoint = {"rows": {"case": row},
                          "inflight": {"case": "case", "arm": "prototype", "marker": 3}}

            def unexpected():
                self.fail("A reserved request must not be repeated")

            result = planner.run_arm(Fixture(), checkpoint, Path(folder) / "checkpoint.json", row,
                                     "prototype", unexpected)
            self.assertEqual(result["error"], "InterruptedAfterReservation")
            self.assertIsNone(checkpoint["inflight"])

    def test_canonical_provider_example_uses_valid_unset_sentinels(self):
        from backend.reasoner import object_schema

        example = planner.canonical_example(object_schema(planner.plan_fields()))
        parsed, diagnostics = planner.process_content(json.dumps(example), 1, 0)
        self.assertTrue(diagnostics["semantic_valid"])
        self.assertEqual(parsed["timing"], {})
        self.assertEqual(planner.validate(example | {"at": 0})["timing"], {"at": 0})

    def test_prototype_adapter_sends_the_same_defaults_as_the_validator(self):
        from backend.reasoner import Reasoner, object_schema

        with patch.object(Reasoner, "__init__", return_value=None):
            reasoner = planner.prototype_reasoner(None, None)
        reasoner.settings = SimpleNamespace(provider="deepseek")
        schema = object_schema(planner.plan_fields())
        data = {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
                "messages": [{"role": "system", "content": "Synthetic plan only"}], "max_tokens": 640}
        reasoner._prepare_payload(data)
        self.assertEqual(data["response_format"], {"type": "json_object"})
        self.assertTrue(data["messages"][0]["content"].endswith(json.dumps(planner.canonical_example(schema))))

    def test_response_diagnostics_distinguish_sentinel_null_and_json_errors(self):
        raw = self.prototype()
        plan, diagnostic = planner.process_content(json.dumps(raw | {"each_min": 0}), 1, 0)
        self.assertIsNone(plan)
        self.assertEqual((diagnostic["stage"], diagnostic["field"]), ("semantic", "response.each_mode"))
        self.assertTrue(diagnostic["schema_valid"])
        plan, diagnostic = planner.process_content(json.dumps(raw | {"count": None}), 1, 0)
        self.assertIsNone(plan)
        self.assertEqual((diagnostic["stage"], diagnostic["field"], diagnostic["actual_type"]),
                         ("schema", "response.count", "NoneType"))
        self.assertTrue(diagnostic["json_parsed"])
        self.assertFalse(diagnostic["schema_valid"])
        _, diagnostic = planner.process_content('{"api_key":"secret-looking-test-value",', 1, 0)
        self.assertEqual(diagnostic["stage"], "json")
        self.assertFalse(diagnostic["json_parsed"])
        self.assertNotIn("secret-looking-test-value", diagnostic["sanitized_provider_output"])

    def test_numeric_duration_bounds_gate_mode_inference(self):
        for prefix in ("each", "total"):
            with self.subTest(prefix=prefix):
                mode, lower, upper, preferred = (f"{prefix}_{field}" for field in ("mode", "min", "max", "preferred"))
                for field, value in ((lower, -2), (upper, 0), (preferred, 0)):
                    raw = self.prototype(**{lower: 10, field: value})
                    plan, diagnostic = planner.process_content(json.dumps(raw), 1, 0)
                    self.assertIsNone(plan)
                    self.assertEqual(diagnostic["field"], f"response.{field}")
                    self.assertNotIn("normalization", diagnostic)

                raw = self.prototype(**{lower: 0, mode: "strict", "at": 0})
                plan, _ = planner.process_content(json.dumps(raw), 1, 0)
                self.assertEqual(plan["timing"], {lower: 0, mode: "strict", "at": 0})

                raw = self.prototype(**{lower: 0, upper: 20})
                plan, diagnostic = planner.process_content(json.dumps(raw), 1, 0)
                self.assertEqual(plan["timing"], {lower: 0, upper: 20, mode: "strict"})
                self.assertEqual(diagnostic["normalization"][0]["field"], mode)

                raw = self.prototype(**{lower: 20, upper: 10})
                plan, diagnostic = planner.process_content(json.dumps(raw), 1, 0)
                self.assertIsNone(plan)
                self.assertEqual(diagnostic["field"], f"response.{mode}")
                self.assertEqual(diagnostic["normalization"], [])
                explicit, _ = planner.process_content(json.dumps(raw | {mode: "strict"}), 1, 0)
                self.assertEqual(explicit["effective_disposition"], "infeasible")

    def test_unavailable_plan_counts_each_expected_constraint(self):
        case = {"expected": {"intent": "editorial", "scope": "current", "modality": "any",
                             "count": 2, "timing": {"each_max": 20, "total_max": 30}}}
        good = planner.semantic_checks(case, {"intent": "editorial", "scope": "current", "count": 2,
                                             "timing": {"each_max": 20, "total_max": 30}})
        missing = planner.semantic_checks(case, None)
        self.assertEqual(good.keys(), missing.keys())
        self.assertEqual(missing["timing.total_max"], "unavailable")

    def test_archived_v3_relative_windows_and_duration_modes(self):
        fixture = Path(__file__).parent / "fixtures/phase1_v3_parser_fixtures.json"
        cases = json.loads(fixture.read_bytes())["cases"]
        relative, durations = 0, 0
        for case in cases:
            raw, query, context = case["raw"], case["query"], case["context"]
            sources = context.get("selected_sources", 1 if context["scope"] == "current" else 3)
            evidence = context.get("evidence") or ([{"source": 1}] if context.get("anchor") else [])
            with self.subTest(case=case["id"]):
                plan, diagnostics = planner.process_content(json.dumps(raw), sources, len(evidence), query=query)
                self.assertTrue(diagnostics["semantic_valid"], diagnostics)
                if raw["window_position"] != "none" and raw["window_seconds"] == -1:
                    relative += 1
                    self.assertEqual(plan["timing"]["relative"], [raw["window_position"], None])
                elif raw["each_mode"] == "none" and raw["each_min"] > 0:
                    durations += 1
                    self.assertEqual(plan["timing"]["each_mode"], "strict")
                    self.assertEqual(plan["timing"]["each_min"], raw["each_min"])
                    self.assertEqual(plan["timing"]["each_max"], raw["each_max"])
        self.assertEqual((relative, durations), (9, 2))

    def test_archived_scope_and_combined_duration_constraints(self):
        fixture = Path(__file__).parent / "fixtures/phase1_v3_parser_fixtures.json"
        cases = {case["id"]: case for case in json.loads(fixture.read_bytes())["cases"]}
        for case_id in ("plan-059", "plan-064", "plan-s15"):
            case = cases[case_id]
            plan, _ = planner.process_content(json.dumps(case["raw"]), 1, 0, query=case["query"])
            bounded = planner.apply_runtime_scope(plan, ["synthetic-1"], case["context"], [], case["query"])
            self.assertEqual(bounded["source_ids"], ["synthetic-1"])
            if case_id == "plan-059":
                self.assertEqual((bounded["model_scope"], bounded["scope"]), ("project", "current"))
            elif case_id == "plan-064":
                self.assertEqual(bounded["timing"], {"each_max": 30, "each_mode": "approximate"})
            else:
                self.assertIn("combined_duration", bounded["conflicts"])
                self.assertEqual(bounded["effective_disposition"], "infeasible")

    def test_single_clip_equivalence_and_unavailable_acoustic_channel(self):
        expected = {"expected": {"intent": "editorial", "scope": "current", "modality": "any",
                                 "count": 1, "timing": {"each_min": 120}}}
        plan = {"intent": "editorial", "scope": "current", "count": 1,
                "timing": {"total_min": 120, "total_mode": "strict"}}
        self.assertEqual(planner.semantic_checks(expected, plan)["timing.each_min"], "incorrect")
        self.assertEqual(planner.semantic_checks(expected, plan, single_clip_equivalence=True)["timing.each_min"], "correct")
        self.assertEqual(planner.semantic_checks(expected, plan | {"count": 2},
                                                single_clip_equivalence=True)["timing.each_min"], "incorrect")
        acoustic = planner.validate(self.prototype(required_modalities=["audio"], channels=["visual", "audio_events"]))
        bounded = planner.apply_runtime_scope(acoustic, ["synthetic-1"], {"scope": "current"}, [], "",
                                             ready_channels={"audio_events", "visual"})
        self.assertEqual(bounded["execution_capabilities"]["required_modality_blockers"], ["audio"])
        self.assertEqual(bounded["execution_capabilities"]["ready_channels"], ["visual"])
