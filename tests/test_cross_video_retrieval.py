"""Cross-video ranking, parallel retrieval, coverage and project-knowledge merging."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from time import perf_counter, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import (DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, US,
                            encode, key)
from backend.conversational import converse
from backend.conversations import Conversations
from backend.contracts import answer_contract
from backend.engine import Engine
from backend.projects import Projects
from backend.project_search import search_project
from backend.query import claim_text
from backend.reasoner_errors import QueryStopped
from backend.store import add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class CrossVideoRetrievalTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(dir=DATA_ROOT, prefix="cross-video-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.settings = Settings(database=self.root / "fixture.sqlite3", auto_index=False,
                                 ingest_reasoning=False, cloud_enabled=False, api_key="", query_seconds=60)
        self.engine = Engine(self.settings, encoder=Encoder())
        self.addCleanup(self.engine.close)
        self.store = self.engine.store
        self.projects = Projects(self.store)
        self.project = self.make_project("Cross-video")

    def make_project(self, name):
        return self.projects.create(dict(name=name, description="", auto_ingest=False,
                                         automatic_reasoning=False))["id"]

    def source(self, sid, *, project=None, duration=60):
        path = self.root / (sid + ".mp4")
        blob = ("Synthetic cross-video fixture " + sid).encode()
        path.write_bytes(blob)
        with self.store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                          video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (sid, str(path), sha256(blob).hexdigest(), len(blob), path.stat().st_mtime_ns,
                        0, duration * US, "[]", 0, "fixture", "synthetic-clip", "complete",
                        "complete", "active", "silent"))
            db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)", (sid, 0, duration * US, 1, 0, 0))
        self.projects.add(project or self.project, sid)

    def visual(self, sid, at, text, *, label=None):
        ref = f"{sid}-{label or at}"
        frame = f"{ref}-frame"
        with self.store.connect() as db:
            db.execute("INSERT INTO image VALUES (?,?,?)", (frame, b"fixture", 0))
            db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)",
                       (frame, sid, at * US, at, "1/1", frame, 1))
            body = dict(environment="", visible_entities=[], activities=[], events=[text],
                        state_changes=[], progression=text, uncertainty="",
                        evidence=[dict(id=frame, kind="frame", time=at * US)])
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       (ref, sid, at * US, (at + 2) * US, encode(body), "fixture", "active"))
            add_text(db, "observation", sid, ref, at * US, (at + 2) * US, text)
        return ref, frame

    def speech(self, sid, at, text, *, label=None):
        ref = f"{sid}-{label or at}"
        with self.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       (ref, sid, 1, at * US, (at + 2) * US, text, "{}"))
            add_text(db, "transcript", sid, ref, at * US, (at + 2) * US, text)
        return ref

    def search(self, query, *, scope="project", selected=None, include_speech=True, deadline=None):
        return search_project(self.engine, self.project, scope, selected, query, include_speech,
                              Event(), deadline=deadline)

    def test_stronger_later_evidence_outranks_weaker_earlier_independent_of_order(self):
        self.source("early")
        self.source("late")
        self.visual("early", 10, "The red lantern glows on a shelf.")
        self.visual("late", 10, "The red lantern glows at night beside the camp.")
        self.projects.order(self.project, ["early", "late"])
        result = self.search("Where is the red lantern glow at night?")
        self.assertEqual({item["video_id"] for item in result["findings"]}, {"early", "late"})
        self.assertEqual(result["findings"][0]["video_id"], "late")
        self.projects.order(self.project, ["late", "early"])
        swapped = self.search("Where is the red lantern glow at night?")
        self.assertEqual(swapped["findings"][0]["video_id"], "late")

    def test_explicit_first_and_second_recording_references_restrict_scope(self):
        self.source("first")
        self.source("second")
        self.visual("first", 10, "The stage lights turn blue.")
        self.visual("second", 10, "The stage lights turn blue.")
        self.projects.order(self.project, ["first", "second"])
        second = self.search("Where do the stage lights turn blue in the second recording?")
        self.assertEqual({item["video_id"] for item in second["findings"]}, {"second"})
        first = self.search("Where do the stage lights turn blue in the first recording?")
        self.assertEqual({item["video_id"] for item in first["findings"]}, {"first"})
        self.assertTrue(all(item["coverage"]["video_id"] == "first" for item in first["findings"]))

    def test_project_knowledge_merges_with_native_findings_and_deduplicates_overlap(self):
        self.source("stage")
        observation, frame = self.visual("stage", 1, "Useful moments happen on the stage.")
        transcript = self.speech("stage", 5, "We saved useful moments on the stage.")
        result = self.search("Find useful moments on the stage.")
        self.assertIsNotNone(result["project_context"])
        findings = result["findings"]
        evidence_ids = {ref["id"] for item in findings for ref in item["evidence"]}
        self.assertIn(transcript, evidence_ids)
        self.assertIn(frame, evidence_ids)
        overlapping = [item for item in findings if item["video_id"] == "stage"
                       and item["start"] < 3 * US and item["end"] > US]
        self.assertEqual(len(overlapping), 1, findings)
        self.assertEqual(overlapping[0]["start"], US)
        self.assertEqual(overlapping[0]["end"], 3 * US)
        self.assertIn(frame, {ref["id"] for ref in overlapping[0]["evidence"]})
        self.assertTrue(any(item["kind"] == "transcript" and item["start"] == 5 * US
                            for item in findings))
        visual_only = self.search("Find useful moments on the stage.", include_speech=False)
        self.assertFalse(any(ref["kind"] == "transcript"
                             for item in visual_only["findings"] for ref in item["evidence"]))
        self.assertTrue(any(ref["id"] == frame
                            for item in visual_only["findings"] for ref in item["evidence"]))

    def test_multi_recording_comparison_keeps_every_selected_recording(self):
        self.source("red")
        self.source("blue")
        self.speech("red", 5, "The stage lighting colors are red and warm.")
        self.speech("blue", 5, "The stage lighting colors are blue and cool.")
        result = converse(
            self.engine, self.project, ["red", "blue"],
            "Compare the stage lighting colors discussed in the two recordings.",
            True, False, Event(), persist=False,
        )
        self.assertEqual(result["tools"], ["cross_comparison"])
        self.assertEqual({item["video_id"] for item in result["findings"]}, {"red", "blue"})
        self.assertTrue(all(item["evidence"] for item in result["findings"]))

    def test_bounded_parallel_search_uses_available_query_workers(self):
        self.source("one")
        self.source("two")
        self.visual("one", 5, "The stage lights turn red.")
        self.visual("two", 5, "The stage lights turn blue.")
        real_ask = self.engine.ask
        gate = Barrier(2, timeout=2)
        guard = Lock()
        active = peak = 0

        def ask(source_id, *args, **kwargs):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                gate.wait()
                return real_ask(source_id, *args, **kwargs)
            finally:
                with guard:
                    active -= 1

        with patch.object(self.engine, "ask", side_effect=ask):
            result = self.search("Where do the stage lights turn?")
        self.assertEqual(peak, 2)
        self.assertTrue(all(row["state"] == "searched" for row in result["coverage"]))
        self.assertEqual({item["video_id"] for item in result["findings"]}, {"one", "two"})

    def test_deadline_exhaustion_reports_deferred_recording_and_partial_outcome(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        real_ask = self.engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        with patch.object(self.engine, "ask", side_effect=ask):
            result = self.search("Where do the stage lights turn?")
        self.assertTrue(result["incomplete"])
        coverage = {row["video_id"]: row for row in result["coverage"]}
        self.assertEqual(coverage["fast"]["state"], "searched")
        self.assertEqual(coverage["slow"]["state"], "deferred")
        self.assertEqual(result["searched_videos"], 1)
        self.assertEqual(result["outcome"], "partial")
        self.assertIn("slow.mp4", result["notice"])
        self.assertIn("deferred", result["notice"].casefold())
        self.assertEqual({item["video_id"] for item in result["findings"]}, {"fast"})

    def test_project_and_recording_isolation_are_preserved(self):
        other = self.make_project("Other project")
        self.source("visible")
        self.source("hidden")
        self.source("elsewhere", project=other)
        self.visual("visible", 5, "The stage lights turn red.")
        self.visual("hidden", 5, "The stage lights turn blue.")
        self.visual("elsewhere", 5, "The stage lights turn green.")
        project = self.search("Where do the stage lights turn?")
        self.assertEqual({item["video_id"] for item in project["findings"]}, {"visible", "hidden"})
        self.assertNotIn("elsewhere", {row["video_id"] for row in project["coverage"]})
        selected = self.search("Where do the stage lights turn?", scope="selected", selected=["hidden"])
        self.assertEqual({item["video_id"] for item in selected["findings"]}, {"hidden"})
        self.assertEqual([row["video_id"] for row in selected["coverage"]], ["hidden"])
        outside = self.search("Where do the stage lights turn in the second recording?",
                              scope="selected", selected=["hidden"])
        self.assertEqual(outside["findings"], [])
        self.assertTrue(outside["incomplete"])
        self.assertEqual(outside["coverage"][0]["state"], "not_searched")
        self.assertIn("outside the selected scope", outside["notice"].casefold())

    def test_partial_coverage_is_reported_by_query_and_conversation_paths(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        real_ask = self.engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        route = f"/api/projects/{self.project}"
        with patch.object(self.engine, "ask", side_effect=ask), \
                patch("backend.app.Engine", return_value=self.engine), \
                TestClient(create_app(self.settings), base_url="http://127.0.0.1") as client:
            response = client.post(route + "/query", json={"query": "Where do the stage lights turn?"})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["contract"]["outcome"], "partial")
            self.assertIn("slow.mp4", " ".join(body["contract"]["limitations"]))
            self.assertIn("deferred", " ".join(body["contract"]["limitations"]).casefold())
            coverage = {row["video_id"]: row["state"] for row in body["coverage"]}
            self.assertEqual(coverage, {"fast": "searched", "slow": "deferred"})
            self.assertEqual({item["video_id"] for item in body["findings"]}, {"fast"})

            from backend.conversations import Conversations
            sessions = Conversations(self.engine)
            convo = sessions.create(self.project, "Partial coverage", "project", [], True)
            turn = sessions.send(self.project, convo["id"], "Where do the stage lights turn?",
                                 None, Event(), cloud=False)
            assistant = turn["assistant"]
            self.assertEqual(assistant["outcome"], "partial")
            self.assertIn("slow.mp4", assistant["notice"])
            self.assertIn("deferred", assistant["notice"].casefold())
            self.assertEqual({row["video_id"] for row in assistant["citations"]}, {"fast"})

    def test_single_recording_result_matches_direct_source_search_order(self):
        self.source("solo")
        self.visual("solo", 5, "The stage lights turn red.")
        self.visual("solo", 15, "The stage lights turn red again.")
        self.speech("solo", 25, "The stage lights turn red for the finale.")
        query = "Where do the stage lights turn red?"
        direct = self.engine.ask("solo", query, persist=False, transcripts=True)
        result = self.search(query, scope="selected", selected=["solo"])
        direct_ids = [item["id"] for item in direct["findings"]]
        scoped_ids = [item["id"] for item in result["findings"]]
        self.assertEqual(scoped_ids, direct_ids)
        self.assertEqual(result["coverage"][0]["state"], "searched")
        self.assertFalse(result["incomplete"])

    def test_explicit_recording_reference_works_across_conversation_and_temporal_paths(self):
        self.source("first")
        self.source("second")
        self.visual("first", 10, "The stage lights turn blue.")
        self.visual("second", 4, "The curtain rises on stage.")
        self.visual("second", 10, "The stage lights turn blue.")
        self.projects.order(self.project, ["first", "second"])
        search = converse(self.engine, self.project, None,
                          "Where do the stage lights turn blue in the second recording?",
                          True, False, Event(), persist=False)
        self.assertEqual({row["video_id"] for row in search["findings"]}, {"second"})
        self.assertNotIn("outside the selected scope", (search.get("notice") or "").casefold())
        temporal = converse(self.engine, self.project, None,
                            "What happened before the stage lights turn blue in the second recording?",
                            True, False, Event(), persist=False)
        self.assertEqual(temporal["tools"], ["temporal"])
        self.assertTrue(temporal["findings"])
        self.assertEqual({row["video_id"] for row in temporal["findings"]}, {"second"})
        self.assertIn("second.mp4", temporal["notice"])
        outside = converse(self.engine, self.project, ["first"],
                           "Where do the stage lights turn blue in the second recording?",
                           True, False, Event(), persist=False)
        self.assertEqual(outside["findings"], [])
        self.assertEqual(outside["outcome"], "clarification_required")
        self.assertIn("outside this conversation's selected recordings", outside["answer"])

    def test_incomplete_coverage_does_not_resolve_unique_anchor_or_claim_absence(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 4, "The curtain rises on stage.")
        self.visual("fast", 10, "The stage lights turn blue.")
        self.visual("slow", 4, "The curtain rises on stage.")
        self.visual("slow", 10, "The stage lights turn blue.")
        real_ask = self.engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        with patch.object(self.engine, "ask", side_effect=ask):
            anchor = converse(self.engine, self.project, None,
                              "What happened before the stage lights turn blue?",
                              True, False, Event(), persist=False)
            self.assertEqual(anchor["tools"], ["temporal"])
            self.assertEqual(anchor["findings"], [])
            self.assertEqual(anchor["ranges"], [])
            self.assertEqual(anchor["outcome"], "partial")
            self.assertIn("slow.mp4", anchor["notice"])
            self.assertIn("deferred", anchor["notice"].casefold())
            self.assertNotIn("Anchor interval located", anchor["notice"])
            self.assertIn("not searched", anchor["answer"].casefold())
            absence = converse(self.engine, self.project, None, "Where is the purple camel?",
                               True, False, Event(), persist=False)
            self.assertEqual(absence["findings"], [])
            self.assertEqual(absence["outcome"], "partial")
            self.assertIn("slow.mp4", absence["notice"])
            self.assertIn("not searched", absence["notice"].casefold())

    def test_focused_similar_follow_up_propagates_incomplete_coverage_and_outcome(self):
        self.source("fast")
        self.source("slow")
        self.source("other")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        self.visual("other", 5, "The stage lights turn green.")
        real_ask = self.engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        sessions = Conversations(self.engine)
        with patch.object(self.engine, "ask", side_effect=ask):
            convo = sessions.create(self.project, "Similar partial", "selected",
                                    ["fast", "other", "slow"], True)
            first = sessions.send(self.project, convo["id"], "Where do the stage lights turn?",
                                  None, Event(), cloud=False)
            anchor_index = next(index for index, cite in enumerate(first["assistant"]["citations"])
                                if cite["video_id"] == "fast")
            similar = sessions.send(self.project, convo["id"],
                                    "Find similar moments in another recording.",
                                    {"turn": 1, "index": anchor_index}, Event(), cloud=False)
            assistant = similar["assistant"]
            self.assertEqual(assistant["mode"], "similar")
            self.assertEqual(assistant["outcome"], "partial")
            self.assertIn("slow.mp4", assistant["notice"])
            self.assertIn("deferred", assistant["notice"].casefold())
            self.assertEqual({cite["video_id"] for cite in assistant["citations"]}, {"other"})
            persisted = sessions.history(self.project, convo["id"], before=None, limit=10)["turns"][-1]
            self.assertEqual(persisted["assistant"]["outcome"], "partial")
            self.assertIn("slow.mp4", persisted["assistant"]["notice"])
            self.assertEqual({cite["video_id"] for cite in persisted["assistant"]["citations"]}, {"other"})

            empty_convo = sessions.create(self.project, "Similar empty", "selected", ["fast", "slow"], True)
            first_empty = sessions.send(self.project, empty_convo["id"],
                                        "Where do the stage lights turn?", None, Event(), cloud=False)
            self.assertTrue(first_empty["assistant"]["citations"])
            empty = sessions.send(self.project, empty_convo["id"],
                                  "Find similar moments in another recording.",
                                  {"turn": 1, "index": 0}, Event(), cloud=False)
            self.assertEqual(empty["assistant"]["outcome"], "partial")
            self.assertIn("slow.mp4", empty["assistant"]["notice"])
            self.assertIn("searched recordings", empty["assistant"]["answer"].casefold())
            self.assertNotIn("The scoped recordings have no matching",
                             empty["assistant"]["answer"])

    def test_conversation_request_lock_does_not_block_parallel_recording_search(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        engine = Engine(replace(self.settings, query_seconds=3), encoder=Encoder())
        self.addCleanup(engine.close)
        query = "Where do the stage lights turn?"
        target = int(key("fast", claim_text(query))[:8], 16) % len(engine.query_locks)
        conversation_id = next(f"{index:032x}" for index in range(1, 50000)
                               if hash(f"{index:032x}") % len(engine.query_locks) == target)
        sessions = Conversations(engine)
        convo = sessions.create(self.project, "Lock collision", "project", [], True,
                                conversation_id=conversation_id)
        started = perf_counter()
        turn = sessions.send(self.project, convo["id"], query, None, Event(), cloud=False,
                             request_key="lock-collision-test")
        elapsed = perf_counter() - started
        assistant = turn["assistant"]
        self.assertLess(elapsed, 2.5)
        self.assertNotIn("deferred", (assistant.get("notice") or "").casefold())
        self.assertEqual({cite["video_id"] for cite in assistant["citations"]}, {"fast", "slow"})

    def test_local_sse_stream_reports_partial_coverage_and_persists_citations(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        real_ask = self.engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        route = f"/api/projects/{self.project}"
        with patch.object(self.engine, "ask", side_effect=ask), \
                patch("backend.app.Engine", return_value=self.engine), \
                TestClient(create_app(self.settings), base_url="http://127.0.0.1") as client:
            convo = client.post(route + "/conversations",
                                json={"name": "SSE partial", "scope": "project"}).json()["id"]
            stream = client.post(route + f"/conversations/{convo}/messages/stream",
                                 json={"text": "Where do the stage lights turn?", "cloud": False,
                                       "request_id": "sse-partial-1"})
            self.assertEqual(stream.status_code, 200, stream.text)
            evidence_match = re.search(r"event: evidence\ndata: ([^\n]+)", stream.text)
            complete_match = re.search(r"event: complete\ndata: ([^\n]+)", stream.text)
            self.assertIsNotNone(evidence_match)
            self.assertIsNotNone(complete_match)
            evidence = json.loads(evidence_match[1])
            contract = evidence["contract"]
            self.assertEqual(contract["outcome"], "partial")
            self.assertIn("slow.mp4", " ".join(contract["limitations"]))
            self.assertIn("deferred", " ".join(contract["limitations"]).casefold())
            self.assertEqual({row["source_id"] for row in contract["evidence"]}, {"fast"})
            self.assertEqual({row["video_id"] for row in evidence["citations"]}, {"fast"})
            turn = json.loads(complete_match[1])["turn"]
            self.assertEqual(turn["assistant"]["outcome"], "partial")
            self.assertIn("slow.mp4", turn["assistant"]["notice"])
            self.assertEqual({row["video_id"] for row in turn["assistant"]["citations"]}, {"fast"})
            history = client.get(route + f"/conversations/{convo}").json()["turns"][0]
            self.assertEqual(history["assistant"]["outcome"], "partial")
            self.assertIn("slow.mp4", history["assistant"]["notice"])
            self.assertEqual({row["video_id"] for row in history["assistant"]["citations"]}, {"fast"})
            self.assertEqual(history["contract"]["outcome"], "partial")
            self.assertIn("slow.mp4", " ".join(history["contract"]["limitations"]))

    def test_mocked_hybrid_reasoning_preserves_partial_coverage_and_source_ids(self):
        self.source("fast")
        self.source("slow")
        self.visual("fast", 5, "The stage lights turn red.")
        self.visual("slow", 5, "The stage lights turn blue.")
        settings = replace(
            self.settings, provider="deepseek", cloud_enabled=True, api_key="synthetic-key",
            reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
            reasoner_version=DEEPSEEK_VERSION, timeout=5,
        )
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        engine.store.set_workspace_cloud_consent(settings, {"context", "transcripts", "frames"})
        calls = []

        def infer(source, prompt, schema, images=(), *, kind, **kwargs):
            calls.append(kind)
            if kind == "conversation_plan":
                return dict(
                    intent="search", scope="project", required_modalities=[],
                    optional_modalities=[], excluded_modalities=[], reach="targeted",
                    channels=["observations"], source_ordinals=[], reference=0,
                    count=0, count_min=0, count_max=0, window_position="none",
                    each_mode="none", total_mode="none", distinct=False, chronological=False,
                    non_overlap=False, disposition="plan", at=-1, start=-1, end=-1,
                    each_min=-1, each_max=-1, each_preferred=-1, total_min=-1,
                    total_max=-1, total_preferred=-1, window_seconds=-1,
                )
            if kind == "conversation_answer":
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias, candidate = next(iter(packet.items()))
                return dict(claims=[dict(type="fact", text=candidate["text"], refs=[alias])],
                            uncertainty="", more=[])
            if kind == "conversation_claim_review":
                return dict(verdicts=[dict(claim=1, status="supported")])
            raise AssertionError(f"Unexpected provider call: {kind}")

        real_ask = engine.ask

        def ask(source_id, *args, **kwargs):
            if source_id == "slow":
                raise QueryStopped("Synthetic per-recording deadline.")
            return real_ask(source_id, *args, **kwargs)

        sessions = Conversations(engine)
        convo = sessions.create(self.project, "Hybrid partial", "project", [], True)
        with patch.object(engine.reasoner, "infer", side_effect=infer), \
                patch.object(engine, "ask", side_effect=ask):
            turn = sessions.send(self.project, convo["id"], "Where do the stage lights turn?",
                                 None, Event(), cloud=True)
        assistant = turn["assistant"]
        self.assertIn("conversation_plan", calls)
        self.assertEqual(assistant["mode"], "deepseek", assistant)
        self.assertEqual(assistant["outcome"], "partial")
        self.assertIn("slow.mp4", assistant["notice"])
        self.assertIn("deferred", assistant["notice"].casefold())
        self.assertEqual({cite["video_id"] for cite in assistant["citations"]}, {"fast"})
        contract = answer_contract(turn, [engine.store.source("fast"), engine.store.source("slow")])
        self.assertEqual(contract.outcome, "partial")
        self.assertIn("slow.mp4", " ".join(contract.limitations))
        self.assertEqual({row.source_id for row in contract.evidence}, {"fast"})
        persisted = sessions.history(self.project, convo["id"], before=None, limit=10)["turns"][-1]
        self.assertEqual(persisted["assistant"]["outcome"], "partial")
        self.assertIn("slow.mp4", persisted["assistant"]["notice"])
        self.assertEqual({cite["video_id"] for cite in persisted["assistant"]["citations"]}, {"fast"})

    def test_deadline_bounds_workers_and_cancels_queued_recordings(self):
        for sid in ("one", "two", "three"):
            self.source(sid)
        called, release = [], Event()
        guard, finished = Lock(), Event()
        done = [0]

        def ask(source_id, *args, **kwargs):
            with guard:
                called.append(source_id)
            try:
                release.wait(2)
                raise QueryStopped("Synthetic blocking recording.")
            finally:
                with guard:
                    done[0] += 1
                    if done[0] >= 2:
                        finished.set()

        with patch.object(self.engine, "ask", side_effect=ask):
            started = perf_counter()
            result = search_project(self.engine, self.project, "project", None,
                                    "Where do the stage lights turn?", True, Event(),
                                    deadline=started + 0.25)
            elapsed = perf_counter() - started
            self.assertLess(elapsed, 1.5)
            self.assertEqual(len(called), 2)
            self.assertNotIn("three", called)
            self.assertTrue(all(row["state"] == "deferred" for row in result["coverage"]))
            self.assertEqual(result["searched_videos"], 0)
            self.assertTrue(result["incomplete"])
            self.assertEqual(result["outcome"], "partial")
            release.set()
            self.assertTrue(finished.wait(2))
            sleep(0.05)
            self.assertEqual(set(called), {"one", "two"})
        cancelled = Event()
        cancelled.set()
        stopped = search_project(self.engine, self.project, "project", None,
                                 "Where do the stage lights turn?", True, cancelled)
        self.assertTrue(all(row["state"] == "deferred" and row.get("reason") == "cancelled"
                            for row in stopped["coverage"]))
        self.assertEqual(stopped["outcome"], "partial")


if __name__ == "__main__":
    unittest.main()
