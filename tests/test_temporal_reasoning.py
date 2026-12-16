"""Anchor-based temporal relation reasoning over synthetic saved evidence."""
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import unittest

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, US, encode
from backend.conversational import converse
from backend.conversations import Conversations
from backend.temporal_reasoning import (anchor_is_speech, content_terms, explicit_window,
                                        parse_relation)
from backend.contracts import answer_contract
from backend.engine import Engine
from backend.store import add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class TemporalReasoningTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(dir=DATA_ROOT, prefix="temporal-reasoning-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.settings = Settings(
            database=self.root / "fixture.sqlite3", provider="deepseek", cloud_enabled=False,
            reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
            reasoner_version=DEEPSEEK_VERSION, api_key="", auto_index=False,
            ingest_reasoning=False, timeout=5,
        )
        self.engine = Engine(self.settings, encoder=Encoder())
        self.addCleanup(self.engine.close)
        self.store = self.engine.store
        self.project = self.engine.projects.create(dict(
            name="Temporal synthetic", description="", auto_ingest=False, automatic_reasoning=False,
        ))["id"]

    def source(self, sid, scenes, *, duration=600, speech=()):
        path = self.root / (sid + ".mp4")
        blob = ("Synthetic temporal fixture " + sid).encode()
        path.write_bytes(blob)
        normalized = []
        for item in scenes:
            if len(item) == 2:
                at, text = item
                end = min(at + 30, duration)
            else:
                at, text, end = item
            normalized.append((at, text, end))
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                   visual_version,encoder,status,context_status,context_version,audio_status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sid, str(path), sha256(blob).hexdigest(), len(blob), path.stat().st_mtime_ns,
                 0, duration * US, "[]", 0, "fixture", "synthetic-clip", "complete",
                 "complete", "active", "silent"),
            )
            db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)",
                       (sid, 0, duration * US, len(normalized), 0, 0))
            for at, text, end in normalized:
                ref = f"{sid}-{at}"
                db.execute("INSERT INTO image VALUES (?,?,?)", (ref, b"fixture", 0))
                db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)",
                           (ref, sid, at * US, at, "1/1", ref, 1))
                body = dict(
                    environment="", visible_entities=[], activities=[], events=[text],
                    state_changes=[], progression=text, uncertainty="",
                    evidence=[dict(id=ref, kind="frame", time=at * US)],
                )
                db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                           (ref, sid, at * US, end * US, encode(body), "fixture", "active"))
                add_text(db, "observation", sid, ref, at * US, end * US, text)
        self.engine.projects.add(self.project, sid)
        members = [row["source"] for row in self.engine.projects.members(self.project)]
        if sid not in members:
            members.append(sid)
        self.engine.projects.order(self.project, members)
        for item in speech:
            at, text = item
            self.speech(sid, at, text)

    def speech(self, sid, at, text):
        with self.store.connect() as db:
            ref = f"{sid}-speech-{at}"
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       (ref, sid, 1, at * US, (at + 4) * US, text, "{}"))
            add_text(db, "transcript", sid, ref, at * US, (at + 4) * US, text)

    def ask(self, query, ids, *, speech=True, cloud=False):
        return converse(self.engine, self.project, list(ids), query, speech, cloud, Event(), persist=False)

    def refs(self, result):
        return [ref["id"] for row in result["findings"] for ref in row["evidence"]]

    def test_inflected_speech_anchors_filter_meta_terms_and_resolve_exact_matches(self):
        self.assertTrue(anchor_is_speech("explaining that every map is oriented north"))
        self.assertTrue(anchor_is_speech("one player proposes you hit it"))
        self.assertEqual(content_terms("warning not to eat raw food"), {"eat", "raw", "food"})
        self.assertEqual(content_terms("one player proposes you hit it, come back"),
                         {"hit", "com"})
        self.assertEqual(explicit_window("What do they list as needed right after?"), None)
        self.assertEqual(explicit_window("in the two minutes after the alarm"), 120 * US)
        self.assertIsNone(parse_relation(
            "Which recording explains crafting a compass with redstone and typing a destination "
            "after right-clicking it? Use only the transcript."))
        self.assertIsNone(parse_relation(
            "What appears on screen at the end of the program after the closing remarks? "
            "Use visual evidence only."))
        internal = parse_relation("What happens right before one player proposes you hit it, "
                                  "come back, I hit it, I come back?")
        self.assertIn("come back", internal.anchors[0])
        self.source(
            "rawfood",
            [(160, "The map is a cheat sheet for air pockets.")],
            speech=[(40, "Can I eat the raw meat?"),
                    (100, "Don't eat raw food."),
                    (150, "So you can eat your food.")],
        )
        result = self.ask("What did they say right after warning not to eat raw food?", ("rawfood",))
        self.assertNotEqual(result["outcome"], "clarification_required")
        self.assertIn("rawfood-speech-150",
                      [ref["id"] for row in result["findings"] for ref in row["evidence"]])
        self.assertIn("eat your food", result["answer"])
        self.assertIn("Anchor interval located", result["notice"])

    def test_speech_anchor_uses_longer_context_window_than_visual_anchor(self):
        self.source(
            "slowcontext",
            [(20, "A blue lamp turns on.")],
            speech=[(100, "We moved the piano before the scene starts."),
                    (150, "Now we can start the lighting check.")],
        )
        result = self.ask("What happened after they said they moved the piano?", ("slowcontext",))
        self.assertIn("slowcontext-speech-150",
                      [ref["id"] for row in result["findings"] for ref in row["evidence"]])
        self.assertEqual(result["ranges"], [dict(video_id="slowcontext", start=104 * US, end=164 * US)])

    def test_visual_anchor_after_retrieves_only_following_speech(self):
        self.source(
            "kitchen",
            [(60, "The cook opens the blue oven."),
             (120, "The cook slides a tray onto the counter.")],
            speech=[(30, "Preheat the kitchen before starting."),
                    (96, "Take the bread out before it burns.")],
        )
        result = self.ask("What did they say right after the cook opened the blue oven?", ("kitchen",))
        self.assertEqual(result["tools"], ["temporal"])
        self.assertNotEqual(result["outcome"], "insufficient_evidence")
        self.assertIn("kitchen-speech-96", self.refs(result))
        self.assertNotIn("kitchen-speech-30", self.refs(result))
        self.assertTrue(all(row["start"] >= 90 * US for row in result["findings"]))
        self.assertIn("Take the bread out", result["answer"])
        self.assertIn(dict(video_id="kitchen", start=90 * US, end=120 * US), result["ranges"])

    def test_visual_anchor_before_relation_excludes_later_and_anchor_evidence(self):
        self.source(
            "trail",
            [(170, "The hiker checks the rope."),
             (200, "The hiker reaches the ridge."),
             (240, "The wind picks up along the trail.")],
            speech=[(185, "The rope is frayed near the anchor point."),
                    (250, "We should descend quickly.")],
        )
        result = self.ask("What happened before the hiker reached the ridge?", ("trail",))
        self.assertEqual(result["tools"], ["temporal"])
        self.assertTrue(result["findings"])
        self.assertTrue(all(row["end"] <= 200 * US for row in result["findings"]))
        self.assertTrue({"trail-170", "trail-speech-185"} & set(self.refs(result)))
        self.assertNotIn("wind picks up", result["answer"])
        self.assertNotIn("trail-240", self.refs(result))

    def test_visual_anchor_after_mixed_context_starts_at_anchor_end(self):
        self.source(
            "trail2",
            [(200, "The hiker reaches the ridge."),
             (240, "The wind picks up.")],
            speech=[(205, "That climb was steep."),
                    (250, "We should descend before dark.")],
        )
        result = self.ask("What happened after the hiker reached the ridge?", ("trail2",))
        self.assertEqual(result["tools"], ["temporal"])
        self.assertEqual(result["outcome"], None)
        refs = set(self.refs(result))
        self.assertIn("trail2-240", refs)
        self.assertIn("trail2-speech-250", refs)
        self.assertNotIn("trail2-speech-205", refs)
        self.assertTrue(all(row["start"] >= 230 * US for row in result["findings"]))
        self.assertNotIn("climb was steep", result["answer"])

    def test_speech_anchor_uses_utterance_interval_for_following_context(self):
        self.source(
            "rehearsal",
            [(104, "The crew rolls the piano to the corner.")],
            speech=[(60, "Earlier we painted the set."),
                    (100, "We moved the piano before the scene starts."),
                    (108, "Now we can start the lighting check.")],
        )
        result = self.ask("What happened after they said they moved the piano?", ("rehearsal",))
        self.assertEqual(result["tools"], ["temporal"])
        refs = set(self.refs(result))
        self.assertIn("rehearsal-speech-108", refs)
        self.assertIn("rehearsal-104", refs)
        self.assertNotIn("rehearsal-speech-100", refs)
        self.assertNotIn("rehearsal-speech-60", refs)
        self.assertTrue(all(row["start"] >= 104 * US for row in result["findings"]))
        self.assertIn("lighting check", result["answer"])
        excluded = self.ask("What happened after they said they moved the piano?", ("rehearsal",), speech=False)
        self.assertEqual(excluded["findings"], [])
        self.assertEqual(excluded["outcome"], "insufficient_evidence")

    def test_spoken_mention_does_not_establish_a_visual_anchor_event(self):
        self.source(
            "game",
            [(150, "The player stands in a grassy field."),
             (190, "The player opens a wooden chest.")],
            speech=[(120, "I think the creeper exploded somewhere behind us."),
                    (195, "We should find shelter.")],
        )
        result = self.ask("What happened after the creeper exploded?", ("game",))
        self.assertEqual(result["outcome"], "insufficient_evidence")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["ranges"], [])
        self.assertIn("speech", result["answer"].casefold())
        self.assertIn("does not establish", result["answer"].casefold())

    def test_ambiguous_anchor_requires_clarification_without_selecting(self):
        self.source(
            "studio",
            [(80, "The host knocks over the brass lamp."),
             (120, "The director calls cut."),
             (300, "The host knocks over the brass lamp again."),
             (340, "The director calls wrap.")],
        )
        result = self.ask("What happened after the host knocked over the brass lamp?", ("studio",))
        self.assertEqual(result["outcome"], "clarification_required")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["ranges"], [])
        self.assertIn("multiple", result["answer"].casefold())
        self.assertNotIn("director calls", result["answer"].casefold())

    def test_missing_anchor_reports_insufficient_evidence_without_keyword_fallback(self):
        self.source(
            "missing",
            [(50, "A single rocket stands on a shelf.")],
            speech=[(100, "We will launch the boat at noon.")],
        )
        result = self.ask("What did I say right after the rocket launched?", ("missing",))
        self.assertEqual(result["outcome"], "insufficient_evidence")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["ranges"], [])
        self.assertIn("does not establish", result["answer"].casefold())

    def test_anchor_at_recording_boundaries_returns_no_fabricated_context(self):
        self.source(
            "edge",
            [(0, "The alarm rang."), (270, "The lights went out.")],
            duration=300,
        )
        before = self.ask("What happened before the alarm rang?", ("edge",))
        self.assertEqual(before["outcome"], "insufficient_evidence")
        self.assertEqual(before["findings"], [])
        self.assertIn("start", before["answer"].casefold())
        after = self.ask("What happened after the lights went out?", ("edge",))
        self.assertEqual(after["outcome"], "insufficient_evidence")
        self.assertEqual(after["findings"], [])
        self.assertIn("end", after["answer"].casefold())

    def test_between_relation_returns_only_intervening_evidence(self):
        self.source(
            "between",
            [(100, "The hiker crossed the rope bridge."),
             (160, "The hiker finds a marked sign."),
             (250, "The hiker reached the ridge."),
             (290, "The wind picks up after the ridge.")],
            speech=[(180, "The trail forks near the sign.")],
        )
        result = self.ask(
            "What happened between the hiker crossed the rope bridge and the hiker reached the ridge?",
            ("between",),
        )
        self.assertEqual(result["tools"], ["temporal"])
        self.assertTrue(result["findings"])
        self.assertTrue(all(130 * US <= row["start"] < row["end"] <= 250 * US
                            for row in result["findings"]))
        self.assertTrue({"between-160", "between-speech-180"} & set(self.refs(result)))
        self.assertNotIn("wind picks up", result["answer"])
        self.assertEqual(result["ranges"], [dict(video_id="between", start=130 * US, end=250 * US)])

    def test_relation_preserves_explicit_visual_only_modality(self):
        self.source(
            "modality",
            [(60, "The cook opens the blue oven."),
             (90, "The cook slides a tray onto the counter.")],
            speech=[(96, "Take the bread out before it burns.")],
        )
        result = self.ask(
            "What happened right after the cook opened the blue oven? Use only the visual evidence.",
            ("modality",),
        )
        self.assertEqual(result["tools"], ["temporal"])
        self.assertTrue(result["findings"])
        self.assertEqual({ref["kind"] for row in result["findings"] for ref in row["evidence"]}, {"frame"})
        self.assertNotIn("Take the bread out", result["answer"])
        self.assertIn("tray", result["answer"])

    def test_relation_preserves_explicit_transcript_only_modality(self):
        self.source(
            "transcript_only",
            [(60, "The cook opens the blue oven."),
             (90, "The cook slides a tray onto the counter.")],
            speech=[(96, "Take the bread out before it burns.")],
        )
        result = self.ask(
            "What happened right after the cook opened the blue oven? Use only the transcript.",
            ("transcript_only",),
        )
        self.assertEqual(result["tools"], ["temporal"])
        self.assertTrue(result["findings"])
        self.assertEqual({ref["kind"] for row in result["findings"] for ref in row["evidence"]},
                         {"transcript"})
        self.assertIn("Take the bread out", result["answer"])
        self.assertNotIn("slides a tray", result["answer"])

    def test_relation_preserves_coordinated_mixed_modalities(self):
        self.source(
            "mixed_request",
            [(60, "The cook opens the blue oven."),
             (90, "The cook slides a tray onto the counter.")],
            speech=[(96, "Take the bread out before it burns.")],
        )
        result = self.ask(
            "What did they say and see right after the cook opened the blue oven?",
            ("mixed_request",),
        )
        self.assertEqual(result["tools"], ["temporal"])
        refs = set(self.refs(result))
        self.assertIn("mixed_request-90", refs)
        self.assertIn("mixed_request-speech-96", refs)
        self.assertEqual({ref["kind"] for row in result["findings"] for ref in row["evidence"]},
                         {"frame", "transcript"})
        self.assertIn("tray", result["answer"])
        self.assertIn("Take the bread out", result["answer"])

    def test_relation_honors_explicit_temporal_durations(self):
        self.source(
            "duration",
            [(100, "The alarm rang.", 130),
             (140, "The crew exits the building.", 170),
             (200, "The crew waits by the gate.", 230),
             (300, "The crew leaves.", 330)],
        )
        result = self.ask("What happened in the two minutes after the alarm rang?", ("duration",))
        self.assertEqual(result["tools"], ["temporal"])
        self.assertEqual(result["ranges"], [dict(video_id="duration", start=130 * US, end=250 * US)])
        refs = set(self.refs(result))
        self.assertIn("duration-140", refs)
        self.assertIn("duration-200", refs)
        self.assertNotIn("duration-300", refs)
        focused = converse(
            self.engine, self.project, ["duration"],
            "What happened in the two minutes after that?", True, False, Event(),
            focus=dict(video_id="duration", start=100 * US, end=130 * US), persist=False,
        )
        self.assertEqual(focused["ranges"], [dict(video_id="duration", start=130 * US, end=250 * US)])
        self.assertIn("duration-200", set(self.refs(focused)))
        self.assertNotIn("duration-300", set(self.refs(focused)))

    def test_between_relation_sorts_anchors_and_rejects_adjacent_or_cross_source(self):
        self.source(
            "between_order",
            [(100, "The hiker crossed the bridge.", 130),
             (160, "The hiker finds a sign.", 190),
             (250, "The hiker reached the ridge.", 280)],
        )
        result = self.ask(
            "What happened between the hiker reached the ridge and the hiker crossed the bridge?",
            ("between_order",),
        )
        self.assertEqual(result["tools"], ["temporal"])
        self.assertEqual(result["ranges"], [dict(video_id="between_order", start=130 * US, end=250 * US)])
        self.assertIn("between_order-160", set(self.refs(result)))
        self.source(
            "between_adjacent",
            [(100, "The hiker crossed the bridge.", 130),
             (130, "The hiker reached the ridge.", 160)],
        )
        adjacent = self.ask(
            "What happened between the hiker crossed the bridge and the hiker reached the ridge?",
            ("between_adjacent",),
        )
        self.assertEqual(adjacent["outcome"], "insufficient_evidence")
        self.assertEqual(adjacent["findings"], [])
        self.assertEqual(adjacent["ranges"], [])
        self.assertIn("adjacent", adjacent["answer"].casefold())
        self.source("between_first", [(100, "The hiker crossed the bridge.")])
        self.source("between_second", [(250, "The hiker reached the ridge.")])
        cross = self.ask(
            "What happened between the hiker crossed the bridge and the hiker reached the ridge?",
            ("between_first", "between_second"),
        )
        self.assertEqual(cross["outcome"], "insufficient_evidence")
        self.assertEqual(cross["findings"], [])
        self.assertEqual(cross["ranges"], [])
        self.assertIn("different recordings", cross["answer"].casefold())

    def test_conversation_described_anchor_follow_up_ignores_previous_citation(self):
        self.source(
            "conversation",
            [(300, "The crew crosses the cedar bridge.")],
            speech=[(40, "We need more flour for the dough."),
                    (336, "Meet at the trail shelter after the bridge.")],
        )
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Temporal chat", "video", ["conversation"], True)
        seed = sessions.send(self.project, convo["id"], "What did they say about the flour?",
                             None, Event(), cloud=False)
        self.assertTrue(seed["assistant"]["citations"])
        follow = sessions.send(self.project, convo["id"],
                               "What did they say right after the crew crossed the cedar bridge?",
                               None, Event(), cloud=False)
        assistant = follow["assistant"]
        refs = [ref["id"] for row in assistant["citations"] for ref in row["evidence"]]
        self.assertIn("conversation-speech-336", refs)
        self.assertNotIn("conversation-speech-40", refs)
        self.assertTrue(all(row["start"] >= 330 * US for row in assistant["citations"]))
        self.assertIn("trail shelter", assistant["answer"])

    def test_contextual_follow_up_at_recording_start_is_insufficient(self):
        self.source(
            "edgefollow",
            [(0, "The alarm rings in the hall.")],
            speech=[(20, "We should leave now.")],
        )
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Boundary chat", "video", ["edgefollow"], True)
        seed = sessions.send(self.project, convo["id"], "Where does the alarm ring?",
                             None, Event(), cloud=False)
        self.assertTrue(seed["assistant"]["citations"])
        follow = sessions.send(self.project, convo["id"], "What happened before that?",
                               {"turn": seed["turn"], "index": 0}, Event(), cloud=False)
        assistant = follow["assistant"]
        self.assertEqual(assistant["citations"], [])
        contract = answer_contract({"assistant": assistant}, [self.store.source("edgefollow")],
                                   project_id=self.project)
        self.assertEqual(contract.outcome, "insufficient_evidence")

    def test_relation_respects_changed_recording_and_project_scope(self):
        self.source(
            "scope_a",
            [(60, "The cook opens the blue oven.")],
            speech=[(96, "Take the bread out before it burns.")],
        )
        self.source(
            "scope_b",
            [(60, "The crew crosses the cedar bridge.")],
            speech=[(96, "Meet at the trail shelter.")],
        )
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Scope changes", "project", [], True)
        first = sessions.send(self.project, convo["id"],
                              "What did they say right after the cook opened the blue oven?",
                              None, Event(), cloud=False)
        first_refs = [ref["id"] for row in first["assistant"]["citations"] for ref in row["evidence"]]
        self.assertIn("scope_a-speech-96", first_refs)
        sessions.rescope(self.project, convo["id"], "video", ["scope_b"], True)
        with self.assertRaisesRegex(ValueError, "stale"):
            sessions.send(self.project, convo["id"], "What happened after that?",
                          {"turn": first["turn"], "index": 0}, Event(), cloud=False)
        second = sessions.send(self.project, convo["id"],
                               "What did they say right after the crew crossed the cedar bridge?",
                               None, Event(), cloud=False)
        second_refs = [ref["id"] for row in second["assistant"]["citations"] for ref in row["evidence"]]
        self.assertIn("scope_b-speech-96", second_refs)
        self.assertNotIn("scope_a-speech-96", second_refs)
        outside = sessions.send(self.project, convo["id"],
                                "What did they say right after the cook opened the blue oven?",
                                None, Event(), cloud=False)
        self.assertEqual(outside["assistant"]["citations"], [])
        self.assertEqual(outside["assistant"]["outcome"], "insufficient_evidence")

        project_convo = sessions.create(self.project, "Project growth", "project", [], True)
        before = sessions.send(self.project, project_convo["id"],
                               "What did they say right after the cook opened the blue oven?",
                               None, Event(), cloud=False)
        self.assertTrue(before["assistant"]["citations"])
        self.source(
            "scope_c",
            [(60, "The stage lights turn on.")],
            speech=[(96, "Cue the next scene.")],
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            sessions.send(self.project, project_convo["id"], "What happened after that?",
                          {"turn": before["turn"], "index": 0}, Event(), cloud=False)
        grown = sessions.send(self.project, project_convo["id"],
                              "What did they say right after the stage lights turned on?",
                              None, Event(), cloud=False)
        grown_refs = [ref["id"] for row in grown["assistant"]["citations"] for ref in row["evidence"]]
        self.assertIn("scope_c-speech-96", grown_refs)
        self.assertNotIn("scope_a-speech-96", grown_refs)

    def test_relation_runs_through_mocked_hybrid_sse_and_persisted_follow_up(self):
        from dataclasses import replace

        self.source(
            "hybrid",
            [(60, "The cook opens the blue oven."),
             (90, "The cook slides a tray onto the counter.")],
            speech=[(126, "Take the bread out before it burns.")],
        )
        settings = replace(self.settings, cloud_enabled=True, api_key="synthetic-key")
        hybrid = Engine(settings, encoder=Encoder())
        self.addCleanup(hybrid.close)
        hybrid.store.set_workspace_cloud_consent(settings, {"context", "transcripts", "frames"})
        hybrid.project_knowledge.prepare_source("hybrid")
        calls = []

        def infer(source, prompt, schema, images=(), *, kind, **kwargs):
            calls.append(kind)
            if kind == "conversation_answer":
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias = next(iter(packet))
                return dict(claims=[dict(
                    type="fact", text="The cook moves a tray to the counter after the oven opens.",
                    refs=[alias],
                )], uncertainty="", more=[])
            if kind == "conversation_claim_review":
                return dict(verdicts=[dict(claim=1, status="supported")])
            raise AssertionError(f"Unexpected provider call: {kind}")

        root = f"/api/projects/{self.project}/conversations"
        with patch.object(hybrid.reasoner, "infer", side_effect=infer), \
                patch("backend.app.Engine", return_value=hybrid), \
                TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            created = client.post(root, json={
                "name": "Hybrid temporal", "scope": "video", "video_ids": ["hybrid"],
            })
            self.assertEqual(created.status_code, 201, created.text)
            route = root + "/" + created.json()["id"]
            stream = client.post(route + "/messages/stream", json={
                "text": "What happened right after the cook opened the blue oven? Use only the visual evidence.",
                "cloud": True, "request_id": "hybrid-temporal-1",
            })
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertIn("event: complete", stream.text)
            match = re.search(r"event: complete\ndata: ([^\n]+)", stream.text)
            turn = json.loads(match[1])["turn"]
            assistant = turn["assistant"]
            self.assertEqual(assistant["mode"], "deepseek")
            self.assertIn("moves a tray", assistant["answer"])
            self.assertIn("Anchor interval located", assistant["notice"])
            refs = [ref for row in assistant["citations"] for ref in row["evidence"]]
            self.assertEqual([ref["id"] for ref in refs], ["hybrid-90"])
            self.assertEqual(calls, ["conversation_answer", "conversation_claim_review"])

            follow = client.post(route + "/messages", json={
                "text": "What did they say immediately afterward?",
                "anchor": {"turn": turn["turn"], "index": 0}, "cloud": False,
            })
            self.assertEqual(follow.status_code, 201, follow.text)
            follow_assistant = follow.json()["assistant"]
            self.assertEqual(follow_assistant["mode"], "indexed_followup")
            self.assertIn("hybrid-speech-126", [
                ref["id"] for row in follow_assistant["citations"] for ref in row["evidence"]])
            self.assertTrue(all(row["start"] >= 120 * US for row in follow_assistant["citations"]))
            history = client.get(route).json()
            self.assertEqual([item["turn"] for item in history["turns"]], [1, 2])
            self.assertEqual(history["turns"][0]["assistant"]["citations"][0]["start"], 90 * US)
            self.assertTrue(history["turns"][1]["assistant"]["citations"])
            self.assertIsNone(history["pending_request"])


if __name__ == "__main__":
    unittest.main()
