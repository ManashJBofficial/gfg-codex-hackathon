"""Bounded project chat and real MCP stdio smoke against a synthetic dashboard."""
import asyncio
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import site
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import uvicorn

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings, US, encode
from backend.engine import Engine
from backend.store import Store, add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class Task5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(dir=DATA_ROOT, prefix="task5-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.files = []
        for color in ("red", "blue", "green"):
            file = cls.root / (color + ".mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                            f"color={color}:size=160x90:rate=10:d=6", "-c:v", "libx264", "-threads", "1",
                            "-an", str(file)], check=True, timeout=12)
            cls.files.append(file)

    def settings(self, filename):
        return Settings(database=self.root / (filename + ".sqlite3"), observation_seconds=2, chunk_seconds=2,
                        provider="deepseek", cloud_enabled=True, reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                        reasoner_version=DEEPSEEK_VERSION, api_key="synthetic-fixture-key", timeout=2)

    @contextmanager
    def dashboard(self, settings):
        engine = Engine(settings, encoder=Encoder())
        with (patch("backend.app.Engine", return_value=engine),
              patch.object(engine.reasoner, "infer", side_effect=AssertionError("Provider call in a local fixture")),
              TestClient(create_app(settings), base_url="http://127.0.0.1") as client):
            yield engine, client

    def wait_video(self, client, sid):
        deadline = monotonic() + 9
        while monotonic() < deadline:
            source = client.get("/api/sources/" + sid).json()
            if source["status"] == "complete" and source["audio_status"] == "silent":
                return
            sleep(.04)
        self.fail("Synthetic video failed to complete its local stages.")

    def prepare_chat_sources(self, engine, client, *ids):
        # Fixture writes invalidate knowledge after visual and audio indexing has settled.
        for sid in ids:
            engine.project_knowledge.prepare_source(sid)
            response = client.get(f"/api/sources/{sid}")
            self.assertEqual(response.status_code, 200, response.text)
            readiness = response.json()["readiness"]["conversation"]
            self.assertTrue(readiness["ready"], f"Fixture source {sid} is not ready: {readiness['blockers']}")

    def test_retrieval_baseline_observes_the_local_conversation_path(self):
        from scripts.retrieval_baseline import Case, run_case

        settings = replace(self.settings("retrieval-baseline"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, _, source_id, _, _, _ = self.populate(engine, client)
            source = engine.store.source(source_id)
            case = Case("fixture", Path(source["path"]).name, "video", "Find the studio monitor.",
                        "moment", "any", ((0, 2 * US),))
            outcome = run_case(engine, project, case, source)
            self.assertEqual(outcome["failures"], [], outcome)
            self.assertTrue(outcome["retrieval_trace"])
            self.assertTrue(outcome["ranked_candidates"])
            self.assertTrue(outcome["selected_evidence"])
            self.assertEqual(outcome["metrics"]["recall_at_5"], 1)
            self.assertIsNone(outcome["metrics"]["answer_correct"])

            route = f"/api/projects/{project}/conversations"
            session = client.post(route, json={"name": "Retrieval parity", "scope": "video",
                                               "video_ids": [source_id], "include_speech": True})
            self.assertEqual(session.status_code, 201, session.text)
            turn = client.post(f"{route}/{session.json()['id']}/messages", json={"text": case.question, "cloud": False})
            self.assertEqual(turn.status_code, 201, turn.text)
            assistant = turn.json()["assistant"]
            self.assertEqual(assistant["answer"], outcome["answer"])
            self.assertEqual(assistant["evidence_plan"], json.loads(json.dumps(outcome["evidence_plan"])))
            self.assertEqual({(r["video_id"], r["start"], r["end"]) for r in assistant["citations"]},
                             {(r["video_id"], r["start"], r["end"]) for r in outcome["selected_evidence"]})
            engine.reasoner.infer.assert_not_called()

    def test_unrestricted_search_uses_speech_without_claiming_visual_proof(self):
        settings = replace(self.settings("general-speech-search"), cloud_enabled=False, api_key="")
        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            route = f"/api/projects/{project}"
            question = "When did panel PX-22 need repair?"
            visual_wording = "When did panel PX-22 look like it needed repair?"
            transcript_only = visual_wording + "\nUse only the transcript."
            scope = {"scope": "video", "video_ids": [first]}
            source = engine.ask(first, question, persist=False, suggest_visual=False)
            self.assertEqual([row["id"] for row in source["findings"]], [first + "-speech-4"], source)
            for query, include, expected in (
                (question, True, {first + "-speech-4"}),
                (question, False, set()),
                (question + " Use visual evidence only.", True, set()),
                (visual_wording, True, {first + "-speech-4"}),
                (visual_wording, False, set()),
                (visual_wording + " Use visual evidence only.", True, set()),
                (transcript_only, True, {first + "-speech-4"}),
            ):
                response = client.post(route + "/ask", json=scope | {
                    "query": query, "include_transcripts": include, "cloud": False})
                self.assertEqual(response.status_code, 200, response.text)
                answer = response.json()
                refs = {ref["id"] for row in answer["findings"] for ref in row["evidence"]
                        if ref.get("kind") == "transcript"}
                self.assertEqual(refs, expected, answer)
                if query == transcript_only:
                    self.assertEqual(answer["evidence_plan"]["tasks"], ["speech"])
                if expected:
                    self.assertIn("transcript_fts", answer["evidence_plan"]["channels"])
                    if query != transcript_only:
                        self.assertIn("The speech record says", answer["answer"], query)
            engine.reasoner.infer.assert_not_called()

    def test_discovery_workspace_readiness_provenance_and_preview_ranges(self):
        from backend.conversations import conversation_row, coverage_snapshot, normalized_citation
        from backend.evidence import evidence_record

        with self.dashboard(self.settings("discovery-workspace")) as (engine, client):
            project, _, first, second, other, _ = self.populate(engine, client)
            route = f"/api/projects/{project}"
            workspace = route + "/discovery/workspace"
            chat = client.post(route + "/conversations", json={"name": "Shorts", "scope": "video", "video_ids": [first]})
            self.assertEqual(chat.status_code, 201, chat.text)
            conversation = chat.json()["id"]
            with engine.store.connect() as db:
                db.execute("UPDATE source SET status='indexing' WHERE id=?", (second,))
                raw = evidence_record(db, first, first + "-speech-0", kind="transcript")
                item = {"id": raw["id"], "video_id": first, "start": 0, "end": US,
                        "answer": raw["text"], "kind": "transcript", "evidence": [raw]}
                citation = normalized_citation(db, item, [first], True)
                cut = {"video_id": first, "start": 0, "end": US, "evidence": [raw],
                       "title": "Existing reviewed title", "description": raw["text"]}
                assistant = {"answer": raw["text"], "citations": [citation], "recommendations": [
                    cut | {"editorial_status": "in_cut_semantically_reviewed"},
                    cut | {"title": "Unreviewed", "start": 1}]}
                snapshot = coverage_snapshot(db, conversation_row(db, project, conversation))
                db.execute("INSERT INTO conversation_turn(conversation,turn,user_text,assistant,snapshot) VALUES (?,1,?,?,?)",
                           (conversation, "Suggest a cut.", encode(assistant), encode(snapshot)))
            moments = client.get(workspace).json()
            self.assertEqual(moments["excluded_count"], 1)
            self.assertTrue(moments["items"])
            self.assertEqual({item["video_id"] for item in moments["items"]}, {first})
            self.assertFalse(any(item["kind"] in {"transcript", "source_utterances"} for item in moments["items"]))
            self.assertEqual(client.get(workspace, params={"video_id": other}).status_code, 404)
            speech, = client.get(workspace, params={"kind": "speech", "video_id": first, "q": "beacon"}).json()["items"]
            self.assertEqual(speech["kind"], "transcript_match")
            self.assertFalse(speech["preview_frame"]["cited"])
            self.assertTrue(speech["start"] <= speech["preview_frame"]["time"] < speech["end"])
            reviewed, = client.get(workspace, params={"kind": "reviewed"}).json()["items"]
            self.assertEqual(reviewed["title"], "Existing reviewed title")
            self.assertEqual(reviewed["conversation_id"], conversation)
            context = client.get(f"/api/sources/{first}/transcript", params={"start_us": 3*US, "end_us": 5*US}).json()
            self.assertEqual([line["start"] for line in context["items"]], [4*US])
            with engine.store.connect() as db:
                db.execute("DELETE FROM transcript WHERE id=?", (raw["id"],))
            self.assertEqual(client.get(workspace, params={"kind": "reviewed"}).json()["items"], [])

    def test_playback_thumbnail_uses_registered_recording_without_indexing(self):
        settings = replace(self.settings("playback-thumbnails"), auto_index=False, cloud_enabled=False, api_key="")
        with self.dashboard(settings) as (engine, client):
            red = engine.register(self.files[0], start_ingestion=False)["id"]
            blue = engine.register(self.files[1], start_ingestion=False)["id"]
            routes = [f"/api/sources/{sid}/playback-thumbnail?at={2 * US}" for sid in (red, blue)]
            for route, channel in zip(routes, (0, 2)):
                response = client.get(route)
                self.assertEqual(response.status_code, 200, response.text if not response.is_success else "")
                self.assertEqual(response.headers["content-type"], "image/jpeg")
                with Image.open(BytesIO(response.content)) as image:
                    pixel = image.getpixel((image.width // 2, image.height // 2))
                    self.assertGreater(pixel[channel], 200)
                    self.assertLessEqual(max(value for index, value in enumerate(pixel) if index != channel), 20)
            with patch("backend.playback_thumbnail.frames", side_effect=AssertionError("Preview should be cached")):
                self.assertEqual(client.get(routes[0]).status_code, 200)
            with engine.store.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM frame WHERE source IN (?,?)", (red, blue)).fetchone()[0], 0)
            self.assertEqual(client.get(f"/api/sources/{red}/playback-thumbnail?at={7 * US}").status_code, 404)

    def test_project_management_preserves_shared_sources_and_history(self):
        settings = replace(self.settings("project-management"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            original, _, first, second, _, _ = self.populate(engine, client)
            project = client.post("/api/projects", json={"name": "Selects", "description": "First pass"}).json()["id"]
            route = f"/api/projects/{project}"
            source_before = engine.store.view(first)
            for _ in range(2):
                self.assertEqual(client.post(route + "/videos", json={"video_id": first}).status_code, 201)
            self.assertEqual([video["id"] for video in client.get(route).json()["videos"]], [first])
            imported = client.post(route + "/import", json={"paths": [str(self.files[1])], "start_ingestion": False})
            self.assertEqual(imported.json()["videos"][0]["id"], second)
            self.assertEqual(client.patch(route, json={"name": "Edited selects", "description": ""}).status_code, 200)
            chat = client.post(route + "/conversations", json={"name": "Review", "scope": "video", "video_ids": [first]}).json()
            summaries = {item["id"]: item for item in client.get("/api/projects").json()}
            self.assertEqual(summaries[project]["conversation_count"], 1)
            self.assertEqual(summaries[original]["conversation_count"], 0)
            chat_route = route + "/conversations/" + chat["id"]
            self.assertEqual(client.post(chat_route + "/messages", json={"text": "Did they finish it?", "cloud": False}).status_code, 201)
            self.assertEqual(client.delete(route + "/videos/" + second).status_code, 204)
            self.assertIn(second, {video["id"] for video in client.get(f"/api/projects/{original}").json()["videos"]})
            self.assertIn(second, {video["id"] for video in client.get("/api/library").json()["items"]})
            source_after = engine.store.view(first)
            self.assertEqual(source_before["fingerprint"], source_after["fingerprint"])
            self.assertEqual(source_before["coverage"], source_after["coverage"])

        with self.dashboard(settings) as (engine, client):
            saved = client.get(route).json()
            self.assertEqual((saved["name"], saved["description"]), ("Edited selects", ""))
            self.assertEqual([video["id"] for video in saved["videos"]], [first])
            self.assertEqual(saved["conversation_count"], 1)
            history = client.get(chat_route).json()
            self.assertEqual(history["video_ids"], [first])
            self.assertEqual(len(history["turns"]), 1)
            self.assertEqual(client.delete(route).status_code, 204)
            self.assertEqual(client.get(chat_route).status_code, 404)
            self.assertTrue(self.files[0].is_file())
            self.assertEqual(engine.store.view(first)["coverage"], source_before["coverage"])
            self.assertIn(first, {video["id"] for video in client.get(f"/api/projects/{original}").json()["videos"]})

        if os.getenv("ASKYOURFOOTAGE_PROJECT_BROWSER") == "1":
            with self.running_http(settings) as (_, url):
                subprocess.run(["node", str(ROOT / "tests/project_management_browser.mjs"), url.removesuffix("/api"),
                                original, first, second, str(self.files[1])], cwd=ROOT, check=True, timeout=80)

    def test_discovery_workspace_shows_locally_indexed_frames_without_highlights(self):
        settings = replace(self.settings("discovery-local"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            with engine.store.connect() as db:
                db.execute("DELETE FROM observation WHERE source=?", (first,))
            self.prepare_chat_sources(engine, client, first)
            route = f"/api/projects/{project}/discovery/workspace"
            result = client.get(route, params={"video_id": first}).json()
            self.assertEqual(result["items"], [])
            self.assertTrue(result["indexed_frames"])
            frames = client.get(route, params={"video_id": first, "kind": "frames"}).json()["items"]
            self.assertTrue(frames)
            for item in frames + result["indexed_frames"]:
                self.assertEqual(item["video_id"], first)
                self.assertIn(item["kind"], {"indexed_frame", "indexed_visual_change"})
                self.assertEqual(item["preview_frame"]["time"], item["start"])
                self.assertTrue(item["preview_frame"]["cited"])

    def test_local_overview_cites_native_speech_and_respects_speech_exclusion(self):
        settings = replace(self.settings("local-overview"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, _, first, second, _, _ = self.populate(engine, client)
            with engine.store.connect() as db:
                db.execute("DELETE FROM observation WHERE source=?", (first,))
                db.execute("DELETE FROM search WHERE source=? AND kind='observation'", (first,))
                text = "We will test the emergency light after installing the beacon."
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           (first + "-middle-speech", first, 1, 2*US, 3*US, text, "{}"))
                add_text(db, "transcript", first, first + "-middle-speech", 2*US, 3*US, text)
            self.prepare_chat_sources(engine, client, first)
            route = f"/api/projects/{project}/ask"
            question = {"query": "What is happening in this recording? Give me a brief overview with relevant timestamps.",
                        "scope": "video", "video_ids": [first], "cloud": False, "read_only": True}
            response = client.post(route, json=question)
            self.assertEqual(response.status_code, 200, response.text)
            answer = response.json()
            self.assertEqual(answer["tools"], ["overview"])
            self.assertEqual(answer["outcome"], "partial")
            self.assertEqual(answer["mode"], "local")
            self.assertEqual(answer["evidence_plan"]["channels"], ["transcript_passages"])
            self.assertEqual([row["phase"] for row in answer["findings"]], ["Beginning", "Middle", "Ending"])
            self.assertEqual({row["video_id"] for row in answer["findings"]}, {first})
            self.assertIn(text, answer["answer"])
            self.assertNotIn("private passphrase", answer["answer"])
            self.assertEqual(len(answer["contract"]["evidence"]), 3)
            self.assertEqual(answer["provider_usage"]["model_calls"], [])
            visuals = client.post(route, json=question | {"include_transcripts": False}).json()
            self.assertEqual(visuals["evidence_plan"]["channels"], ["indexed_frames"])
            self.assertEqual(len(visuals["findings"]), 3)
            self.assertTrue(all(ref["kind"] == "frame" for row in visuals["findings"] for ref in row["evidence"]))
            self.assertNotIn(text, visuals["answer"])

    def test_detailed_overview_samples_indexes_only_with_verified_frame_consent(self):
        from backend.conversational import converse, format_claims, local_plan, supports_recording_boundary

        question = "Analyze this recording in detail, including what people discuss and the main activities."
        self.assertEqual(local_plan(question)[0]["tool"], "overview")
        self.assertEqual(local_plan("What did people say about the beacon in this recording?")[0]["tool"], "speech")
        formatted = format_claims(
            [{"type": "fact", "text": "In test.mp4, the lamp dims.", "refs": ["E2"]},
             {"type": "fact", "text": "In test.mp4, a red field fills the frame.", "refs": ["E1"]}],
            {"E1": {"start": US}, "E2": {"start": 3*US}}, timeline=True, source_name="test.mp4")
        self.assertEqual(formatted, "- **0:01** A red field fills the frame. [1]\n- **0:03** The lamp dims. [2]")
        closing = {"text": "The recording ends with the lamp dimming.", "refs": ["E1"]}
        self.assertFalse(supports_recording_boundary(closing,
            {"E1": {"video_id": "test", "start": 450*US, "end": 460*US}}, {"test": {"duration": 4200*US}}))
        settings = replace(self.settings("analysis-visual"), decode_backend="cpu", query_seconds=12)
        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            with engine.store.connect() as db:
                db.execute("DELETE FROM observation WHERE source=?", (first,))
                db.execute("DELETE FROM search WHERE source=? AND kind='observation'", (first,))
                for evidence_id, start, end, text in (
                    ("transition", 2*US, 3*US, "We move the monitor next to the panel to check the signal."),
                    ("short-fragment", 3*US, 4*US, "Okay, there we go."),
                ):
                    db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                               (evidence_id, first, 1, start, end, text, "{}"))
                    add_text(db, "transcript", first, evidence_id, start, end, text)
            self.prepare_chat_sources(engine, client, first)
            sample_calls = []
            packet_rows = []

            def provider(source, prompt, schema, images=(), *, kind, **kwargs):
                if kind == "overview_frame_review":
                    images = list(images)
                    self.assertEqual(source["id"], first)
                    self.assertFalse(kwargs.get("transcript"))
                    sample_calls.append([frame.at for _, frame in images])
                    return {alias: "The frame shows a red field." for alias, _ in images}
                return {"claims": [], "uncertainty": "", "more": []}

            engine.reasoner.infer.side_effect = provider
            engine.store.set_workspace_cloud_consent(engine.settings, {"context", "frames", "transcripts"})
            duration = engine.store.source(first)["duration"]
            question = ("Analyze this recording from beginning to end. Identify five distinct activities, explain how "
                        "they progressed, and provide supporting timestamps using both visual and speech evidence where available.")
            prior = {"video_id": first, "start": 0, "end": US, "text": "Prior excerpt"}
            with patch("backend.setup_profile.verified", return_value=True):
                answer = converse(engine, project, [first], question, True, True, Event(), focus=prior, persist=False,
                                  observe_retrieval=lambda stage, rows: packet_rows.extend(rows) if stage == "packet" else None)
                self.assertEqual(answer["tools"], ["progression"])
                self.assertEqual(answer["ranges"], [dict(video_id=first, start=0, end=duration)])
                self.assertIn("indexed_frames", answer["evidence_plan"]["channels"])
                self.assertEqual(answer["outcome"], "partial")
                self.assertIn("5 distinct activities", answer["answer"])
                self.assertEqual(answer["evidence_plan"]["scope_coverage"]["requested_activity_count"], 5)
                self.assertEqual(answer["evidence_plan"]["scope_coverage"]["sources"][first]["retrieved_phases"],
                                 ["Beginning", "Middle", "Ending"])
                self.assertEqual(len(sample_calls), 1)
                self.assertEqual({at * 3 // duration for at in sample_calls[0]}, {0, 1, 2})
                for kind in ("transcript", "frame"):
                    phases = {row["phase"] for row in packet_rows if any(ref["kind"] == kind for ref in row["evidence"])}
                    self.assertEqual(phases, {"Beginning", "Middle", "Ending"})
                self.assertFalse(any(row["answer"] == "Okay, there we go." for row in packet_rows))
                engine.store.set_workspace_cloud_consent(engine.settings, {"context", "transcripts"})
                converse(engine, project, [first], question, True, True, Event(), persist=False)
            self.assertEqual(len(sample_calls), 1)

    def test_conversation_time_scope_keeps_explicit_ranges_and_real_followups(self):
        settings = replace(self.settings("conversation-time-scope"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            duration = engine.store.source(first)["duration"]
            with engine.store.connect() as db:
                for evidence_id, start, end, text in (
                    ("within-range", 2*US, 3*US, "The crew sets the controls before restarting the pump."),
                    ("range-overlap", 3*US, 5*US, "The crew records readings during the pump trial."),
                    ("ending-line", 5*US, duration, "We will log the final result and close the valve."),
                ):
                    db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                               (evidence_id, first, 1, start, end, text, "{}"))
                    add_text(db, "transcript", first, evidence_id, start, end, text)
            self.prepare_chat_sources(engine, client, first)
            root = f"/api/projects/{project}/conversations"
            created = client.post(root, json={"name": "Timeline", "scope": "video", "video_ids": [first]})
            self.assertEqual(created.status_code, 201, created.text)
            session = created.json()["id"]
            url = f"{root}/{session}/messages"
            begun = client.post(url, json={"text": "Analyze only the beginning of this recording.", "cloud": False})
            self.assertEqual(begun.status_code, 201, begun.text)
            first_turn = begun.json()
            self.assertEqual(first_turn["assistant"]["ranges"], [dict(video_id=first, start=0, end=duration//5)])
            self.assertTrue(first_turn["assistant"]["citations"], begun.text)
            anchor = {"turn": first_turn["turn"], "index": 0}
            whole = client.post(url, json={"text": "Analyze the video from the start to the finish and explain how they progressed.",
                                          "anchor": anchor, "cloud": False})
            self.assertEqual(whole.status_code, 201, whole.text)
            assistant = whole.json()["assistant"]
            self.assertEqual(assistant["ranges"], [dict(video_id=first, start=0, end=duration)])
            self.assertEqual({((row["start"] + row["end"]) * 3 // 2) // duration for row in assistant["citations"]},
                             {0, 1, 2})
            for question, start, end, expected_ref in [
                    ("Analyze only the ending of this recording.", duration-duration//5, duration, "ending-line"),
                    ("Summarize what happened between 0:02 and 0:04.", 2*US, 4*US, "within-range")]:
                scoped = client.post(url, json={"text": question, "cloud": False, "anchor": anchor})
                self.assertEqual(scoped.status_code, 201, scoped.text)
                answer = scoped.json()["assistant"]
                self.assertEqual(answer["ranges"], [dict(video_id=first, start=start, end=end)])
                self.assertTrue(answer["citations"], scoped.text)
                self.assertTrue(all(start <= row["start"] < row["end"] <= end for row in answer["citations"]))
                self.assertIn(expected_ref, {ref["id"] for row in answer["citations"] for ref in row["evidence"]})
            next_line = client.post(url, json={"text": "What did they say after that?", "anchor": anchor, "cloud": False})
            self.assertEqual(next_line.status_code, 201, next_line.text)
            followup = next_line.json()["assistant"]
            self.assertEqual(followup["mode"], "indexed_followup")
            self.assertTrue(followup["citations"])
            self.assertTrue(all(row["start"] >= first_turn["assistant"]["citations"][0]["end"]
                                for row in followup["citations"]))
            for subject, should_cite in (("the pump", True), ("giraffes", False)):
                with self.subTest(subject=subject):
                    result = client.post(url, json={
                        "text": f"Summarize what happened with {subject} between 0:02 and 0:04.",
                        "cloud": False,
                    })
                    self.assertEqual(result.status_code, 201, result.text)
                    turn = result.json()
                    self.assertEqual(turn["assistant"]["ranges"], [dict(video_id=first, start=2*US, end=4*US)])
                    refs = {ref["id"] for row in turn["assistant"]["citations"] for ref in row["evidence"]}
                    if should_cite:
                        self.assertIn("within-range", refs, result.text)
                    else:
                        self.assertFalse(refs, result.text)
                        self.assertEqual(turn["contract"]["outcome"], "insufficient_evidence")

    def test_clock_visual_chat_uses_original_frames_with_or_without_history(self):
        from backend.deadline import Budget
        from backend.media import frame_at_clock
        from backend.reaction_verification import inspect_clock_points
        from backend.reasoner import Reasoner

        settings = replace(self.settings("clock-visual"), decode_backend="cpu", query_seconds=12)
        packets = []

        def provider(request):
            parts = json.loads(request.content)["messages"][-1]["content"]
            timestamps = [part["text"] for part in parts[1:] if part["type"] == "text"]
            images = sum(part["type"] == "image_url" for part in parts)
            packets.append((timestamps, images))
            reply = {"description": "F01 shows a red field. " + "The still shows a uniformly red background. " * 8}
            if images == 2:
                reply = {"views": {"F1": "F01 shows a red field.", "F2": "A red field remains visible."},
                         "comparison": "Both F01 and F02 show a red field."}
            return httpx.Response(200, json={"model": "fixture-model",
                "choices": [{"message": {"content": encode(reply)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            source = engine.store.source(first)
            budget = Budget(monotonic() + 4, Event())
            frame = frame_at_clock(source, 350_000, budget.check)
            self.assertEqual(frame.at, 300_000)
            self.assertEqual(frame.flags, 0)
            with patch("backend.reaction_verification.frame_at_clock", return_value=None):
                rows, originals, _, _ = inspect_clock_points(
                    engine.store, engine.reasoner, source, [350_000], "Describe this view.", budget, infer=False)
            fallback, = rows
            self.assertEqual((fallback["requested_at"], fallback["start"]), (350_000, 0))
            self.assertIn("Nearby indexed frame", fallback["answer"])
            self.assertEqual(originals, [])
            with engine.store.connect() as db:
                db.execute("DELETE FROM frame WHERE source=? AND time BETWEEN ? AND ?",
                           (first, 3*US - 750_000, 3*US + 750_000))
            self.prepare_chat_sources(engine, client, first)
            root = f"/api/projects/{project}/conversations"
            created = client.post(root, json={"name": "Clock views", "scope": "video", "video_ids": [first]})
            self.assertEqual(created.status_code, 201, created.text)
            url = f"{root}/{created.json()['id']}/messages"
            consent = {"context", "frames", "transcripts"}
            engine.store.set_workspace_cloud_consent(settings, consent)
            with httpx.Client(transport=httpx.MockTransport(provider)) as transport, patch.object(
                    engine.reasoner, "_client", transport):
                engine.reasoner.infer.side_effect = Reasoner.infer.__get__(engine.reasoner)
                with patch("backend.setup_profile.verified", return_value=True):
                    exact = client.post(url, json={"text": "Describe what is visible on screen at exactly 0:03. "
                                                           "Do not use audio transcripts.", "cloud": True})
                    self.assertEqual(exact.status_code, 201, exact.text)
                    self.assertIn("The image shows a red field.", exact.json()["assistant"]["answer"])
                    anchor = {"turn": exact.json()["turn"], "index": 0}
                    compared = client.post(url, json={"text": "Compare the visual environment at 0:01 and 0:04. "
                                                              "Describe the differences using actual video frames.",
                                                       "cloud": True, "anchor": anchor})
                    self.assertEqual(compared.status_code, 201, compared.text)
                    self.assertEqual(packets, [(["F1 at 3.000s"], 1),
                                               (["F1 at 1.000s", "F2 at 4.000s"], 2)])
                    for response, times in ((exact, [3*US]), (compared, [US, 4*US])):
                        result = response.json()["assistant"]
                        self.assertEqual(result["mode"], "deepseek", response.text)
                        self.assertEqual([row["start"] for row in result["citations"]], times)
                        self.assertEqual(result["evidence_plan"]["channels"], ["original_frames"])
                        self.assertNotRegex(result["answer"], r"\bF0?\d+\b")
                        for row in result["citations"]:
                            self.assertEqual(row["video_id"], first)
                            self.assertEqual(row["kind"], "sampled_frame_observation")
                            ref, = row["evidence"]
                            self.assertEqual((ref["kind"], ref["time"]), ("frame", row["start"]))
                            self.assertEqual(client.get(ref["image_url"]).status_code, 200)
                    visual = "Visually compare 0:02 and 0:05."
                    engine.store.set_workspace_cloud_consent(settings, {"context", "transcripts"})
                    denied = client.post(url, json={"text": visual, "cloud": True})
                    self.assertNotEqual(denied.status_code, 201, denied.text)
                    self.assertIn("frame", denied.json()["detail"].lower())
                engine.store.set_workspace_cloud_consent(settings, consent)
                with patch("backend.setup_profile.verified", return_value=False):
                    unsupported = client.post(url, json={"text": visual, "cloud": True})
                    self.assertNotEqual(unsupported.status_code, 201, unsupported.text)
                    self.assertIn("image capability", unsupported.json()["detail"].lower())
                local = client.post(url, json={"text": visual, "cloud": False})
                self.assertEqual(local.status_code, 201, local.text)
                self.assertEqual(local.json()["assistant"]["mode"], "local")
                self.assertEqual([ref["kind"] for row in local.json()["assistant"]["citations"]
                                  for ref in row["evidence"]], ["frame", "frame"])
                self.assertEqual(len(packets), 2)

    def test_counted_visual_sightings_publish_only_verified_distinct_moments(self):
        from backend.reaction_verification import VISUAL_REQUIREMENTS

        settings = replace(self.settings("occurrence-count"), decode_backend="cpu", query_seconds=12)
        calls = []

        def provider(source, prompt, schema, images=(), *, kind, **kwargs):
            images = list(images)
            calls.append((kind, len(images)))
            self.assertFalse(kwargs.get("transcript"))
            self.assertIn("red field", prompt)
            if kind == "predicate_requirements":
                return {"required": ["presence"]}
            if kind == "visual_occurrence_claim_review":
                self.assertEqual(images, [])
                return {"states": {"presence": "supported"}}
            self.assertEqual(kind, "visual_occurrence_verification")
            self.assertGreater(len(images), 1)
            checks = {name: dict(state="unresolved", observation="", refs=[]) for name in VISUAL_REQUIREMENTS}
            checks["presence"] = dict(state="supported", observation="The red field fills the frame in F01, F02, and F03. "
                                      "Three distinct ordered moments show it.",
                                      refs=[alias for alias, _ in images])
            return {"checks": checks}

        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            engine.store.set_workspace_cloud_consent(settings, {"context", "frames"})
            engine.reasoner.infer.side_effect = provider
            root = f"/api/projects/{project}/conversations"
            created = client.post(root, json={"name": "Sightings", "scope": "video", "video_ids": [first]})
            self.assertEqual(created.status_code, 201, created.text)
            with patch("backend.setup_profile.verified", return_value=True):
                turn = client.post(f"{root}/{created.json()['id']}/messages", json={
                    "text": "Find three distinct moments where the red field is visible.", "cloud": True,
                })
            self.assertEqual(turn.status_code, 201, turn.text)
            self.assertEqual([kind for kind, _ in calls],
                             ["predicate_requirements", "visual_occurrence_verification", "visual_occurrence_claim_review"])
            message = turn.json()
            result = message["assistant"]
            self.assertEqual(message["contract"]["outcome"], "partial")
            self.assertEqual(result["evidence_plan"]["execution"]["count"], 3)
            self.assertIn("Verified 1 of 3", result["answer"])
            self.assertIn("The red field fills the frame.", result["answer"])
            self.assertNotRegex(result["answer"], r"\bF\d+\b|the cited view|distinct ordered moments")
            self.assertEqual(len(result["citations"]), 1)
            self.assertTrue(all(ref["kind"] == "frame" for ref in result["citations"][0]["evidence"]))

    def test_visual_sighting_stream_persists_no_match_and_keeps_provider_failures(self):
        from backend.reaction_verification import VISUAL_REQUIREMENTS
        from backend.reasoner import InvalidModelOutput
        from backend.reasoner_errors import QueryStopped

        settings = replace(self.settings("visual-no-match"), decode_backend="cpu", query_seconds=12)
        calls = []
        broken = Event()
        time_limited = Event()

        def provider(source, prompt, schema, images=(), *, kind, **kwargs):
            calls.append(kind)
            self.assertFalse(kwargs.get("transcript"))
            if kind == "predicate_requirements":
                return {"required": ["presence"]}
            self.assertEqual(kind, "visual_occurrence_verification")
            self.assertTrue(list(images))
            if broken.is_set():
                raise InvalidModelOutput("Model output failed the structured evidence contract at response.checks.")
            if time_limited.is_set() and calls[-2] == "visual_occurrence_verification":
                raise QueryStopped("Synthetic deadline after one completed check.")
            return {"checks": {name: dict(state="unresolved", observation="", refs=[]) for name in VISUAL_REQUIREMENTS}}

        with self.dashboard(settings) as (engine, client), patch("backend.setup_profile.verified", return_value=True):
            project, _, first, second, _, _ = self.populate(engine, client)
            engine.store.set_workspace_cloud_consent(settings, {"context", "frames"})
            engine.reasoner.infer.side_effect = provider
            root = f"/api/projects/{project}/conversations"
            created = client.post(root, json={"name": "Visual search", "scope": "selected", "video_ids": [first, second]})
            self.assertEqual(created.status_code, 201, created.text)
            route = f"{root}/{created.json()['id']}"
            body = {"text": "Find moments where a blue circle is visible. Do not use audio transcripts.", "cloud": True}
            stream = client.post(route + "/messages/stream", json=body | {"request_id": "valid-negative"})
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertIn("event: complete", stream.text)
            self.assertNotIn("event: error", stream.text)
            history = client.get(route).json()
            turn, = history["turns"]
            self.assertEqual(turn["contract"]["outcome"], "insufficient_evidence")
            self.assertEqual(turn["assistant"]["citations"], [])
            self.assertIn("No matching visual occurrence was confirmed", turn["assistant"]["answer"])
            self.assertFalse(history.get("pending_request"))
            broken.set()
            stream = client.post(route + "/messages/stream", json=body | {"request_id": "failed-review"})
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertIn("event: error", stream.text)
            history = client.get(route).json()
            self.assertEqual(len(history["turns"]), 1)
            diagnostic = history["pending_request"]["failure_diagnostics"]
            self.assertIn({"phase": "visual_occurrence_verification", "reason": "malformed_output", "validation": "schema"},
                          diagnostic["failures"])
            broken.clear()
            time_limited.set()
            stream = client.post(route + "/messages/stream", json=body | {"request_id": "bounded-negative"})
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertIn("event: complete", stream.text)
            self.assertNotIn("event: error", stream.text)
            history = client.get(route).json()
            self.assertEqual(len(history["turns"]), 2)
            result = history["turns"][-1]
            self.assertEqual(result["contract"]["outcome"], "insufficient_evidence")
            self.assertIn("time limit prevented checking", result["assistant"]["notice"])
            self.assertIsNone(history["pending_request"])
            self.assertEqual(calls, ["predicate_requirements"] + ["visual_occurrence_verification"] * 2
                             + ["predicate_requirements"] + ["visual_occurrence_verification"] * 2
                             + ["predicate_requirements"] + ["visual_occurrence_verification"] * 2)

    def test_persistent_conversation_switches_speech_sightings_and_exact_views(self):
        from backend.reaction_verification import VISUAL_REQUIREMENTS

        settings = replace(self.settings("mixed-chat"), decode_backend="cpu", query_seconds=12)
        call_kinds = []
        visual_lookups = 0

        def provider(source, prompt, schema, images=(), *, kind, transcript=False, **kwargs):
            nonlocal visual_lookups
            images = dict(images)
            call_kinds.append((kind, [frame.at for frame in images.values()]))
            self.assertFalse(transcript)
            self.assertNotIn("We plan to install beacon", prompt)
            if kind == "predicate_requirements":
                return {"required": ["presence"]}
            if kind == "visual_occurrence_verification":
                visual_lookups += 1
                self.assertTrue(images)
                return {"checks": {name: dict(state="unresolved", observation="", refs=[])
                                   for name in VISUAL_REQUIREMENTS}}
            if kind == "source_clock_frame":
                return {"description": "The original frame shows a red field."}
            self.assertEqual(kind, "source_clock_comparison")
            return {"views": dict.fromkeys(images, "The frame shows a red field."),
                    "comparison": "Both frames show the same red background."}

        with self.dashboard(settings) as (engine, client), patch("backend.setup_profile.verified", return_value=True), patch(
                "backend.setup_profile.default_cloud", return_value=True):
            project, _, first, _, _, _ = self.populate(engine, client)
            engine.reasoner.infer.side_effect = provider
            engine.store.set_workspace_cloud_consent(settings, {"context", "frames"})
            root = f"/api/projects/{project}/conversations"
            created = client.post(root, json={"name": "Mixed evidence", "scope": "video", "video_ids": [first]})
            self.assertEqual(created.status_code, 201, created.text)
            route = f"{root}/{created.json()['id']}"

            def turn(text, **options):
                response = client.post(route + "/messages", json={"text": text} | options)
                self.assertEqual(response.status_code, 201, response.text)
                return response.json()

            speech = turn("What did they say about the beacon?", cloud=False)
            self.assertTrue(speech["assistant"]["citations"])
            self.assertEqual({ref["kind"] for row in speech["assistant"]["citations"]
                              for ref in row["evidence"]}, {"transcript"})
            speech_anchor = {"turn": speech["turn"], "index": 0}
            no_match = turn("Find moments where a blue circle is visible before the screen changes.", anchor=speech_anchor)
            self.assertEqual(no_match["contract"]["outcome"], "insufficient_evidence")
            self.assertEqual(no_match["assistant"]["mode"], "deepseek")
            self.assertEqual(no_match["assistant"]["evidence_plan"]["modalities"], ["visual"])
            self.assertEqual(visual_lookups, 1)
            exact = turn("What is visible at exactly 0:03?", anchor=speech_anchor)
            compare = turn("Compare the visible settings at 0:01 and 0:04 using actual frames.",
                           anchor={"turn": exact["turn"], "index": 0})
            for result, times in ((exact, [3*US]), (compare, [US, 4*US])):
                self.assertEqual(result["assistant"]["mode"], "deepseek")
                self.assertEqual([row["start"] for row in result["assistant"]["citations"]], times)
                self.assertEqual({ref["kind"] for row in result["assistant"]["citations"]
                                  for ref in row["evidence"]}, {"frame"})
            refused = client.post(route + "/messages", json={"text": "What did they say about the beacon?", "cloud": True})
            self.assertEqual(refused.status_code, 503, refused.text)
            self.assertIn("Sharing permissions", refused.json()["detail"])
            later = turn("What did they say about repairing the panel?", cloud=False)
            self.assertTrue(any(
                ref["kind"] == "transcript" and "panel" in ref["text"]
                for row in later["assistant"]["citations"] for ref in row["evidence"]))
            self.assertEqual([kind for kind, _ in call_kinds], ["predicate_requirements", "visual_occurrence_verification",
                                                                 "source_clock_frame", "source_clock_comparison"])
            self.assertEqual(dict(call_kinds)["source_clock_comparison"], [US, 4*US])
            saved = client.get(route).json()
            self.assertEqual([item["turn"] for item in saved["turns"]], [1, 2, 3, 4, 5])
            self.assertIsNone(saved["pending_request"])

    def test_speech_packet_keeps_repeat_and_track_evidence(self):
        from backend.conversation_context import original_dialogue

        settings = replace(self.settings("speech-duplicate-tracks"), decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            _, _, source, _, _, _ = self.populate(engine, client)
            phrase = "We plan to install beacon BX-17."
            with engine.store.connect() as db:
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("mixed-track-copy", source, 2, 0, US, phrase, "{}"))
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("later-repetition", source, 2, 2*US, 3*US, phrase, "{}"))
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           ("distinct-overlap", source, 3, 0, US, "Checking the calibration this morning.", "{}"))
            anchor = dict(video_id=source, evidence=[dict(kind="transcript", start=0, end=US, text=phrase, track=1)])
            passages = original_dialogue(engine.store, {source: engine.store.source(source)}, [anchor], "beacon")
            matches = [passage for passage in passages if passage["answer"] == phrase]
            self.assertEqual(len(matches), 2)
            self.assertEqual({ref["track"] for ref in matches[0]["evidence"]}, {1, 2})
            self.assertEqual(matches[1]["evidence"][0]["id"], "later-repetition")
            self.assertTrue(any(row["id"] == "distinct-overlap" for row in passages))

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI setup acceptance")
    def test_setup_provider_consent_restart_and_chat_attribution(self):
        from backend import credential_vault, setup_mcp
        from backend.reasoner import Reasoner, SETUP_PALETTE, SETUP_POSITIONS

        settings = replace(self.settings("first-launch"), cloud_enabled=False, api_key="", decode_backend="cpu")
        root = "/api/system/setup"
        origin = {"Origin": "http://127.0.0.1"}
        network = []
        provider_mode = {"state": "auth"}

        def mock_provider(request):
            network.append((request.method, request.url.path))
            if provider_mode["state"] == "auth":
                return httpx.Response(401)
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "fixture-multimodal"}]})
            data = json.loads(request.content)
            self.assertIn(data["model"], {"fixture-multimodal", "fixture-replacement"})
            self.assertEqual(data["response_format"]["type"], "json_schema")
            prompt = data["messages"][-1]["content"][0]["text"]
            if "AYF-17" in prompt:
                from base64 import b64decode
                from io import BytesIO
                from PIL import Image

                url = data["messages"][-1]["content"][1]["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/jpeg;base64,"))
                with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as image:
                    pixels = [image.getpixel((x, y)) for y in (64, 192) for x in (64, 192)]
                answer = {position: min(SETUP_PALETTE, key=lambda color: sum(
                    (a - b)**2 for a, b in zip(pixel, SETUP_PALETTE[color])))
                    for position, pixel in zip(SETUP_POSITIONS, pixels)}
                answer["code"] = "AYF-17" if provider_mode["state"] != "unsupported" else "wrong"
            elif provider_mode["state"] == "failed":
                return httpx.Response(503)
            else:
                candidates = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias, row = next(iter(candidates.items()))
                answer = dict(claims=[{"text": row["text"], "refs": [alias]}], uncertainty="", more=[])
            return httpx.Response(200, json={"model": data["model"] + "-reported",
                "usage": {"prompt_tokens": 36, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": encode(answer)}}]})

        original_init = Reasoner.__init__

        def connect(reasoner, config, store):
            original_init(reasoner, config, store)
            reasoner.close()
            reasoner._client = httpx.Client(transport=httpx.MockTransport(mock_provider))

        def app_engine(config):
            return Engine(config, encoder=Encoder())

        secret = "synthetic-dpapi-fixture-key"
        provider = {"source": "managed", "provider": "openai-compatible",
                    "endpoint": "https://fixture.example/v1", "model": "fixture-multimodal", "api_key": secret}
        with (patch.object(credential_vault, "credential_path", lambda identifier: self.root / (identifier + ".dpapi")),
              patch.object(setup_mcp, "DATA_ROOT", self.root),
              patch.object(Reasoner, "__init__", connect), patch("backend.app.Engine", side_effect=app_engine)):
            with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
                engine = client.app.state.engine
                project, _, first, _, _, _ = self.populate(engine, client)
                self.assertFalse(client.get(root).json()["completed"])
                self.assertTrue(client.get(root + "/diagnostics").json()["database_ready"])
                self.assertEqual(client.put(root + "/provider", json=provider).status_code, 403)
                saved = client.put(root + "/provider", json=provider, headers=origin)
                self.assertEqual(saved.status_code, 200, saved.text)
                self.assertNotIn(secret, saved.text)
                self.assertEqual(network, [])
                mcp = client.put(root + "/mcp", json={"project": project, "sources": [first]}, headers=origin)
                self.assertTrue(mcp.json()["grant_valid"])
                self.assertEqual(mcp.json()["grant"]["sources"][first]["modalities"], ["findings", "context"])
                self.assertEqual(client.delete(root + "/mcp", headers=origin).status_code, 204)
                self.assertTrue(saved.json()["provider"]["restart_required"])
                self.assertEqual(saved.json()["privacy"], [])
                self.assertEqual(client.put(root + "/privacy", json={"cloud": True}, headers=origin).status_code, 503)
                self.assertEqual(client.post(root + "/provider-test", json={}, headers=origin).status_code, 503)
                connect_test = {"authorize_network": True}
                guided = {key: value for key, value in provider.items() if key != "api_key"}
                guided |= {"authorize_sharing": True, "approve_paid_inference": True}
                self.assertEqual(client.post(root + "/provider-test", json=connect_test, headers=origin).status_code, 503)
                provider_mode["state"] = "unsupported"
                self.assertTrue(client.post(root + "/provider-test", json=connect_test, headers=origin).json()["model_listed"])
                self.assertEqual(client.post(root + "/connect", json=guided | {"approve_paid_inference": False},
                                             headers=origin).status_code, 503)
                self.assertEqual(client.get("/api/system/provider-usage").json()["attempts"], 0)
                self.assertEqual(client.post(root + "/connect", json=guided, headers=origin).status_code, 503)
                self.assertFalse(client.get(root).json()["provider"]["verified"])
                provider_mode["state"] = "valid"
                activated = client.post(root + "/connect", json=guided, headers=origin)
                self.assertEqual(activated.status_code, 200, activated.text)
                self.assertFalse(activated.json()["provider"]["restart_required"])
                self.assertEqual(activated.json()["provider"]["active_model"], "fixture-multimodal")
                self.assertEqual(client.get("/api/system/provider-usage").json()["attempts"], 2)
                self.assertEqual(activated.json()["privacy"], ["context", "transcripts", "frames"])
                client.put(root, json={"step": 3, "completed": True}, headers=origin).raise_for_status()
                self.assertTrue(client.get(root).json()["default_cloud"])
                self.assertNotIn(secret.encode(), settings.database.read_bytes())
                self.assertTrue(all(secret.encode() not in file.read_bytes() for file in self.root.glob("*.dpapi")))
                route = f"/api/projects/{project}/conversations"
                session = client.post(route, json={"name": "Setup acceptance", "scope": "video", "video_ids": [first]}).json()
                request = dict(text="What is this recording about? Give me a brief overview.", request_id="setup-question")
                response = client.post(route + "/" + session["id"] + "/messages", json=request)
                self.assertEqual(response.status_code, 201, response.text)
                details = response.json()["assistant"]["execution"]
                self.assertEqual(details["mode"], "hybrid")
                self.assertEqual(details["reported_models"], ["fixture-multimodal-reported"])
                streamed = client.post(route + "/" + session["id"] + "/messages/stream", json=request)
                self.assertIn("event: complete", streamed.text)
                self.assertIn("fixture-multimodal-reported", streamed.text)
                provider_mode["state"] = "unsupported"
                rejected = client.post(root + "/connect", json=guided | {"model": "fixture-replacement"}, headers=origin)
                self.assertEqual(rejected.status_code, 503, rejected.text)
                self.assertEqual(client.get(root).json()["provider"]["active_model"], "fixture-multimodal")
                provider_mode["state"] = "valid"
                swapped = client.post(root + "/connect", json=guided | {"model": "fixture-replacement"}, headers=origin)
                self.assertEqual(swapped.status_code, 200, swapped.text)
                self.assertEqual(swapped.json()["provider"]["active_model"], "fixture-replacement")
                changed = client.post(route + "/" + session["id"] + "/messages/stream", json={
                    "text": "What is this recording about?", "request_id": "setup-second-model"})
                self.assertIn("event: complete", changed.text)
                self.assertIn("fixture-replacement-reported", changed.text)
                provider_mode["state"] = "failed"
                fallback = client.post(route + "/" + session["id"] + "/messages", json={
                    "text": "Give me a short overview of this recording.", "cloud": True})
                self.assertEqual(fallback.status_code, 503, fallback.text)
                self.assertEqual(fallback.json()["error"]["code"], "hybrid_unavailable")
                provider_mode["state"] = "auth"
                auth = client.post(route + "/" + session["id"] + "/messages", json={
                    "text": "Summarize the footage with a brief timestamped guide.", "cloud": True})
                self.assertIn("http_401", auth.json()["error"]["details"]["fallback"])
                stream_failure = client.post(route + "/" + session["id"] + "/messages/stream", json={
                    "text": "What is this recording about? Give me a brief high-level summary.",
                    "cloud": True, "request_id": "setup-auth-failure"})
                self.assertIn("hybrid_unavailable", stream_failure.text)
                self.assertNotIn("event: complete", stream_failure.text)
            with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
                state = client.get(root).json()
                self.assertTrue(state["default_cloud"])
                self.assertEqual(state["provider"]["active_model"], "fixture-replacement")
                client.put(root + "/privacy", json={"cloud": False}, headers=origin).raise_for_status()
                self.assertFalse(client.get(root).json()["default_cloud"])
                calls = len(network)
                local = client.post(route + "/" + session["id"] + "/messages", json={"text": request["text"]})
                self.assertEqual(local.json()["assistant"]["execution"]["mode"], "local")
                self.assertEqual(len(network), calls)
                client.put(root + "/provider", json={"source": "local"}, headers=origin).raise_for_status()
                self.assertEqual(list(self.root.glob("*.dpapi")), [])

    def test_provider_change_drains_admitted_work_with_its_original_client(self):
        from unittest.mock import Mock
        from backend.provider_runtime import ProviderRuntime

        before, after = Mock(), Mock()
        runtime = ProviderRuntime("first-model", before)
        with runtime.scope():
            work = runtime.job(lambda: (runtime.active.settings, runtime.active.reasoner))
            with patch("backend.provider_runtime.Reasoner", return_value=after):
                runtime.replace("next-model", None)
            before.close.assert_not_called()
            self.assertEqual(runtime.active.settings, "first-model")
        before.close.assert_not_called()
        self.assertEqual(runtime.active.settings, "next-model")
        self.assertIs(after.authorization_lock, before.authorization_lock)
        self.assertEqual(work(), ("first-model", before))
        before.close.assert_called_once()
        after.close.assert_not_called()
        runtime.close()
        after.close.assert_called_once()

    def test_conversation_creation_retry_search_and_history_after_restart(self):
        settings = replace(self.settings("chat-url-recovery"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, isolated, first, second, _, _ = self.populate(engine, client)
            prefix = f"/api/projects/{project}/conversations"
            new_id = "ab" * 16
            route = f"{prefix}/{new_id}"
            create = {"name": "Review initial footage", "scope": "video", "video_ids": [first]}
            self.assertEqual(client.get(prefix).json(), [])
            for _ in range(2):
                result = client.put(route, json=create)
                self.assertEqual(result.status_code, 201, result.text)
                self.assertEqual(result.json()["id"], new_id)
            self.assertEqual(len(client.get(prefix).json()), 1)
            self.assertEqual(client.put(route, json=create | {"video_ids": [second]}).status_code, 409)
            self.assertEqual(client.put(f"/api/projects/{isolated}/conversations/{new_id}", json=create).status_code, 404)
            payload = {"text": "Find the studio monitor.", "request_id": "stable-first-message", "cloud": False}
            for _ in range(2):
                result = client.post(route + "/messages", json=payload)
                self.assertEqual(result.status_code, 201, result.text)
                self.assertEqual(result.json()["turn"], 1)
            self.assertEqual(client.patch(route, json={"name": "Monitor notes"}).status_code, 200)
            self.assertEqual(client.get(prefix, params={"q": "find the studio"}).json()[0]["id"], new_id)
        with self.dashboard(settings) as (engine, client):
            saved = client.get(route).json()
            self.assertEqual(saved["name"], "Monitor notes")
            self.assertEqual(saved["video_ids"], [first])
            original, = saved["turns"]
            self.assertEqual(original["request_id"], payload["request_id"])
            self.assertEqual(client.get(f"/api/projects/{isolated}/conversations/{new_id}").status_code, 404)
            self.assertEqual(client.delete(route).status_code, 204)
            self.assertEqual(client.get(route).status_code, 404)

    def test_whole_recording_stream_uses_same_packet_with_history_and_keeps_deadline_diagnostics(self):
        import re
        from backend.reasoner import Reasoner

        settings = replace(self.settings("whole-recording-history"), decode_backend="cpu")
        packets = []

        def provider(request):
            payload = json.loads(request.content)
            packets.append(payload["messages"])
            if len(packets) == 1:
                raise httpx.ReadTimeout("Synthetic read timeout", request=request)
            prompt = payload["messages"][-1]["content"][0]["text"]
            if "Independently check draft claims" in prompt:
                return httpx.Response(200, json={"model": "fixture-model",
                    "choices": [{"message": {"content": encode({"verdicts": [{"claim": 1, "status": "supported"}]})}}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 10}})
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            label, evidence = next(iter(packet.items()))
            answer = {"claims": [{"type": "fact", "text": evidence["text"], "refs": [label]}],
                      "uncertainty": "", "more": []}
            return httpx.Response(200, json={"model": "fixture-model",
                "choices": [{"message": {"content": encode(answer)}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 20}})

        with self.dashboard(settings) as (engine, client):
            project, _, first, _, _, _ = self.populate(engine, client)
            engine.store.set_workspace_cloud_consent(settings, {"context", "transcripts"})
            root = f"/api/projects/{project}/conversations"
            body = {"name": "Scope comparison", "scope": "video", "video_ids": [first]}
            existing = client.post(root, json=body).json()["id"]
            fresh = client.post(root, json=body).json()["id"]
            old_route, new_route = root + "/" + existing, root + "/" + fresh
            earlier = client.post(old_route + "/messages", json={"text": "Find the studio monitor.", "cloud": False})
            self.assertEqual(earlier.status_code, 201, earlier.text)
            self.assertTrue(earlier.json()["assistant"]["citations"], earlier.text)
            text = "Analyze this recording from beginning to end. Identify five distinct activities."
            question = {"text": text, "cloud": True, "request_id": "existing-analysis",
                        "anchor": {"turn": earlier.json()["turn"], "index": 0}}
            stream = "/messages/stream"

            def event(response, name):
                self.assertEqual(response.status_code, 200, response.text)
                return next(json.loads(line) for line in re.findall(
                    r"event: " + name + r"\ndata: ([^\n]+)", response.text))

            with httpx.Client(transport=httpx.MockTransport(provider)) as transport, patch.object(
                    engine.reasoner, "_client", transport):
                engine.reasoner.infer.side_effect = Reasoner.infer.__get__(engine.reasoner)
                response = client.post(old_route + stream, json=question)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("event: complete", response.text)
                self.assertNotIn("event: error", response.text)
                fallback = event(response, "complete")["turn"]
                assistant = fallback["assistant"]
                self.assertEqual(assistant["mode"], "local")
                self.assertEqual(assistant["outcome"], "partial")
                self.assertEqual(assistant["execution"]["requested_mode"], "hybrid")
                self.assertIn("deadline", assistant["execution"]["fallback"])
                self.assertIn("Local fallback (deadline)", assistant["notice"])
                diagnostics = assistant["diagnostics"]
                self.assertEqual(diagnostics["route"], "broad_progression")
                self.assertEqual(diagnostics["tool"], "progression")
                self.assertEqual(diagnostics["failure_phase"], "synthesis")
                self.assertEqual(diagnostics["failure_reason"], "deadline")
                self.assertTrue(any(item.get("phase") == "synthesis" and item.get("reason") == "deadline"
                                    for item in assistant["failures"]))
                self.assertGreater(diagnostics["stages_ms"]["provider_conversation_answer"], 0)
                self.assertGreater(diagnostics["context_bytes"], 0)
                self.assertNotIn(text, json.dumps(diagnostics))
                self.assertEqual(len(packets), 1)
                history = client.get(old_route).json()
                self.assertEqual(len(history["turns"]), 2)
                self.assertEqual(history["turns"][-1]["assistant"]["notice"], assistant["notice"])
                self.assertIsNone(history["pending_request"])
                replay = event(client.post(old_route + stream, json=question), "complete")["turn"]
                self.assertEqual(replay["assistant"]["notice"], assistant["notice"])
                self.assertEqual(len(packets), 1)
                new_turn = event(client.post(new_route + stream, json={
                    "text": text, "cloud": True, "request_id": "fresh-analysis"}), "complete")["turn"]
                self.assertEqual(new_turn["assistant"]["mode"], "deepseek", new_turn["assistant"].get("failures"))
                self.assertEqual(new_turn["assistant"]["ranges"],
                                 [dict(video_id=first, start=0, end=engine.store.source(first)["duration"])])
                self.assertEqual(len(packets), 2)
                self.assertEqual(packets[0], packets[1])
                longer = event(client.post(new_route + stream, json={
                    "text": "Walk me through how this recording develops from beginning to end.",
                    "cloud": True, "request_id": "fresh-longer", "longer_budget": True}), "complete")["turn"]
                self.assertEqual(longer["assistant"]["mode"], "deepseek", longer["assistant"].get("failures"))
                self.assertTrue(longer["assistant"]["diagnostics"]["budget"]["longer_budget"])
                self.assertEqual(longer["assistant"]["diagnostics"]["budget"]["query_seconds"], 60)
                self.assertEqual(len(packets), 3)

    def test_chat_stream_progress_reconnect_stop_and_restart(self):
        from backend.config import key
        from backend.conversational import converse
        from backend.evidence import evidence_record
        from backend.telemetry import progress

        settings = replace(self.settings("chat-stream"), cloud_enabled=False, api_key="", decode_backend="cpu")
        with self.dashboard(settings) as (engine, client):
            project, isolated, first, _, _, _ = self.populate(engine, client)
            chat = client.post(f"/api/projects/{project}/conversations", json={
                "name": "Stream test", "scope": "video", "video_ids": [first]}).json()["id"]
            with engine.store.connect() as db:
                speech = evidence_record(db, first, first + "-speech-0", kind="transcript")
        path = f"/projects/{project}/conversations/{chat}"
        release = Event()
        invocations = []

        def gated(*args, **kwargs):
            text, cancelled = args[3], args[6]
            invocations.append(text)
            progress("retrieval")
            if text == "Wait for cancellation":
                if not cancelled.wait(5):
                    raise AssertionError("The explicit stop did not reach the running request.")
            elif text == "Fail the stream":
                from backend.reasoner import ModelError
                raise ModelError("Mock provider was unavailable.")
            elif text == "Suggest Shorts":
                cut = dict(video_id=first, start=speech["start"], end=speech["end"], evidence=[speech])
                item = cut | dict(id=speech["id"], kind="transcript", answer=speech["text"],
                                  title="Planning a beacon", recommended_clip=cut,
                                  editorial_status="in_cut_semantically_reviewed")
                return dict(answer=speech["text"], findings=[item], mode="local")
            elif text == "Measure gated stream":
                cancelled.wait(1.4)  # Synthetic timing gate. The production stream has no delay.
            elif text == "Find the studio monitor.":
                if not release.wait(5):
                    raise AssertionError("The client did not release the test response.")
            return converse(*args, **kwargs)

        def events(response):
            name = None
            for line in response.iter_lines():
                if line.startswith("event: "):
                    name = line[7:]
                if line.startswith("data: "):
                    yield name, json.loads(line[6:])

        question = dict(text="Find the studio monitor.", request_id="stream-first", cloud=False)
        stop = dict(text="Wait for cancellation", request_id="stream-cancel", cloud=False)
        post = path + "/messages/stream"
        with (patch("backend.conversational.converse", side_effect=gated),
              patch("backend.chat_streams.HEARTBEAT_SECONDS", .05), self.running_http(settings) as (_, url),
              self.streaming_proxy(url) as target, httpx.Client(base_url=target, timeout=5) as client):
            with client.stream("POST", post, json=question) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["x-accel-buffering"], "no")
                early = []
                for kind, body in events(response):
                    early.append(kind)
                    if kind == "heartbeat":
                        break
                self.assertIn("progress", early)
                self.assertIn("heartbeat", early)
                self.assertNotIn("answer_delta", early)
            self.assertEqual(client.get(path).json()["pending_request"]["state"], "running")
            self.assertEqual(client.delete(post + "/" + question["request_id"]).status_code, 409)
            release.set()
            streamed = list(events(client.post(post, json=question)))
            self.assertEqual(streamed[-1][0], "complete")
            answer = streamed[-1][1]["turn"]
            self.assertEqual("".join(body["text"] for kind, body in streamed if kind == "answer_delta"),
                             answer["assistant"]["answer"])
            self.assertEqual(dict(streamed)["evidence"]["citations"], answer["assistant"]["citations"])
            self.assertEqual(dict(streamed)["recommendations"]["items"], answer["assistant"]["recommendations"])
            self.assertEqual(client.post(path + "/messages", json=question).json()["assistant"], answer["assistant"])
            self.assertEqual(invocations, [question["text"]])
            self.assertEqual(client.post(post.replace(project, isolated), json=question).status_code, 404)
            with client.stream("POST", post, json=stop) as response:
                feed = events(response)
                self.assertEqual(next(feed)[0], "accepted")
                for kind, detail in feed:
                    if kind == "progress" and detail["phase"] == "retrieval":
                        break
                self.assertIn(stop["text"], invocations)
                self.assertEqual(client.post(post + "/" + stop["request_id"] + "/stop").status_code, 204)
                failure = list(feed)[-1]
                self.assertEqual(failure[0], "error")
                self.assertEqual(failure[1]["code"], "cancelled")
            self.assertEqual(dict(events(client.post(post, json=stop)))["error"]["code"], "cancelled")
            self.assertEqual(invocations, [question["text"], stop["text"]])
            self.assertEqual(client.delete(post + "/" + stop["request_id"]).status_code, 204)
            self.assertIsNone(client.get(path).json()["pending_request"])
            failed = dict(text="Fail the stream", request_id="stream-failed", cloud=False)
            self.assertEqual(dict(events(client.post(post, json=failed)))["error"]["code"], "provider_unavailable")
            self.assertEqual(dict(events(client.post(post, json=failed)))["error"]["code"], "failed")
            retry = failed | {"retry_id": "same-retry-attempt"}
            self.assertEqual(dict(events(client.post(post, json=retry)))["error"]["code"], "provider_unavailable")
            self.assertEqual(dict(events(client.post(post, json=retry)))["error"]["code"], "failed")
            self.assertEqual(dict(events(client.post(post, json=retry | {"retry_id": "later-retry-attempt"})))["error"]["code"],
                             "provider_unavailable")
            self.assertEqual(dict(events(client.post(post, json=retry)))["error"]["code"], "failed")
            self.assertEqual(invocations.count(failed["text"]), 3)
            cuts = dict(events(client.post(post, json=dict(text="Suggest Shorts", request_id="stream-shorts", cloud=False))))
            self.assertEqual(cuts["recommendations"]["items"][0]["title"], "Planning a beacon")
            self.assertEqual(cuts["recommendations"]["items"], cuts["complete"]["turn"]["assistant"]["recommendations"])
            if os.getenv("ASKYOURFOOTAGE_STREAM_PROXY") == "1":
                subprocess.run(["node", str(ROOT / "tests/stream_timing_browser.mjs"),
                                target.removesuffix("/api"), "/api" + post],
                               cwd=ROOT, check=True, timeout=28)
        interrupted = dict(text="Resume this question", anchor=None, cloud=False, request_id="stream-crashed")
        with Store(settings.database).connect() as db:
            db.execute("""INSERT INTO conversation_stream_request(conversation,request_key,digest,payload,state)
                          VALUES (?,?,?,?,'running')""",
                       (chat, interrupted["request_id"], key(interrupted["text"], None, False), encode(interrupted)))
        with self.dashboard(settings) as (_, restarted):
            self.assertEqual(restarted.get("/api" + path).json()["pending_request"]["state"], "interrupted")
            self.assertEqual(dict(events(restarted.post("/api" + post, json=interrupted)))["error"]["code"], "interrupted")
            self.assertEqual(restarted.get("/api" + path).json()["turns"][0]["assistant"], answer["assistant"])

    @contextmanager
    def streaming_proxy(self, backend):
        if os.getenv("ASKYOURFOOTAGE_STREAM_PROXY") != "1":
            yield backend
            return
        with socket.socket() as port_probe:
            port_probe.bind(("127.0.0.1", 0))
            port = port_probe.getsockname()[1]
        frontend = ROOT / "frontend"
        url = f"http://127.0.0.1:{port}/api"
        with subprocess.Popen(["node", str(frontend / "node_modules/vite/bin/vite.js"), "preview",
                               "--host", "127.0.0.1", "--port", str(port), "--strictPort"], cwd=frontend,
                              env=os.environ | {"ASKYOURFOOTAGE_API_URL": backend.removesuffix("/api")},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proxy:
            try:
                deadline = monotonic() + 8
                with httpx.Client(timeout=1) as client:
                    while monotonic() < deadline and proxy.poll() is None:
                        try:
                            if client.get(url + "/projects").is_success:
                                break
                        except httpx.TransportError:
                            pass
                        sleep(.05)
                    else:
                        self.fail("Vite did not start its loopback streaming proxy.")
                yield url
            finally:
                if proxy.poll() is None:
                    proxy.terminate()
                    try:
                        proxy.wait(3)
                    except subprocess.TimeoutExpired:
                        proxy.kill()
                        proxy.wait(2)

    def test_discovery_workspace_restores_reviewed_moments_and_rechecks_evidence(self):
        from backend.evidence import evidence_record

        question = ("Identify five distinct significant moments from the selected footage. "
                    "Explain what changed using the cited evidence.")
        settings = self.settings("discovery-review")
        with self.dashboard(settings) as (engine, client):
            project, isolated, first, second, _, _ = self.populate(engine, client)
            route = f"/api/projects/{project}"
            session = client.post(route + "/conversations", json={
                "name": "Discover moments", "scope": "selected", "video_ids": [first, second]}).json()
            with engine.store.connect() as db:
                raw = evidence_record(db, first, first + "-speech-0", kind="transcript")
            reviewed = {"id": "synthetic-reviewed-moment", "video_id": first, "start": 0, "end": US,
                        "answer": "Speech report: The team states its decision to install a beacon.",
                        "kind": "reviewed_event_context", "sequence_phase": "During",
                        "event_index": 1, "evidence": [raw]}
            result = {"answer": reviewed["answer"], "findings": [reviewed],
                      "mode": "deepseek", "outcome": "partial",
                      "evidence_plan": {"execution": {"tool": "events"}}}
            message = route + "/conversations/" + session["id"] + "/messages"
            with patch("backend.conversational.converse", return_value=result | {"mode": "local"}):
                response = client.post(message, json={"text": question, "cloud": True})
            self.assertEqual(response.status_code, 201, response.text)
            self.assertFalse(any(item["kind"] == "reviewed_moment"
                                 for item in client.get(route + "/discovery/workspace").json()["items"]))
            # Substitute the already-reviewed engine result. The HTTP route and SQLite write are real.
            with patch("backend.conversational.converse", return_value=result):
                response = client.post(message, json={"text": question, "cloud": True})
            self.assertEqual(response.status_code, 201, response.text)
        with self.dashboard(settings) as (engine, client):
            workspace = route + "/discovery/workspace"

            def moments(path, **params):
                return [item for item in client.get(path, params=params).json()["items"]
                        if item["kind"] == "reviewed_moment"]

            saved, = moments(workspace, video_id=first)
            self.assertEqual(saved["description"], reviewed["answer"])
            self.assertEqual(saved["conversation_id"], session["id"])
            self.assertEqual(saved["evidence"][0]["id"], raw["id"])
            self.assertEqual(moments(workspace, video_id=second), [])
            self.assertEqual(moments(f"/api/projects/{isolated}/discovery/workspace"), [])
            with engine.store.connect() as db:
                db.execute("DELETE FROM transcript WHERE id=?", (raw["id"],))
            self.assertEqual(moments(workspace), [])

    def populate(self, engine, client):
        project = client.post("/api/projects", json={"name": "Studio", "automatic_reasoning": False}).json()["id"]
        isolated = client.post("/api/projects", json={"name": "Private studio", "automatic_reasoning": False}).json()["id"]
        route = f"/api/projects/{project}"

        def import_video(target, path):
            response = client.post(target + "/import", json={"paths": [str(path)]})
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(response.json()["errors"], [])
            sid = response.json()["videos"][0]["id"]
            self.wait_video(client, sid)
            return sid

        first = import_video(route, self.files[0])
        prior = engine.store.view(first)["coverage"]["anchors"]
        second = import_video(route, self.files[1])
        other = import_video(f"/api/projects/{isolated}", self.files[2])
        self.assertEqual(engine.store.view(first)["coverage"]["anchors"], prior)
        self.assertEqual(client.put(route + "/order", json={"video_ids": [first, second]}).status_code, 204)

        def observation(db, video, at, text):
            frame = db.execute("SELECT id,time,pts,time_base FROM frame WHERE source=? ORDER BY ABS(time-?) LIMIT 1",
                               (video, at*US)).fetchone()
            eid = video + "-view-" + str(at)
            body = dict(environment="Studio", visible_entities=[], activities=[], events=[text], state_changes=[],
                        progression=text, evidence=[dict(frame) | {"kind": "frame", "image_url": "/api/evidence/" + frame["id"]}],
                        uncertainty="")
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       (eid, video, at*US, (at+2)*US, encode(body), "fixture", "active"))
            add_text(db, "observation", video, eid, at*US, (at+2)*US, text)
            return eid

        def transcript(db, video, start, text):
            eid = video + "-speech-" + str(start)
            db.execute("INSERT INTO transcript VALUES(?,?,?,?,?,?,?)",
                       (eid, video, 1, start*US, (start+1)*US, text, "{}"))
            add_text(db, "transcript", video, eid, start*US, (start+1)*US, text)

        with engine.store.connect() as db:
            for sid in (first, second, other):
                db.execute("UPDATE source SET context_version='active' WHERE id=?", (sid,))
            first_view = observation(db, first, 0, "The studio monitor switches on.")
            observation(db, first, 2, "The crate is moved behind the counter.")
            observation(db, second, 2, "Beacon BX-17 was installed.")
            observation(db, second, 4, "The crate is moved behind the counter.")
            observation(db, other, 0, "A secret studio monitor switches on.")
            transcript(db, first, 0, "We plan to install beacon BX-17.")
            transcript(db, first, 4, "We need to repair panel PX-22.")
            transcript(db, second, 0, "The private passphrase is jasmine cactus.")
        self.prepare_chat_sources(engine, client, first, second, other)
        ready = client.get(route + "/context")
        self.assertEqual(ready.status_code, 200, ready.text)
        self.assertTrue(any(link["state"] == "supported" for link in ready.json()["relationships"]))
        self.assertTrue(ready.json()["unresolved"])
        return project, isolated, first, second, other, first_view

    def test_chat_discovery_restart_and_cloud_scope(self):
        settings = self.settings("chat")
        with self.dashboard(settings) as (engine, client):
            project, isolated, first, second, other, original = self.populate(engine, client)
            route = f"/api/projects/{project}"
            result = client.post(route + "/query", json={"query": "Find the studio monitor."}).json()
            self.assertEqual({item["video_id"] for item in result["findings"]}, {first})
            chat = client.post(route + "/conversations", json={"name": "Studio edit", "scope": "project"}).json()
            suffix = "/conversations/" + chat["id"]

            def ask(text, **values):
                response = client.post(route + suffix + "/messages", json={"text": text, **values})
                self.assertEqual(response.status_code, 201, response.text)
                return response.json()

            with engine.store.connect() as db:
                db.execute("UPDATE source SET status='indexing' WHERE id=?", (second,))
            try:
                self.assertTrue(client.get("/api/sources/" + first).json()["readiness"]["conversation"]["ready"])
                self.assertFalse(client.get("/api/sources/" + second).json()["readiness"]["conversation"]["ready"])
                self.assertEqual(client.post(route + "/ask", json={"query": "Find the studio monitor.",
                    "scope": "project", "video_ids": []}).status_code, 409)
                self.assertEqual(client.post(route + "/ask", json={"query": "Find the studio monitor.",
                    "scope": "video", "video_ids": [first]}).status_code, 200)
            finally:
                with engine.store.connect() as db:
                    db.execute("UPDATE source SET status='complete' WHERE id=?", (second,))
            first_turn = ask("Find the studio monitor.")
            cite = first_turn["assistant"]["citations"][0]
            self.assertEqual(cite["video_id"], first)
            self.assertEqual(client.get(cite["playback"], headers={"Range": "bytes=0-23"}).status_code, 206)
            follow = ask("What happened after that?")
            self.assertEqual(follow["assistant"]["mode"], "timeline")
            self.assertEqual(follow["assistant"]["citations"][0]["start"], 2*US)
            outcome = ask("Where was beacon BX-17 installed?")
            matches = outcome["assistant"]["citations"]
            index = next(i for i, item in enumerate(matches) if item["video_id"] == second)
            completion = ask("Did they eventually complete it?", anchor={"turn": outcome["turn"], "index": index})
            self.assertEqual(completion["assistant"]["relationships"][0]["state"], "supported")
            self.assertEqual({ref["video_id"] for ref in completion["assistant"]["citations"]}, {first, second})
            earlier = ask("Show me the earlier discussion.", anchor={"turn": outcome["turn"], "index": index})
            self.assertEqual(earlier["assistant"]["mode"], "earlier_discussion")
            self.assertEqual({cite["video_id"] for cite in earlier["assistant"]["citations"]}, {first, second})
            similar = ask("Find similar moments in other recordings.", anchor={"turn": follow["turn"], "index": 0})
            self.assertEqual({ref["video_id"] for ref in similar["assistant"]["citations"]}, {second})
            found = client.get(route + "/discovery").json()
            self.assertTrue(found["short_form"] and found["narrative_sequences"])
            self.assertTrue(all(item["answer"] and item["citations"] for item in found["suggested_questions"]))
            self.assertTrue(all(item["kind"] == "editorial_candidate" for item in found["short_form"]))
            self.assertEqual(client.get(f"/api/projects/{isolated}" + suffix).status_code, 404)
            self.assertEqual(client.post(f"/api/projects/{isolated}" + suffix + "/messages",
                                         json={"text": "Tell me about the previous answer."}).status_code, 404)
            self.assertEqual(client.patch(route + suffix, json={"name": "Review notes"}).json()["name"], "Review notes")
            self.assertEqual(len(client.get(route + suffix + "?limit=2").json()["turns"]), 2)
            self.assertEqual(client.get(route + suffix + "?limit=2").json()["next_before"], 5)
            self.assertEqual({row["video_id"] for row in client.get(route + "/queue").json()}, {first, second})
            with engine.store.connect() as db:
                db.execute("DELETE FROM observation WHERE id=?", (original,))
            archived = client.get(route + suffix).json()["turns"][0]["assistant"]
            self.assertTrue(archived["stale"])
            self.assertEqual(archived["citations"], [])
            scope = dict(endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION)
            first_source = engine.store.source(first)
            with self.assertRaises(ConfigurationError):
                engine.reasoner.authorize(first_source, {"frames", "context"})
            self.assertEqual(client.post("/api/sources/" + first + "/consent",
                                         json=scope | {"modalities": ["frames", "context"]}).status_code, 202)
            engine.reasoner.authorize(first_source, {"frames", "context"})
            privacy = client.get("/api/sources/" + first + "/privacy").json()
            self.assertEqual(privacy["authorized"], dict(frames=True, context=True, transcripts=False))
            with self.assertRaises(ConfigurationError):
                engine.reasoner.authorize(first_source, {"transcripts"})
            with self.assertRaises(ConfigurationError):
                engine.reasoner.authorize(engine.store.source(other), {"frames", "context"})

        with self.dashboard(settings) as (_, restarted):
            history = restarted.get(route + suffix).json()
            self.assertEqual(history["name"], "Review notes")
            self.assertEqual(len(history["turns"]), 6)
            self.assertEqual(history["turns"][1]["user"]["text"], "What happened after that?")
            self.assertEqual(history["turns"][3]["assistant"]["mode"], "completion")

    def test_existing_trigger_upgrade_supports_repeated_fusion_checkpoints(self):
        settings = self.settings("trigger")
        old = Store(settings.database)
        with old.connect() as db:
            db.execute("DELETE FROM dashboard_migration WHERE name='knowledge_trigger_guard_v2'")
            db.execute("DROP TRIGGER knowledge_multimodal_update")
            db.execute("""CREATE TRIGGER knowledge_multimodal_update AFTER UPDATE ON multimodal
                          BEGIN INSERT OR IGNORE INTO knowledge_dirty VALUES (NEW.source); END""")
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                          visual_version,encoder,context_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                       ("legacy", "fixture", "hash", 0, 0, 0, US, "[]", 0, "visual", "encoder", "active"))
        old.save_multimodal(old.source("legacy"), {"version": 1})
        upgraded = Store(settings.database)
        upgraded.save_multimodal(upgraded.source("legacy"), {"version": 2})
        updated = upgraded.source("legacy")["revision"]
        upgraded.save_multimodal(upgraded.source("legacy"), {"version": 2})
        self.assertEqual(upgraded.source("legacy")["revision"], updated)
        self.assertEqual(upgraded.multimodal("legacy", "active"), {"version": 2})
        with upgraded.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM knowledge_dirty WHERE source='legacy'").fetchone()[0], 1)

    @contextmanager
    def running_http(self, settings):
        engine = Engine(settings, encoder=Encoder())
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(settings), log_level="error", timeout_graceful_shutdown=3))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        with (patch("backend.app.Engine", return_value=engine),
              patch.object(engine.reasoner, "infer", side_effect=AssertionError("Unexpected provider call"))):
            worker.start()
            try:
                deadline = monotonic() + 8
                while not server.started and monotonic() < deadline:
                    sleep(.04)
                self.assertTrue(server.started, "Loopback fixture failed to start.")
                yield engine, f"http://127.0.0.1:{port}/api"
            finally:
                server.should_exit = True
                worker.join(6)
                listener.close()
                self.assertFalse(worker.is_alive())

    def test_real_mcp_stdio_tools_no_writes_and_recipient_scope(self):
        settings = self.settings("mcp")
        with self.dashboard(settings) as (engine, client):
            project, isolated, first, second, other, _ = self.populate(engine, client)
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        with self.running_http(settings) as (engine, url):
            grant_path = self.root / "agent-grant.json"
            grant = dict(recipient="synthetic-local-agent", projects=[project], sources={
                sid: dict(fingerprint=engine.store.source(sid)["fingerprint"], modalities=modalities)
                for sid, modalities in ((first, ["findings", "context", "transcripts"]),
                                        (second, ["findings", "context"]), (other, ["findings", "context"]))
            })

            def save_grant():
                grant_path.write_text(json.dumps(grant), encoding="utf-8")

            def snapshot():
                with engine.store.connect() as db:
                    return [(table, [tuple(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")])
                            for table in ("source", "observation", "transcript", "verification", "investigation",
                                          "project_relation", "project_knowledge_summary", "conversation_turn")]

            parameters = StdioServerParameters(command=sys.executable, args=["-B", str(ROOT / "scripts/mcp_stdio.py")],
                cwd=str(ROOT), env=dict(VIDEO_MCP_URL=url, VIDEO_MCP_RECIPIENT=grant["recipient"],
                                        VIDEO_MCP_GRANT=str(grant_path)))
            # Finish the asynchronous projection before measuring writes caused by MCP calls.
            engine.project_knowledge.refresh(project)
            engine.project_knowledge.refresh(isolated)
            prior = snapshot()

            async def smoke():
                async with stdio_client(parameters) as (reader, writer):
                    async with ClientSession(reader, writer) as session:
                        await session.initialize()

                        async def call(name, **arguments):
                            result = await session.call_tool(name, arguments)
                            self.assertFalse(result.isError, result.content)
                            return result

                        def payload(result):
                            return result.structuredContent or json.loads(result.content[0].text)

                        reported = {tool.name: tool for tool in (await session.list_tools()).tools}
                        self.assertEqual(set(reported), {"list_projects", "list_videos", "get_context",
                                                         "search_moments", "get_evidence"})
                        self.assertTrue(all(tool.annotations.readOnlyHint for tool in reported.values()))
                        self.assertEqual(payload(await call("list_projects"))["status"], "consent_required")
                        save_grant()
                        listed = payload(await call("list_projects"))
                        self.assertEqual([item["id"] for item in listed["projects"]], [project])
                        videos = payload(await call("list_videos", project_id=project))
                        self.assertEqual({item["id"] for item in videos["videos"]}, {first, second})
                        self.assertNotIn("transcript_segments", next(item for item in videos["videos"]
                                                                    if item["id"] == second)["coverage"])
                        self.assertEqual(payload(await call("list_videos", project_id=isolated))["status"], "consent_required")
                        context = payload(await call("get_context", project_id=project, focus_video_id=second,
                                                     focus_start_us=2*US, focus_end_us=4*US))
                        self.assertTrue(any(link["kind"] == "fulfillment" and link["state"] == "supported"
                                            for link in context["project_context"]["relationships"]))
                        self.assertNotIn("jasmine cactus", json.dumps(context))
                        with engine.store.connect() as db:
                            db.execute("UPDATE source SET status='indexing' WHERE id=?", (second,))
                        try:
                            blocked = payload(await call("get_context", project_id=project))
                            self.assertEqual(blocked["status"], "processing")
                            self.assertEqual([row["source_id"] for row in blocked["blocked"]], [second])
                        finally:
                            with engine.store.connect() as db:
                                db.execute("UPDATE source SET status='complete' WHERE id=?", (second,))
                        speech = payload(await call("search_moments", project_id=project,
                                                     question="What was said about installing beacon BX-17?"))
                        self.assertNotIn(other, json.dumps(speech))
                        self.assertTrue(any(hit["kind"] == "transcript" for group in speech["results"]
                                            for hit in group["intervals"]))
                        masked = payload(await call("search_moments", project_id=project, scope="video", video_id=second,
                                                      question="What was said about the jasmine cactus?"))
                        self.assertTrue(all(not row["intervals"] for row in masked["results"]))
                        search = payload(await call("search_moments", project_id=project, scope="video", video_id=first,
                                                     question="Find the studio monitor."))
                        hit = search["results"][0]["intervals"][0]
                        arguments = dict(finding_id=hit["finding_id"], evidence_id=hit["evidence_ids"][0], include_image=True)
                        evidence = payload(await call("get_evidence", **arguments))
                        self.assertEqual(evidence["source_id"], first)
                        self.assertEqual(evidence["image_status"], "consent_required")
                        self.assertIsInstance(evidence["pts"], int)
                        grant["sources"][first]["modalities"].append("frames")
                        save_grant()
                        image = await call("get_evidence", **arguments)
                        self.assertTrue(any(block.type == "image" for block in image.content))
                        del grant["sources"][first]
                        save_grant()
                        self.assertEqual(payload(await call("get_evidence", **arguments))["status"], "consent_required")

            asyncio.run(asyncio.wait_for(smoke(), timeout=28))
            self.assertEqual(snapshot(), prior)

    def test_setup_advanced_fields_and_openai_provider_cost_visibility(self):
        from backend import credential_vault, provider_usage
        settings = replace(self.settings("openai-cost"), provider="openai-compatible",
                           reasoner_url="https://fixture.example/v1", reasoner_model="fixture-model",
                           reasoner_version="structured-vision-v1", timeout=5)
        origin = {"Origin": "http://127.0.0.1"}
        root = "/api/system/setup"
        body = {"source": "managed", "provider": "openai-compatible",
                "endpoint": "https://fixture.example/v1", "model": "fixture-model",
                "api_key": "synthetic-fixture-key", "context_window": 32768, "max_output_tokens": 2048,
                "prices_per_million": {"input": 2.0, "cached_input": 0.5, "output": 4.0}}
        with TemporaryDirectory(dir=DATA_ROOT) as credential_dir, \
                patch.object(credential_vault, "credential_path",
                             lambda identifier: Path(credential_dir) / (identifier + ".dpapi")), \
                self.dashboard(settings) as (engine, client):
            saved = client.put(root + "/provider", json=body, headers=origin)
            self.assertEqual(saved.status_code, 200, saved.text)
            provider = saved.json()["provider"]
            self.assertEqual(provider["capabilities"]["structured_output"], "json_schema")
            self.assertTrue(provider["capabilities"]["vision"])
            self.assertEqual(provider["limits"]["context_window"], 32768)
            self.assertEqual(provider["limits"]["max_output_tokens"], 2048)
            self.assertEqual(provider["limits"]["prices_per_million"],
                             {"input": 2.0, "cached_input": 0.5, "output": 4.0})
            nested = {key: value for key, value in body.items()
                      if key not in {"api_key", "context_window", "max_output_tokens", "prices_per_million"}}
            nested["limits"] = {"context_window": 16384, "max_output_tokens": 1024,
                                "prices_per_million": {"input": 1.0, "cached_input": 0.25, "output": 2.0}}
            updated = client.put(root + "/provider", json=nested, headers=origin)
            self.assertEqual(updated.status_code, 200, updated.text)
            limits = updated.json()["provider"]["limits"]
            self.assertEqual((limits["context_window"], limits["max_output_tokens"]), (16384, 1024))
            self.assertEqual(limits["prices_per_million"],
                             {"input": 1.0, "cached_input": 0.25, "output": 2.0})
            day = provider_usage.utc_day()
            with engine.store.connect() as db:
                db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,status,
                    input_tokens,output_tokens,cache_input_tokens) VALUES (?,?,?,?,?,?,?,?,?)""",
                           (day, "openai-compatible", "fixture-model", 100, 0, "ok",
                            1_000_000, 500_000, 200_000))
            usage = client.get("/api/system/provider-usage").json()
            self.assertEqual(usage["attempts"], 1)
            self.assertEqual(usage["provider_cost"]["reported_usage_estimate_usd"], 1.85)
            self.assertEqual(usage["provider_cost"]["model"], "fixture-model")
            self.assertEqual(usage["provider_cost"]["basis"], "provider_profile_prices")
            self.assertEqual(usage["estimated_cost"], usage["provider_cost"])
            self.assertEqual(usage["deepseek_flash_cost"]["reported_usage_estimate_usd"], 0.0)
            self.assertEqual(usage["deepseek_flash_cost"]["model"], "deepseek-flash")
