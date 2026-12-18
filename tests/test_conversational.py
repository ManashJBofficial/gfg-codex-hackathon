"""Synthetic saved evidence. No media decoding or private provider calls."""
import json
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from backend.app import create_app
from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings, US, encode
from backend.conversational import answer_prompt, converse, local_plan, temporal_records
from backend.conversation_context import attach_transcript_context
from backend.conversations import Conversations, TurnChanged
from backend.engine import Engine
from backend.intent import mixed_clock_visual_request
from backend.store import add_text, revise
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class ConversationalTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(dir=DATA_ROOT, prefix="assistant-test-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.settings = Settings(database=self.root / "fixture.sqlite3", provider="deepseek", cloud_enabled=True,
                                 reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                                 reasoner_version=DEEPSEEK_VERSION, api_key="fixture",
                                 auto_index=False, ingest_reasoning=False, timeout=5)
        self.engine = Engine(self.settings, encoder=Encoder())
        self.addCleanup(self.engine.close)
        self.store = self.engine.store
        self.project = self.project_id("Synthetic documentary")
        self.other = self.project_id("Other project")
        self.source("first", self.project, [(0, "The expedition sorts supplies at the harbor."),
                    (890, "The crew crosses the cedar footbridge."), (1490, "A blue lantern lights the archive."),
                    (930, "The crew stops at a trail shelter."),
                    (1450, "The guide examines a stone marker."),
                    (1750, "The closing scene shows a repaired brass beacon BX-17.")])
        self.source("second", self.project, [(0, "A camera pans over the meadow."),
                    (1600, "Brass beacon BX-17 was repaired."),
                    (1780, "In the closing scene, a steamboat reaches the pier.")])
        self.source("private", self.other, [(0, "A private purple submarine departs.")])
        self.engine.projects.order(self.project, ["first", "second"])
        self.speech("first", 200, "We looked for treasure maps because they show the safe route.")
        self.speech("first", 240, "The equipment includes a compass and two warm jackets.")
        self.speech("first", 260, "We plan to repair brass beacon BX-17.")
        self.speech("first", 280, "We need to find the missing river chart.")
        self.engine.reasoner.close()
        self.calls = []
        self.engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(self.provider))

    def project_id(self, name):
        return self.engine.projects.create(dict(name=name, description="", auto_ingest=False,
                                                automatic_reasoning=False))["id"]

    def source(self, sid, project, scenes):
        path = self.root / (sid + ".mp4")
        blob = ("Synthetic saved-index fixture " + sid).encode()
        path.write_bytes(blob)
        with self.store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                visual_version,encoder,status,context_status,context_version,audio_status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sid, str(path), sha256(blob).hexdigest(), len(blob), path.stat().st_mtime_ns, 0, 1800*US, "[]", 0,
                 "fixture", "synthetic-clip", "complete", "complete", "active", "silent"))
            db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)", (sid, 0, 1800*US, len(scenes), 0, 0))
            for at, text in scenes:
                ref = f"{sid}-{at}"
                db.execute("INSERT INTO image VALUES (?,?,?)", (ref, b"fixture", 0))
                db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)", (ref, sid, at*US, at, "1/1", ref, 1))
                body = dict(environment="", visible_entities=[], activities=[], events=[text], state_changes=[],
                            progression=text, uncertainty="", evidence=[dict(id=ref, kind="frame", time=at*US)])
                db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                           (ref, sid, at*US, min(at+30, 1800)*US, encode(body), "fixture", "active"))
                add_text(db, "observation", sid, ref, at*US, min(at+30, 1800)*US, text)
        self.engine.projects.add(project, sid)

    def speech(self, sid, at, text):
        with self.store.connect() as db:
            ref = f"{sid}-speech-{at}"
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)", (ref, sid, 1, at*US, (at+4)*US, text, "{}"))
            add_text(db, "transcript", sid, ref, at*US, (at+4)*US, text)

    def provider(self, request):
        data = json.loads(request.content)
        self.calls.append(data)
        prompt = data["messages"][-1]["content"][0]["text"]
        if "Return a JSON plan" in prompt:
            intent = getattr(self, "structured_intent", None) or (
                "editorial" if ("recap" in prompt.casefold() or "shorts" in prompt.casefold()) else "search")
            answer = dict(
                intent=intent, scope="project",
                required_modalities=["visual"], optional_modalities=["speech"],
                excluded_modalities=[], reach="targeted",
                channels=["observations", "visual"], source_ordinals=[], reference=0,
                count=0, count_min=0, count_max=0, window_position="none",
                each_mode="none", total_mode="none", distinct=False,
                chronological=False, non_overlap=False, disposition="plan",
                at=-1, start=-1, end=-1, each_min=-1, each_max=-1, each_preferred=-1,
                total_min=-1, total_max=-1, total_preferred=-1, window_seconds=-1)
        elif "Write engaging short-form editorial concepts" in prompt:
            packet = json.loads(prompt.rsplit("In-cut evidence: ",1)[1])
            alias = next(iter(packet))
            answer = dict(concepts=[dict(id=alias,title="A clear opening",description="An event takes place.",
                         why="It gives the viewer a concise example.",hook="What changes here?")])
        elif " Indexed candidates: " in prompt:
            packet = json.loads(prompt.rsplit(" Indexed candidates: ", 1)[1])
            events = []
            for alias, rows in packet.items():
                bridge = next((ref for ref, row in rows.items()
                               if row["phase"] == "During" and "crosses the cedar footbridge" in row["text"]), None)
                events.append(dict(id=alias, state="supported" if bridge else "irrelevant", phases=[
                    dict(phase="During", description="The crew crosses the cedar footbridge.", refs=[bridge])
                ] if bridge else []))
            answer = dict(events=events)
        elif "Verify each proposed concept" in prompt:
            packet = json.loads(prompt.rsplit("In-cut evidence: ",1)[1])
            answer = dict(verdicts=[dict(id=alias,supported=True,duplicate_of="",
                refs=[item["ref"] for lane in packet[alias].values() for item in lane][:1]) for alias in packet])
        elif "Independently check draft claims" in prompt:
            answer = dict(verdicts=getattr(self, "review_verdicts", [
                dict(claim=1, status="unsupported" if getattr(self, "unrelated_claim", False) else "supported")]))
        elif getattr(self, "corrective_speech", False):
            self.speech_drafts = getattr(self, "speech_drafts", 0) + 1
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            claims = []
            if self.speech_drafts == 2:
                alias = next(alias for alias, row in packet.items() if "safe route" in row["text"])
                claims.append(dict(text="They sought the treasure maps to find the safe route.", refs=[alias]))
            answer = dict(claims=claims, uncertainty="", more=[])
        elif hasattr(self, "draft_claims"):
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            def resolve(ref):
                if not ref.startswith("@"):
                    return ref
                return next(alias for alias, record in packet.items() if ref[1:] in record["text"])
            answer = dict(claims=[claim | {"refs": [resolve(ref) for ref in claim["refs"]]}
                                  for claim in self.draft_claims], uncertainty="", more=[])
        elif getattr(self, "expand", False) and len(self.calls) == 2:
            answer = dict(claims=[], uncertainty="", more=[dict(
                tool="search", query="cedar footbridge", part="none", seconds=0, span_seconds=0, video=0)])
        elif getattr(self, "expand", False):
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            alias = next(alias for alias, row in packet.items() if "cedar footbridge" in row["text"])
            answer = dict(claims=[dict(text="The crew crosses the cedar footbridge.", refs=[alias])],
                          uncertainty="", more=[])
        elif getattr(self, "editorial_response", False):
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            alias, candidate = next(iter(packet.items()))
            second = list(packet)[1]
            answer = dict(claims=[dict(text=candidate["text"], refs=[alias, second],
                                      title=candidate["text"].rstrip("."),
                                      why="This gives viewers a self-contained scene.",
                                      angle="Use the action as an opening beat.")], uncertainty="", more=[])
        else:
            text = ("A crocodile attacks the harbor." if getattr(self, "unrelated_claim", False)
                    else "The closing scene shows a repaired brass beacon BX-17.")
            packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1]) if " Evidence: " in prompt else {}
            beacon = next((alias for alias, row in packet.items() if "brass beacon" in str(row.get("text", ""))), "E3")
            answer = dict(claims=[dict(text=text,
                                       refs=["E99" if getattr(self, "bad_citation", False) else beacon])],
                          uncertainty="", more=[])
        return httpx.Response(200, json=dict(model="deepseek-flash", usage=dict(prompt_tokens=120, completion_tokens=36),
                              choices=[dict(finish_reason="stop", message=dict(content=encode(answer)))]))

    def test_inflight_additive_checkpoint_keeps_answer_and_mutation_rejects_it(self):
        previous = self.engine.reasoner._client
        self.addCleanup(previous.close)
        action = "add"
        changed = False

        def provider(request):
            nonlocal changed
            response = self.provider(request)
            prompt = json.loads(request.content)["messages"][-1]["content"][0]["text"]
            if not changed and " Navigation: " in prompt:
                changed = True
                with self.store.connect() as db:
                    if action == "add":
                        db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                                   ("late-uncited", "first", 1, 21 * US, 22 * US, "Additional metadata.", "{}"))
                        revise(db, "first")
                    elif action == "replace":
                        db.execute("UPDATE observation SET body=json_set(body,'$.progression','Replaced.') "
                                   "WHERE id='first-1750'")
                        revise(db, "first")
                    else:
                        db.execute("DELETE FROM consent WHERE source='first'")
            return response

        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(provider))
        query = "What happened at the end of the recording?"
        result = self.ask(query, speech=False, cloud=True)
        self.assertTrue(changed)
        self.assertEqual(result["mode"], "deepseek", result)
        self.assertTrue(any(row["id"] == "first-1750" for row in result["findings"]), result)
        action, changed = "replace", False
        with self.assertRaisesRegex(TurnChanged, "cited evidence changed"):
            self.ask(query, speech=False, cloud=True)
        action, changed = "revoke", False
        with self.assertRaisesRegex(TurnChanged, "authorization changed"):
            self.ask(query, speech=False, cloud=True)

    def ask(self, query, ids=("first",), **options):
        return converse(self.engine, self.project, list(ids) if ids else None, query,
                        options.get("speech", True), options.get("cloud", False), Event(),
                        focus=options.get("focus"), persist=options.get("persist", False))

    def test_temporal_questions_compare_actual_source_offsets(self):
        before = self.engine.ask("first", "tell me about the last part of the video what is it about",
                                 suggest_visual=False, persist=False)
        self.assertEqual(before["verdict"], "insufficient")
        with patch.object(self.engine, "ask", side_effect=AssertionError("Temporal route reached keyword or CLIP search")):
            cases = [
                ("tell me about the last part of the video what is it about", "brass beacon", 1440, 1800),
                ("How does the recording start?", "harbor", 0, 300),
                ("What happens in the middle?", "cedar footbridge", 720, 1080),
                ("What was happening around 25 minutes?", "blue lantern", 1485, 1515),
                ("Give me the final few minutes.", "brass beacon", 1620, 1800),
            ]
            for query, fact, left, right in cases:
                with self.subTest(query=query):
                    result = self.ask(query)
                    self.assertIn(fact, result["answer"])
                    self.assertEqual(result["ranges"], [dict(video_id="first", start=left*US, end=right*US)])
                    self.assertTrue(all(row["start"] < right*US and row["end"] > left*US and row["evidence"]
                                        for row in result["findings"]))
            result = self.ask("At the end of the second recording, what do we see?", ids=None)
            self.assertIn("steamboat", result["answer"])
            self.assertEqual({row["video_id"] for row in result["findings"]}, {"second"})
            result = self.ask("What happened after that?", focus=dict(video_id="first", start=890*US, end=920*US))
            self.assertEqual(result["ranges"][0]["start"], 920*US)
            self.assertIn("trail shelter", result["answer"])
            self.assertTrue(all(row["start"] >= 920*US for row in result["findings"]))
        self.assertEqual(self.calls, [])

    def test_speech_objectives_discovery_comparison_and_negative(self):
        for query, fact in [
            ("Why were they looking for treasure maps?", "safe route"),
            ("What equipment did they discuss?", "compass"),
            ("What were they trying to accomplish?", "repair brass beacon"),
        ]:
            with self.subTest(query=query):
                result = self.ask(query, ids=None)
                self.assertIn(fact, result["answer"])
                self.assertTrue(result["findings"])
        ideas = self.ask("Give me five interesting video ideas.", ids=None)
        self.assertFalse(ideas["findings"])
        self.assertGreater(ideas["editorial_review"]["unreviewed"], 0)
        overall = self.ask("What happened across both recordings?", ids=None)
        self.assertEqual({row["video_id"] for row in overall["findings"]}, {"first", "second"})
        self.assertEqual(self.ask("Did they fight a crocodile?", ids=None)["findings"], [])
        self.assertEqual(self.ask("Did they finish their quest?", ids=None)["findings"], [])
        pair = self.ask("Which earlier plans were completed later?", ids=None)
        self.assertEqual({row["video_id"] for row in pair["findings"] if row.get("status") == "supported"},
                         {"first", "second"})
        self.assertNotIn("purple submarine", overall["answer"])
        scoped = self.ask("Explain the entire project.", ids=None)["knowledge_context"]
        self.assertGreater(scoped["included_relationships"], 0)
        self.assertEqual({row["video_id"] for row in scoped["source_versions"]}, {"first", "second"})

    def test_provider_consent_citations_cache_and_scope(self):
        result = self.ask("Tell me about the last part.", speech=False, cloud=True, persist=True)
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["failures"][0]["reason"], "authorization")
        source = self.store.source("first")
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        blocked = self.ask("What happens at the end?", ids=None, speech=False, cloud=True)
        self.assertEqual(blocked["attempts"], 0)
        shadow = self.ask("Tell me about the last part.", speech=True, cloud=True)
        self.assertEqual(shadow["attempts"], 0)
        allowed = self.ask("Tell me about the last part.", speech=False, cloud=True, persist=True)
        self.assertEqual(allowed["mode"], "deepseek")
        self.assertEqual(allowed["attempts"], 1)
        self.assertIn("brass beacon", allowed["answer"])
        self.assertEqual(allowed["findings"][0]["start"], 1750*US)
        self.assertTrue(all(part["type"] == "text" for call in self.calls for part in call["messages"][-1]["content"]))
        self.assertFalse(any("tools" in call for call in self.calls))
        cached = self.ask("Tell me about the last part.", speech=False, cloud=True, persist=True)
        self.assertTrue(cached["cached"])
        self.assertEqual(cached["attempts"], 0)
        self.bad_citation = True
        fallback = self.ask("Describe the ending.", speech=False, cloud=True)
        self.assertEqual(fallback["mode"], "local")
        self.assertEqual([entry["reason"] for entry in fallback["failures"]], ["citation_validation"] * 2)
        self.bad_citation, self.unrelated_claim = False, True
        wrong = self.ask("What happened toward the end?", speech=False, cloud=True)
        self.assertEqual(wrong["mode"], "local")
        self.assertEqual(wrong["attempts"], 3)
        self.assertNotIn("crocodile", wrong["answer"])
        self.assertTrue(all(item["reason"] == "citation_validation" for item in wrong["failures"]))
        from backend.conversational import provider_failure
        from backend.reasoner import ModelError, RateLimited

        for error, reason in [(ModelError("DeepSeek inference timed out."), "provider_timeout"),
                              (RateLimited(1), "rate_limit"),
                              (ModelError("DeepSeek rejected inference (HTTP 503)."), "http_503")]:
            self.assertEqual(provider_failure(error, Event(), "synthesis")["reason"], reason)
        self.assertEqual(source["fingerprint"], self.store.source("first")["fingerprint"])
        with patch("backend.app.Engine", return_value=self.engine), TestClient(
            create_app(self.settings), base_url="http://127.0.0.1"
        ) as client:
            route = f"/api/projects/{self.project}"
            self.assertEqual(client.post(route+"/ask", json=dict(query="The end", scope="video",
                                                                  video_ids=["private"])).status_code, 404)
            self.engine.project_knowledge.refresh(self.project)
            chat = client.post(route+"/conversations", json=dict(name="Review")).json()["id"]
            topic = route+"/conversations/"+chat
            first = client.post(topic+"/messages", json={"text":"Describe the ending."})
            self.assertEqual(first.status_code, 201, first.text)
            self.assertEqual(client.patch(topic+"/scope", json=dict(scope="video", video_ids=["first"])).status_code, 200)
            history = client.get(topic).json()
            self.assertTrue(history["turns"][0]["assistant"]["stale"])
            self.assertFalse(history["turns"][0]["assistant"]["citations"])

    def test_negative_speech_and_visual_reaction_keep_provenance(self):
        self.speech("first", 400, "They said that everybody laughed while filming a different scene.")
        with self.store.connect() as db:
            db.execute("""UPDATE observation SET body=json_set(body, '$.events',
                json_array('The group laughs together.')) WHERE id='first-0'""")
        missing = self.ask("What did they say about neutron exposure?")
        self.assertEqual(missing["findings"], [])
        self.assertEqual(self.ask("Where did they repair a telescope?")["findings"], [])
        visible = self.ask("When did the group laugh?")
        self.assertTrue(visible["visual_investigation"])
        self.assertIn("Indexed visual suggestion", visible["answer"])
        self.assertEqual([ref["kind"] for row in visible["findings"] for ref in row["evidence"]], ["frame"])
        audible = self.ask("When can we hear off-screen laughter?")
        self.assertEqual(audible["findings"], [])
        self.assertFalse(audible["visual_investigation"])
        self.assertEqual(self.ask("Did they eventually finish it?")["findings"], [])

    def test_personal_stories_use_distinct_parts_of_the_recording(self):
        source = self.store.source("first")
        episodes = []
        for at, subject in ((0, "my training in the bakery"), (400, "our trip in the rain"),
                            (800, "the misplaced camera on set"), (1200, "their first reading in the theatre"),
                            (1600, "a difficult reunion with my sister")):
            text = f"I remember {subject} and what happened afterward."
            self.speech("first", at, text)
            ref = {"id": f"first-speech-{at}", "kind": "speech"}
            episode = dict(start=at*US, end=(at+15)*US,
                           title=text, discussion={"text": text, "references": [ref]})
            episodes.append(episode)
        self.store.save_multimodal(source, {"episodes": episodes})
        result = self.ask("Choose five memorable personal stories.")
        self.assertEqual(result["tools"], ["stories"])
        self.assertEqual(len(result["findings"]), 5)
        self.assertEqual({row["episode_start"] for row in result["findings"]},
                         {0, 400*US, 800*US, 1200*US, 1600*US})

    def test_bounded_expansion_and_cancellation(self):
        from backend.project_search import search_project

        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.expand = True
        query = "Which bridge and shelter were shown?"

        def initial_shelter(engine, project, scope, ids, lookup, *args, **kwargs):
            # The second lookup must reach evidence the first lookup did not supply.
            lookup = "trail shelter" if lookup == query else lookup
            return search_project(engine, project, scope, ids, lookup, *args, **kwargs)

        with patch("backend.conversational.search_project", side_effect=initial_shelter) as search:
            result = self.ask(query, speech=False, cloud=True)
        self.assertEqual(result["evidence_plan"]["execution"]["origin"], "provider")
        self.assertEqual([call.args[3:5] for call in search.call_args_list],
                         [(["first"], query), (["first"], "cedar footbridge")])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["tools"], ["search", "search"])
        self.assertEqual(result["mode"], "deepseek")
        self.assertEqual(result["findings"][0]["start"], 890*US)
        cancelled = Event()
        cancelled.set()
        calls = len(self.calls)
        partial = converse(self.engine, self.project, ["first"], query, False, True, cancelled)
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(partial["attempts"], 0)
        self.assertFalse(partial["findings"])

    def test_resolved_tool_controls_retrieval_and_synthesis(self):
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.structured_intent = "overview"
        result = self.ask("Which parts should I know about?", speech=False, cloud=True)
        self.assertEqual(result["tools"], ["overview"])
        self.assertEqual(result["evidence_plan"]["tasks"], ["overview"])
        self.assertEqual(result["evidence_plan"]["execution"]["objective"], "overview")
        self.assertTrue(any(" Navigation: " in call["messages"][-1]["content"][0]["text"] for call in self.calls))

    def test_temporal_events_publish_only_reviewed_predicate_matches(self):
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        pool = [
            dict(id=f"first-{at}", video_id="first", start=at*US, end=(at+30)*US,
                 kind="ai_observation", answer=text, evidence=[{"id": f"first-{at}", "kind": "frame"}])
            for at, text in ((890, "The crew crosses the cedar footbridge."),
                             (930, "The crew stops at a trail shelter."))
        ]
        question = ("Find three moments where the crew crosses obstacles. "
                    "Explain what happened immediately before, during and after each crossing.")
        with patch("backend.conversational.discovery_pool", return_value=pool), patch(
            "backend.conversational.rank_shortlist", return_value=(pool, len(pool))
        ):
            result = self.ask(question, speech=False, cloud=True)
        self.assertEqual(result["tools"], ["events"])
        self.assertEqual(result["evidence_plan"]["execution"]["count"], 3)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["outcome"], "partial")
        self.assertEqual({row["event_index"] for row in result["findings"]}, {1})
        self.assertIn("crosses the cedar footbridge", result["answer"])
        self.assertNotIn("trail shelter", result["answer"])
        self.assertTrue(any(call["kind"] == "event_context_review" for call in result["provider_usage"]["model_calls"]))

    def test_http_anchored_next_speech_keeps_direction_and_modality(self):
        self.speech("first", 245, "Bring spare batteries for the lantern.")
        self.speech("first", 235, "This was the preceding note.")
        allow_projection = Event()
        projection_committed = Event()
        refresh = self.engine.project_knowledge.refresh_pending

        def refresh_after_initial_request():
            if allow_projection.is_set():
                refresh()
                if self.engine.view("first")["readiness"]["conversation"]["ready"]:
                    projection_committed.set()

        with patch.object(self.engine.project_knowledge, "refresh_pending", refresh_after_initial_request), patch(
            "backend.app.Engine", return_value=self.engine
        ), TestClient(
            create_app(self.settings), base_url="http://127.0.0.1"
        ) as client:
            project = f"/api/projects/{self.project}"
            route = project+"/conversations"
            chat = client.post(route, json=dict(name="Adjacent speech", scope="video", video_ids=["first"])).json()
            route += "/"+chat["id"]+"/messages"
            seed = dict(text="What equipment did they discuss?", cloud=False)
            blocked = client.post(route, json=seed)
            self.assertEqual(blocked.status_code, 409, blocked.text)
            error = blocked.json()["error"]
            self.assertEqual(error["code"], "scope_not_ready")
            self.assertTrue(error["retryable"])
            self.assertEqual([row["stage"] for row in error["details"]["blockers"]], ["knowledge"])

            allow_projection.set()
            self.engine.ingestion.wake.set()
            if not projection_committed.wait(timeout=10):
                status = client.get(project+"/readiness", params={"video_id": "first"})
                self.fail(f"Background knowledge projection did not become ready within 10 seconds: {status.text}")
            first = client.post(route, json=seed)
            self.assertEqual(first.status_code, 201, first.text)
            turn = first.json()
            self.assertEqual(turn["turn"], 1)
            index = next(i for i, citation in enumerate(turn["assistant"]["citations"])
                         if any(ref["start"] == 240*US for ref in citation["evidence"] if ref["kind"] == "transcript"))
            second = client.post(route, json=dict(text="What did they say immediately afterward?", cloud=False,
                                                 anchor=dict(turn=turn["turn"], index=index)))
            self.assertEqual(second.status_code, 201, second.text)
            answer = second.json()["assistant"]
            self.assertIn("Bring spare batteries", answer["answer"])
            self.assertNotIn("preceding note", answer["answer"])
            self.assertTrue(all(ref["kind"] == "transcript" and ref["start"] >= 244*US
                                for citation in answer["citations"] for ref in citation["evidence"]))

    def test_persistent_corrective_speech_draft_can_use_unspent_review(self):
        self.corrective_speech = True
        self.engine.consent("first", ["context", "transcripts"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        # The general grant does not authorize sharing transcript text.
        with self.assertRaises(ConfigurationError):
            self.engine.reasoner.authorize(self.store.source("first"), {"context", "transcripts"})
        self.engine.project_knowledge.prepare_source("first")
        with patch("backend.app.Engine", return_value=self.engine), TestClient(
            create_app(self.settings), base_url="http://127.0.0.1"
        ) as client:
            consent = client.post("/api/sources/first/speech-consent", json=dict(
                endpoint=DEEPSEEK_URL, model=DEEPSEEK_MODEL, version=DEEPSEEK_VERSION))
            self.assertEqual(consent.status_code, 204, consent.text)
            route = f"/api/projects/{self.project}/conversations"
            chat = client.post(route, json=dict(name="Reviewed speech", scope="video", video_ids=["first"])).json()
            response = client.post(route+"/"+chat["id"]+"/messages", json=dict(
                text="What did they say about treasure maps?", cloud=True))
            self.assertEqual(response.status_code, 201, response.text)
            answer = response.json()["assistant"]
            self.assertEqual(answer["mode"], "deepseek", answer["failures"])
            kinds = [call["kind"] for call in answer["provider_usage"]["model_calls"]]
            self.assertEqual(kinds[-3:], ["conversation_answer", "conversation_answer", "conversation_claim_review"])
            self.assertEqual(kinds.count("conversation_claim_review"), 1)
            self.assertIn("They sought the treasure maps to find the safe route.", answer["answer"])
            self.assertEqual([packet["attempt"] for packet in answer["synthesis_packets"]], [1, 2])
            for packet in answer["synthesis_packets"]:
                self.assertTrue(packet["response_received"])
                self.assertTrue(any("first-speech-200" in row["evidence_ids"] for row in packet["candidates"]))
            self.assertTrue(any(ref["id"] == "first-speech-200" and ref["kind"] == "transcript"
                                for citation in answer["citations"] for ref in citation["evidence"]))

    def test_temporal_review_expands_into_previously_unreviewed_candidates_once(self):
        scenes = [(60*i, f"The crew rests at camp {i}.") for i in range(10)] + [
                  (600, "The crew crosses the cedar footbridge.")]
        self.source("later", self.project, scenes)
        self.engine.consent("later", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        pool = [dict(id=f"later-{at}", video_id="later", start=at*US, end=(at+30)*US, kind="ai_observation",
                     answer=text, evidence=[{"id": f"later-{at}", "kind": "frame"}]) for at, text in scenes]
        query = ("Find three moments where the crew crosses obstacles. "
                 "Explain what happened immediately before, during and after each crossing.")
        with patch("backend.conversational.discovery_pool", return_value=pool), patch(
            "backend.conversational.rank_shortlist", return_value=(pool, len(pool))
        ):
            result = self.ask(query, ids=("later",), speech=False, cloud=True)
        self.assertEqual(result["evidence_plan"]["execution"]["count"], 3)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["outcome"], "partial")
        batches = result["event_candidate_batches"]
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 10)
        self.assertEqual([row["candidate_id"] for row in batches[1]], ["later-600"])
        self.assertIn("crosses the cedar footbridge", result["answer"])
        self.assertEqual({row["video_id"] for row in result["findings"]}, {"later"})

    def test_middle_episode_preserves_goal_activity_and_speech_provenance(self):
        self.speech("first", 900, "We need more supplies to assemble the conduit.")
        visual = dict(id="first-890", kind="visual")
        speech = dict(id="first-speech-900", kind="speech")
        def claim(text, ref):
            return dict(text=text, references=[ref])
        self.store.save_multimodal(self.store.source("first"), {"episodes": [
            dict(title="Conduit preparation", start=880*US, end=980*US,
                 activity=claim("The crew crosses the cedar footbridge.", visual),
                 discussion=claim("We need more supplies to assemble the conduit.", speech),
                 objectives=[claim("Assemble the conduit.", speech)], events=[], outcomes=[])
        ]})
        for query in ("What happened in the middle portion of the video?",
                      "What were we doing around the halfway point?"):
            result = self.ask(query)
            self.assertIn("Conduit preparation", result["answer"])
            self.assertIn("supplies to assemble the conduit", result["answer"])
            evidence = [ref for row in result["findings"] for ref in row["evidence"]]
            self.assertIn("first-speech-900", {ref["id"] for ref in evidence})
            self.assertTrue(all(720*US <= row["start"] < row["end"] <= 1080*US for row in result["findings"]))
        self.assertNotIn("conduit", self.ask("What happened in the middle?", speech=False)["answer"].lower())
        for query in ("Which objectives did we accomplish and which remained unfinished?",
                      "How did our plans change throughout the recording?",
                      "Did we finish the conduit?"):
            result = self.ask(query)
            self.assertTrue(result["findings"])
            self.assertFalse(any("conduit" in row["answer"].lower() and row.get("status") == "supported"
                                 for row in result["findings"]))
        self.assertEqual(self.ask("Where did we encounter a whale?")["findings"], [])

    def test_whole_scope_and_conversation_intents_use_the_right_evidence(self):
        self.store.save_multimodal(self.store.source("first"), {
            "complete": True, "overview": ("The expedition leaves the harbor with supplies. At the midpoint "
                "the crew crosses a cedar footbridge before the route ends at a repaired brass beacon."),
            "episodes": [],
        })
        self.speech("first", 890, "We decided to cross the cedar footbridge because it leads to the trail shelter.")
        self.speech("first", 250, "We opened the inventory to count supplies before crossing the river.")
        for question in ("Explain the entire video to me in a way that I can understand without watching it.",
                         "What happened across both recordings?"):
            result = self.ask(question, ids=None)
            for phrase in ("leaves the harbor", "cedar footbridge", "repaired brass beacon", "steamboat"):
                self.assertIn(phrase, result["answer"])
            self.assertNotIn("purple submarine", result["answer"])
            self.assertEqual({row["phase"] for row in result["findings"] if row["video_id"] == "first"},
                             {"Beginning", "Middle", "Ending"})
        result = self.ask("How did our activities change from the beginning to the end?")
        self.assertIn("Beginning — The expedition sorts supplies", result["answer"])
        self.assertIn("Middle — The crew crosses the cedar footbridge", result["answer"])
        self.assertIn("Ending — The closing scene shows a repaired brass beacon", result["answer"])
        question = "What was the most important conversation in this recording?"
        speech = self.ask(question)
        self.assertIn("because it leads to the trail shelter", speech["answer"])
        self.assertIn("My pick", speech["answer"])
        self.assertTrue(all(ref["kind"] == "transcript" for row in speech["findings"] for ref in row["evidence"]))
        silent = self.ask(question, ids=("second",))
        self.assertEqual(silent["findings"], [])
        self.assertIn("no indexed speech", silent["answer"])
        motive = self.ask("Why did they open the inventory?")
        self.assertIn("count supplies before crossing the river", motive["answer"])
        self.assertNotIn("blue lantern", motive["answer"])

    def test_partial_repair_preserves_reviewed_paraphrase_and_multisource_inference(self):
        for sid in ("first", "second"):
            self.engine.consent(sid, ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.draft_claims = [
            {"type": "fact", "text": "People prepared provisions by the waterfront.", "refs": ["E1"]},
            {"type": "fact", "text": "The crew crosses the cedar footbridge.", "refs": []},
            {"type": "fact", "text": "The guide flew away in a jet.", "refs": ["E99"]},
            {"type": "fact", "text": "There was a marker at 8:17.", "refs": ["E3"]},
            {"type": "fact", "text": "The guide claimed ownership of the expedition.", "refs": ["E2"]},
            {"type": "inference", "text": "The two appearances may document the same beacon repair.",
             "refs": ["@closing scene shows a repaired brass beacon", "@Brass beacon BX-17 was repaired"]},
        ]
        self.review_verdicts = [dict(claim=1, status="supported"), dict(claim=5, status="incorrect_attribution"),
                                dict(claim=6, status="supported")]
        result = self.ask("What happened across both recordings?", ids=None, speech=False, cloud=True)
        self.assertEqual(result["mode"], "deepseek")
        self.assertEqual(result["attempts"], 2)
        self.assertIn("prepared provisions by the waterfront", result["answer"])
        self.assertIn("Inference — The two appearances may document the same beacon repair", result["answer"])
        self.assertIn("The crew crosses the cedar footbridge", result["answer"])
        self.assertIn("steamboat", result["answer"])
        self.assertNotIn("ownership", result["answer"])
        self.assertNotIn("jet", result["answer"])
        self.assertEqual({item["reason"] for item in result["claim_diagnostics"]},
                         {"invalid_evidence_id", "incorrect_attribution", "timestamp_in_claim"})
        self.assertEqual({row["video_id"] for row in result["findings"]}, {"first", "second"})

    def test_shortlist_consolidates_repeat_events_and_labels_long_sources(self):
        from backend.project_discovery import rank_shortlist

        def candidate(index, duration, text):
            return dict(id=str(index), video_id="source", start=index*US, end=(index+duration)*US,
                        kind="episode_events", answer=text,
                        evidence=[dict(id=str(index), time=index*US, kind="frame")])

        pool = [candidate(10, 24, "A driver crashes and dies on the mountain road."),
                candidate(150, 25, "Another death follows a collision at the bridge."),
                candidate(260, 30, "Floodwater reveals a collapsed sluice gate."),
                candidate(400, 190, "A crew activates a replacement pump and reroutes the water."),
                candidate(600, 10, "A collision occurs at 405.5s.") | {"kind": "verified_event"}]
        ranked, considered = rank_shortlist(pool, {"source": 650*US}, 5)
        self.assertEqual(considered, 4)
        self.assertEqual(len(ranked), 3)
        self.assertIn("sluice gate", " ".join(item["title"] for item in ranked[:2]))
        self.assertTrue(ranked[-1]["requires_selection"])
        self.assertIn("shorter cut", ranked[-1]["angle"])

    def test_recap_considers_the_full_pool_and_overview_keeps_claims_separate(self):
        from backend.project_search import indexed_results

        result = self.ask("Find three moments worth including in a gameplay recap.")
        self.assertFalse(result["findings"])
        distribution = result["ranking"]["shortlist_distribution"]["first"]
        self.assertGreater(sum(count > 0 for count in distribution), 1)
        self.assertGreater(result["ranking"]["considered"], 3)
        self.assertGreaterEqual(result["editorial_review"]["unreviewed"], 3)
        shorts = self.ask("Give me five interesting YouTube Shorts ideas from this footage, with timestamps and reasons.",
                          ids=None)
        self.assertFalse(shorts["findings"])
        self.assertGreaterEqual(shorts["editorial_review"]["unreviewed"], 5)
        self.assertEqual(set(shorts["ranking"]["pool_distribution"]), {"first", "second"})
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.editorial_response = True
        cloud = self.ask("Find three moments worth including in a gameplay recap.", speech=False, cloud=True)
        self.assertEqual(cloud["claims"], [])
        self.assertEqual(cloud["editorial_review"]["selected"], len(cloud["findings"]))
        for finding in cloud["findings"]:
            self.assertEqual(finding["editorial_status"], "in_cut_semantically_reviewed")
            self.assertEqual(finding["hook_kind"], "editorial_copy")
            self.assertEqual(finding["angle"], "")
            self.assertTrue(finding["evidence"])
            cut = finding["recommended_clip"]
            self.assertTrue(all(cut["start"] <= segment["start"] < segment["end"] <= cut["end"]
                                for segment in finding["segments"]))
        ending = self.ask("What happened toward the end?")
        self.assertTrue(all(1440*US <= row["start"] < row["end"] <= 1800*US for row in ending["findings"]))
        rows = indexed_results(self.store, self.store.source("first"), {
            "verdict": "indexed", "cache_mode": "structured_overview", "answer": "Entire recording overview",
            "citations": [{"id": "first-0"}, {"id": "first-1750"}],
        }, False)
        self.assertEqual({row["start"] for row in rows}, {0, 1750*US})
        self.assertTrue(all("Entire recording overview" not in row["answer"] for row in rows))

    def test_explicit_editorial_discovery_route_survives_provider_planning(self):
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        source = self.store.source("first")
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO consent VALUES (?,?,?,?)",
                       (source["id"], source["fingerprint"],
                        self.settings.model_scope + "/speech", encode(["transcripts"])))
        self.editorial_response = True
        result = self.ask("Find three moments worth including in a gameplay recap.", cloud=True)
        self.assertEqual(result["tools"], ["discovery"])
        self.assertEqual(result["failures"], [])
        prompts = [call["messages"][-1]["content"][0]["text"] for call in self.calls]
        self.assertFalse(any("Return a JSON plan" in prompt for prompt in prompts))

    def test_bounded_range_uses_full_observation_text_and_polar_evidence(self):
        with self.store.connect() as db:
            row = db.execute("SELECT body FROM observation WHERE id='first-1490'").fetchone()
            body = json.loads(row[0])
            body.update(progression="View shifts from distant islands to open ice.",
                        environment="Frozen ocean with scattered floating islands under a bright sky.",
                        activities=[], events=[], state_changes=["holds cyan pickaxe"],
                        visible_entities=["floating islands", "cyan pickaxe"])
            db.execute("UPDATE observation SET body=? WHERE id='first-1490'", (encode(body),))
        result = self.ask(
            "Around 24:50–25:20, what frozen landscape and floating features appear, and what tool is held? "
            "Use visual evidence only.", speech=False)
        self.assertIn("first-1490", {row["id"] for row in result["findings"]}, result["answer"])
        polar = self.ask(
            "Around 24:50–25:20, does the video cut to a live-action studio interview? Use visual evidence only.",
            speech=False)
        self.assertIn("first-1490", {row["id"] for row in polar["findings"]}, polar["answer"])
        self.assertNotIn("live-action", polar["answer"].casefold())

    def test_relation_wording_does_not_override_explicit_time_range(self):
        result = self.ask(
            "Describe what happens around 14:45–15:20 after the cedar footbridge. Use visual evidence only.",
            speech=False)
        refs = {row["id"] for row in result["findings"]}
        self.assertIn("first-890", refs, result["answer"])
        self.assertTrue(all(885*US <= row["start"] and row["end"] <= 920*US for row in result["findings"]))
        self.assertFalse(any("trail shelter" in row["answer"] for row in result["findings"]))

    def test_clock_detail_retrieval_clips_spanning_transcripts(self):
        with self.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       ("clock-cloud", "first", 1, 10*US, 40*US, "Earlier setup then clouds appear.",
                        encode({"words": [{"text": "clouds", "start": 20*US, "end": 22*US},
                                          {"text": "later", "start": 35*US, "end": 36*US}]})))
            add_text(db, "transcript", "first", "clock-cloud", 10*US, 40*US, "Earlier setup then clouds appear.")
        rows = temporal_records(self.store, self.store.source("first"), (20*US, 30*US), True,
                                slice_words=True, detail_query="clouds")
        clipped = [row for row in rows if row["id"] == "clock-cloud"]
        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped[0]["answer"], "clouds")
        self.assertEqual((clipped[0]["start"], clipped[0]["end"]), (20*US, 22*US))

    def test_mixed_bounded_range_includes_nearby_speech_and_visual_context(self):
        self.source("range", self.project, [(600, "Close-up cuts to a pottery clip.")])
        self.speech("range", 596, "The kiln scene was completely improvised.")
        self.speech("range", 620, "Nobody expected the pottery scene to work.")
        query = "Around 10:00–10:30, what does the speaker say, and what is shown?"
        seen = {}
        result = converse(
            self.engine, self.project, ["range"], query, True, False, Event(),
            observe_retrieval=lambda stage, rows: seen.setdefault(stage, []).extend(rows),
        )
        retrieved = seen.get("retrieved", [])
        self.assertIn("range-speech-596", {row["id"] for row in retrieved})
        self.assertIn("range-speech-620", {row["id"] for row in retrieved})
        self.assertIn("range-600", {row["id"] for row in retrieved})
        self.assertEqual(local_plan(query)[0]["tool"], "temporal")
        self.assertNotEqual(result["outcome"], "insufficient_evidence")

    def test_clock_speech_keeps_complete_overlapping_utterance(self):
        with self.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       ("clock-full", "first", 1, 1490 * US, 1520 * US,
                        "Everything looks gray because of mountain climbing as an analogy.",
                        encode({"words": [{"text": "Everything", "start": 1490 * US, "end": 1491 * US},
                                          {"text": "mountain climbing", "start": 1518 * US, "end": 1520 * US}]})))
            add_text(db, "transcript", "first", "clock-full", 1490 * US, 1520 * US,
                     "Everything looks gray because of mountain climbing as an analogy.")
        result = self.ask("Why is everything gray around 24:50? Use only the transcript.")
        self.assertTrue(any(row["id"] == "clock-full" and row["end"] == 1520 * US
                            and "mountain climbing" in row["answer"] for row in result["findings"]),
                        result["findings"])
        self.assertTrue(local_plan("At about 24:50, what flowers are visible and what does the "
                                   "speaker say?")[0]["tool"] == "temporal")
        self.assertTrue(mixed_clock_visual_request(
            "At about 24:50, what flowers are visible and what does the speaker say?"))
        self.assertFalse(mixed_clock_visual_request(
            "What did the speaker say around 24:50? Use only the transcript."))

    def test_followup_anchor_adds_nearby_visual_evidence(self):
        self.source("followup", self.project, [
            (100, "Anchor view of a frozen ocean."),
            (160, "Nearby underwater kelp and a beach."),
        ])
        query = "What else should I know about that view and the nearby underwater area?"
        seen = {}
        converse(
            self.engine, self.project, ["followup"], query, True, False, Event(),
            focus=dict(video_id="followup", start=100 * US, end=130 * US, evidence=[],
                       text="Anchor view of a frozen ocean.", prior_query="anchor"),
            observe_retrieval=lambda stage, rows: seen.setdefault(stage, []).extend(rows),
        )
        retrieved = seen.get("retrieved", [])
        self.assertIn("followup-160", {row["id"] for row in retrieved})
        self.assertIn("followup-160", {row["id"] for row in seen.get("shortlist", [])})

    def test_planning_and_prompt_guards_cover_followup_and_mixed_modalities(self):
        self.assertEqual(local_plan(
            "Compare the final minutes of Day 7 and Day 8: how does each session end?")[0]["part"], "ending")
        self.assertEqual(local_plan(
            "Compare what happens across both recordings and explain how the two sessions differ."
        )[0]["tool"], "overview")
        self.assertEqual(local_plan(
            "Create four short vertical-video concepts from the most lively exchanges; "
            "include a title and hook for each.")[0]["tool"], "discovery")
        self.assertEqual(local_plan(
            "What visual insert appears around that same part of the conversation?")[0]["tool"], "search")
        ending = local_plan("What does a player announce about ending the session near the very end? "
                            "Use only the transcript.")[0]
        self.assertEqual((ending["part"], ending["span_seconds"]), ("ending", 60))
        prompt = answer_prompt("Question?", {}, [], None)
        for phrase in ("source_context", "which recording", "all directly relevant surrounding details"):
            self.assertIn(phrase, prompt)

    def test_transcript_context_completes_split_fragment_and_antecedent(self):
        self.source("split", self.project, [(0, "A harbor scene.")])
        self.speech("split", 100, "The altar is in the old city.")
        self.speech("split", 104, "It used to be a pool that helped")
        self.speech("split", 108, "you survive the long fight.")
        with self.store.connect() as db:
            row = db.execute("""SELECT id,track,start,end,text FROM transcript
                                WHERE source='split' AND start=108000000""").fetchone()
        source = self.store.source("split")
        item = dict(id=row["id"], video_id="split", kind="transcript", start=row["start"], end=row["end"],
                    answer=row["text"], evidence=[dict(row) | {"kind": "transcript"}])
        result = attach_transcript_context(self.store, {"split": source}, [item])[0]
        self.assertIn("The altar is in the old city.", result["context_text"])
        self.assertIn("you survive the long fight.", result["context_text"])
        self.assertNotIn("support_text", result)
        self.assertEqual(result["evidence"][0]["id"], row["id"])

    def test_visual_search_prefers_relevant_indexed_evidence_over_frame_recovery(self):
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        self.draft_claims = [dict(text="The crew crosses the cedar footbridge.", refs=["@cedar footbridge"])]
        original_ask = self.engine.ask

        def guarded_ask(*args, **kwargs):
            if kwargs.get("investigate_visual"):
                raise AssertionError("Indexed visual evidence should not trigger original-frame recovery.")
            return original_ask(*args, **kwargs)

        with patch.object(self.engine, "ask", side_effect=guarded_ask):
            result = converse(
                self.engine, self.project, ["first"],
                "Where does the crew cross the cedar footbridge?", False, True, Event(),
            )
        self.assertEqual(result["mode"], "deepseek", result)
        self.assertEqual(result["tools"], ["search"])
        self.assertIn("first-890", {row["id"] for row in result["findings"]})
        self.assertIn("cedar footbridge", result["answer"])

    def test_unresolved_reference_clarifies_and_opening_to_ending_routes_progression(self):
        for query in ("What happened to the thing they mentioned?", "What did they think of it?",
                      "When did she say that?"):
            with self.subTest(query=query):
                self.assertEqual(local_plan(query)[0]["tool"], "clarify")
        self.assertEqual(local_plan(
            "Walk me through how Day 8 develops from its opening crafting to its ending.")[0]["tool"],
            "progression")

    def test_contextual_followups_reuse_topic_and_recent_citations(self):
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Follow-up context", "video", ["first"], True)
        seed = sessions.send(self.project, convo["id"], "What did they say about treasure maps?",
                             None, Event(), cloud=False)
        self.assertTrue(seed["assistant"]["citations"])
        detail = sessions.send(self.project, convo["id"], "Explain that in a bit more detail.",
                               None, Event(), cloud=False)
        self.assertNotEqual(detail["assistant"]["mode"], "clarify")
        self.assertTrue(detail["assistant"]["citations"])
        self.assertIn("treasure", detail["assistant"]["answer"].lower())
        after = sessions.send(self.project, convo["id"], "What did they say after that?",
                              None, Event(), cloud=False)
        refs = [ref["id"] for row in after["assistant"]["citations"] for ref in row["evidence"]]
        self.assertIn("first-speech-240", refs)
        self.assertTrue(all(row["start"] >= 204 * US for row in after["assistant"]["citations"]))

    def test_conversation_summary_uses_only_saved_cited_evidence(self):
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Conversation recap", "video", ["first"], True)
        for text in ("What did they say about treasure maps?", "What equipment did they discuss?"):
            turn = sessions.send(self.project, convo["id"], text, None, Event(), cloud=False)
            self.assertTrue(turn["assistant"]["citations"])
        calls = len(self.calls)
        recap = sessions.send(self.project, convo["id"], "Summarize what we've discussed so far.",
                              None, Event(), cloud=False)
        assistant = recap["assistant"]
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(assistant["mode"], "local")
        self.assertIn("This recap uses only cited evidence", assistant["answer"])
        self.assertIn("treasure", assistant["answer"].lower())
        self.assertIn("compass", assistant["answer"].lower())
        self.assertTrue(assistant["citations"])
        self.assertTrue(all(cite["label"] for cite in assistant["citations"]))
        self.assertTrue(all(f"[{index}]" in assistant["answer"]
                            for index in range(1, len(assistant["citations"]) + 2) if index <= len(assistant["citations"])))

    def test_transcript_toggle_followup_keeps_subject_and_sources(self):
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Modality toggle", "video", ["first"], True)
        first = sessions.send(self.project, convo["id"], "What did they say about treasure maps?",
                              None, Event(), cloud=False)
        self.assertTrue(first["assistant"]["citations"])
        sessions.rescope(self.project, convo["id"], "video", ["first"], False)
        off = sessions.send(self.project, convo["id"], "What did they say about treasure maps?",
                            None, Event(), cloud=False)
        self.assertFalse(off["assistant"]["citations"])
        sessions.rescope(self.project, convo["id"], "video", ["first"], True)
        back = sessions.send(self.project, convo["id"], "And with the transcript turned back on?",
                             None, Event(), cloud=False)
        self.assertNotEqual(back["assistant"]["mode"], "clarify")
        self.assertTrue(back["assistant"]["citations"])
        self.assertIn("treasure", back["assistant"]["answer"].lower())

    def test_unresolved_followup_without_history_does_not_claim_a_previous_answer(self):
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "No history", "video", ["first"], True)
        turn = sessions.send(self.project, convo["id"], "What did they say after that?",
                             None, Event(), cloud=False)
        answer = turn["assistant"]["answer"]
        self.assertNotIn("previous answer", answer.lower())
        self.assertIn("Which moment", answer)

    def test_malformed_injected_provider_values_do_not_crash_conversation(self):
        self.engine.consent("first", ["context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        for malformed in (None, [], {}, {"claims": "not-a-list"}):
            with self.subTest(malformed=malformed), patch.object(
                    self.engine.reasoner, "infer", return_value=malformed):
                result = self.ask("Describe the ending.", speech=False, cloud=True)
                self.assertEqual(result["mode"], "local")
                self.assertTrue(result["answer"])

    def test_reasoner_handles_malformed_provider_responses_explicitly(self):
        from dataclasses import replace
        from backend.reasoner import InvalidModelOutput, Reasoner, choice, object_schema
        settings = replace(self.settings, provider="llama.cpp", cloud_enabled=False, api_key="",
                           reasoner_url="http://127.0.0.1:8080/v1", reasoner_model="fixture-model")
        reasoner = Reasoner(settings, self.store)
        schema = object_schema(dict(ok=choice([True, False], kind="boolean")))

        def respond(response):
            reasoner._client.close()
            reasoner._client = httpx.Client(transport=httpx.MockTransport(lambda request: response))
            return reasoner.infer({"id": "first"}, "prompt", schema)

        try:
            valid = httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "```json\n{\"ok\": true}\n```"}}]})
            self.assertEqual(respond(valid), {"ok": True})
            for response in (
                httpx.Response(200, content=b"not-json"),
                httpx.Response(200, json=["not", "an", "object"]),
                httpx.Response(200, json={"choices": []}),
                httpx.Response(200, json={"choices": [{"message": {"content": "{broken"}}]}),
                httpx.Response(200, json={"choices": [{"message": {"content": "{\"ok\": true, \"extra\": 1}"}}]}),
            ):
                with self.subTest(response=response.content), self.assertRaises(InvalidModelOutput):
                    respond(response)
        finally:
            reasoner.close()

    def test_empty_provider_draft_and_grounded_abstention_respect_strict_cloud(self):
        self.engine.consent("first", ["frames", "context"], DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)
        kinds = []

        def infer(source, prompt, schema, images=(), *, kind, **kwargs):
            kinds.append(kind)
            if kind == "conversation_answer":
                return dict(claims=[], uncertainty="", more=[])
            raise AssertionError(f"Unexpected provider call: {kind}")

        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Abstain", "video", ["first"], False)
        with patch.object(self.engine.reasoner, "infer", side_effect=infer):
            turn = sessions.send(self.project, convo["id"], "Describe the ending.", None, Event(),
                                 cloud=True, strict_cloud=True)
        assistant = turn["assistant"]
        self.assertEqual(kinds, ["conversation_answer", "conversation_answer"])
        self.assertEqual(assistant["mode"], "deepseek")
        self.assertEqual(assistant["outcome"], "insufficient_evidence")
        self.assertEqual(assistant["citations"], [])
        self.assertEqual(assistant["failures"], [])
        self.assertIn("does not establish", assistant["answer"])
        with patch.object(self.engine.reasoner, "infer",
                          side_effect=AssertionError("Provider called for a grounded local abstention")):
            other = sessions.create(self.project, "Local abstain", "video", ["first"], False)
            grounded = sessions.send(self.project, other["id"], "What did they say about giraffes?",
                                     None, Event(), cloud=True, strict_cloud=True)
        self.assertEqual(grounded["assistant"]["execution"]["mode"], "local")
        self.assertEqual(grounded["assistant"]["outcome"], "insufficient_evidence")

    def test_explicit_multi_recording_comparison_routes_to_bounded_digest(self):
        self.store.set_workspace_cloud_consent(self.settings, {"context", "frames", "transcripts"})
        self.draft_claims = [dict(text="The final scene shows the repaired brass beacon.", refs=["@brass beacon"])]
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        result = self.ask(query, ids=None, speech=True, cloud=True)
        self.assertEqual(result["mode"], "deepseek", result.get("failures"))
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["route"], "comparison_progression")
        self.assertEqual(diagnostics["tool"], "overview")
        self.assertLessEqual(diagnostics["packet_bytes"], 19_000)
        self.assertEqual(diagnostics["claim_limit"], 7)
        self.assertEqual(diagnostics["token_limit"], 1200)
        self.assertEqual(diagnostics["review"]["outcome"], "completed")
        self.assertTrue(all({"elapsed_ms", "output_tokens", "finish_reason"} <= set(call)
                            for call in diagnostics["model_calls"]))
        self.assertTrue(result["findings"])

    def test_slow_answer_leaves_review_reserve_and_returns_local_fallback(self):
        from time import sleep
        self.store.set_workspace_cloud_consent(self.settings, {"context", "frames", "transcripts"})
        object.__setattr__(self.engine.settings, "query_seconds", 4)
        object.__setattr__(self.engine.reasoner.settings, "query_seconds", 4)

        def slow(request):
            data = json.loads(request.content)
            prompt = data["messages"][-1]["content"][0]["text"]
            if "Independently check draft claims" in prompt:
                raise AssertionError("Review call was sent without its reserved time.")
            if " Evidence: " in prompt:
                sleep(2.8)
            return self.provider(request)

        self.engine.reasoner.close()
        self.engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(slow))
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Slow compare", "project", [], True)
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        turn = sessions.send(self.project, convo["id"], query, None, Event(), cloud=True, strict_cloud=True)
        assistant = turn["assistant"]
        self.assertEqual(assistant["mode"], "local")
        self.assertEqual(assistant["outcome"], "partial")
        self.assertEqual(assistant["execution"]["requested_mode"], "hybrid")
        self.assertIn("deadline", assistant["execution"]["fallback"])
        self.assertIn("Local fallback (deadline)", assistant["notice"])
        self.assertIn("grounded local answer", assistant["notice"])
        diagnostics = assistant["diagnostics"]
        self.assertEqual(diagnostics["route"], "comparison_progression")
        self.assertEqual(diagnostics["tool"], "overview")
        self.assertEqual(diagnostics["failure_phase"], "synthesis")
        self.assertEqual(diagnostics["failure_reason"], "deadline")
        self.assertEqual(diagnostics["review"]["outcome"], "skipped_deadline")
        self.assertEqual(diagnostics["review"]["skipped"], "answer_left_less_than_reserve")
        self.assertLess(diagnostics["budget"]["answer_remaining_seconds"],
                        diagnostics["budget"]["reserve_seconds"])
        self.assertFalse(diagnostics["budget"]["longer_budget"])
        self.assertGreater(diagnostics["packet_bytes"], 0)
        self.assertEqual(diagnostics["claim_limit"], 7)
        self.assertEqual(diagnostics["token_limit"], 1200)
        answer_calls = [call for call in diagnostics["model_calls"] if call["kind"] == "conversation_answer"]
        self.assertEqual(len(answer_calls), 1)
        self.assertEqual(answer_calls[0]["finish_reason"], "stop")
        self.assertEqual(answer_calls[0]["output_tokens"], 36)
        self.assertGreaterEqual(answer_calls[0]["elapsed_ms"], 2000)
        self.assertFalse(any(call["kind"] == "conversation_claim_review"
                             for call in diagnostics["model_calls"]))

    def test_failed_review_returns_local_fallback_with_review_diagnostics(self):
        self.store.set_workspace_cloud_consent(self.settings, {"context", "frames", "transcripts"})
        calls = []

        def handler(request):
            data = json.loads(request.content)
            prompt = data["messages"][-1]["content"][0]["text"]
            if "Independently check draft claims" in prompt:
                calls.append("review")
                raise httpx.ReadTimeout("Synthetic review timeout.", request=request)
            if " Evidence: " in prompt:
                calls.append("answer")
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias = next((name for name, row in packet.items()
                              if "brass beacon" in str(row.get("text", ""))), next(iter(packet)))
                answer = dict(claims=[dict(type="fact", text="The journey finishes at the repaired brass beacon.",
                                           refs=[alias])], uncertainty="", more=[])
                return httpx.Response(200, json=dict(model="deepseek-flash",
                    usage=dict(prompt_tokens=120, completion_tokens=36),
                    choices=[dict(finish_reason="stop", message=dict(content=encode(answer)))]))
            return self.provider(request)

        self.engine.reasoner.close()
        self.engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Failed review", "project", [], True)
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        turn = sessions.send(self.project, convo["id"], query, None, Event(), cloud=True, strict_cloud=True)
        assistant = turn["assistant"]
        self.assertEqual(calls, ["answer", "review"])
        self.assertEqual(assistant["mode"], "local")
        self.assertEqual(assistant["outcome"], "partial")
        self.assertEqual(assistant["execution"]["requested_mode"], "hybrid")
        self.assertIn("citation_validation", assistant["execution"]["fallback"])
        self.assertIn("Local fallback (citation_validation)", assistant["notice"])
        diagnostics = assistant["diagnostics"]
        self.assertTrue(diagnostics["review"]["attempted"])
        self.assertEqual(diagnostics["review"]["outcome"], "deadline")
        self.assertEqual(diagnostics["failure_phase"], "synthesis")
        self.assertEqual(diagnostics["failure_reason"], "citation_validation")
        self.assertEqual(diagnostics["route"], "comparison_progression")
        self.assertTrue(any(item["phase"] == "claim_review" and item["reason"] == "deadline"
                            for item in assistant["failures"]))

    def test_synthesis_fallback_without_local_evidence_returns_clear_message(self):
        self.store.set_workspace_cloud_consent(self.settings, {"context", "frames", "transcripts"})
        self.engine.reasoner.close()
        self.engine.reasoner._client = httpx.Client(
            transport=httpx.MockTransport(lambda request: (_ for _ in ()).throw(
                httpx.ReadTimeout("Synthetic synthesis timeout.", request=request))))
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "No local fallback", "video", ["first"], True)
        with patch("backend.conversational.coverage_reply", return_value=("", [])):
            turn = sessions.send(self.project, convo["id"], "Summarize this recording from beginning to end.",
                                 None, Event(), cloud=True, strict_cloud=True)
        assistant = turn["assistant"]
        self.assertEqual(assistant["mode"], "local")
        self.assertEqual(assistant["outcome"], "insufficient_evidence")
        self.assertEqual(assistant["citations"], [])
        self.assertIn("no grounded local answer was available", assistant["answer"])
        self.assertIn("Local fallback (deadline)", assistant["notice"])
        self.assertEqual(assistant["diagnostics"]["failure_phase"], "synthesis")

    def test_hybrid_diagnostics_and_longer_budget_flag_are_persisted(self):
        self.store.set_workspace_cloud_consent(self.settings, {"context", "frames", "transcripts"})
        self.draft_claims = [dict(text="The final scene shows the repaired brass beacon.", refs=["@brass beacon"])]
        self.engine.reasoner.close()
        self.engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(self.provider))
        sessions = Conversations(self.engine)
        convo = sessions.create(self.project, "Diagnostics", "video", ["first"], True)
        turn = sessions.send(self.project, convo["id"], "Describe the ending.", None, Event(),
                             cloud=True, strict_cloud=True, longer_budget=True)
        assistant = turn["assistant"]
        self.assertEqual(assistant["mode"], "deepseek", assistant.get("failures"))
        diagnostics = assistant["diagnostics"]
        self.assertTrue(diagnostics["budget"]["longer_budget"])
        self.assertEqual(diagnostics["budget"]["query_seconds"], 60)
        self.assertEqual(diagnostics["review"]["outcome"], "completed")
        self.assertIsNone(diagnostics["failure_phase"])
        self.assertTrue(diagnostics["model_calls"])
        self.assertTrue(all({"elapsed_ms", "output_tokens", "finish_reason"} <= set(call)
                            for call in diagnostics["model_calls"]))

    def _heavy_openai_engine(self, handler, limits=None, capabilities=None):
        from dataclasses import replace
        from backend import setup_profile
        settings = replace(self.settings, provider="openai-compatible", reasoner_url="https://fixture.example/v1",
                           reasoner_model="fixture-model", reasoner_version="structured-vision-v1", timeout=5)
        engine = Engine(settings, encoder=Encoder())
        self.addCleanup(engine.close)
        profile_capabilities = {**setup_profile.DEFAULT_CAPABILITIES,
                                "reasoning_fields": list(setup_profile.DEFAULT_CAPABILITIES["reasoning_fields"])}
        if capabilities:
            profile_capabilities.update(capabilities)
        profile = {
            "source": "managed", "provider": "openai-compatible", "endpoint": settings.reasoner_url,
            "model": settings.reasoner_model, "version": settings.reasoner_version, "credential_id": "fixture",
            "capabilities": profile_capabilities,
            "limits": {**setup_profile.DEFAULT_LIMITS,
                       "prices_per_million": {"input": 1.0, "cached_input": 0.25, "output": 2.0}},
        }
        if limits:
            profile["limits"].update(limits)
        with engine.store.connect() as db:
            db.execute("""INSERT INTO application_setup(slot,provider_profile,verified_identity) VALUES(1,?,?)
                          ON CONFLICT(slot) DO UPDATE SET provider_profile=excluded.provider_profile,
                          verified_identity=excluded.verified_identity""",
                       (encode(profile), setup_profile.identity(settings)))
        engine.store.set_workspace_cloud_consent(settings, {"context", "frames", "transcripts"})
        engine.reasoner.close()
        engine.reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
        return engine, settings

    def _seed_heavy_sources(self):
        with self.store.connect() as db:
            frames = {sid: list(db.execute(
                "SELECT id,time FROM frame WHERE source=? ORDER BY time,id LIMIT 3", (sid,)))
                for sid in ("first", "second")}
        for sid in ("first", "second"):
            refs = []
            for index in range(4):
                frame = frames[sid][index % len(frames[sid])]
                obs_id = f"heavy-{sid}-{index}"
                start, end = index * 300 * US, index * 300 * US + 120 * US
                evidence = [dict(id=frame["id"], kind="frame", time=frame["time"],
                                 start=frame["time"], end=frame["time"] + US)]
                body = dict(environment="", visible_entities=[],
                            activities=[f"{sid} activity {index}"],
                            events=[f"{sid} event {index} with extended detail about the sequence"],
                            state_changes=[], progression="", uncertainty="", evidence=evidence)
                with self.store.connect() as db:
                    db.execute("""INSERT OR REPLACE INTO observation(id,source,start,end,body,model,context_key)
                                  VALUES (?,?,?,?,?,'fixture','active')""",
                               (obs_id, sid, start, end, encode(body)))
                refs.append(dict(id=obs_id, kind="visual", start=start, end=end))
            episodes = []
            for episode_index in range(2):
                subset = refs[episode_index * 2:episode_index * 2 + 2]
                def claim(text, subset):
                    return dict(text=text, references=subset)
                episodes.append(dict(
                    start=episode_index * 1000 * US, end=(episode_index + 1) * 1000 * US,
                    title=f"{sid} episode {episode_index}",
                    activity=claim(f"{sid} opening activity details for episode {episode_index} "
                                   + "activity detail " * 12, subset),
                    events=claim(f"{sid} event sequence for episode {episode_index} "
                                 + "event detail " * 12, subset),
                    outcomes=claim(f"{sid} outcome for episode {episode_index} "
                                   + "outcome detail " * 12, subset),
                    discussion=claim(f"{sid} discussion for episode {episode_index} "
                                     + "discussion detail " * 12, subset),
                    objectives=claim(f"{sid} objective for episode {episode_index} "
                                     + "objective detail " * 12, subset),
                    uncertainty=""))
            self.store.save_multimodal(self.store.source(sid), dict(
                complete=True, overview=f"{sid} fused overview " + "overview detail " * 80,
                episodes=episodes, uncertainty="", questions=[], total=2, pending=0, failures=[]))
            chapters = []
            for index in range(5):
                frame = frames[sid][index % len(frames[sid])]
                chapters.append(dict(
                    title=f"{sid} chapter {index}",
                    description=f"{sid} chapter description {index} " + "chapter detail " * 15,
                    start=index * 300 * US, end=(index + 1) * 300 * US,
                    highlights=[dict(id=f"{sid}-ch-{index}", start=index * 300 * US,
                                     end=(index + 1) * 300 * US,
                                     description=f"{sid} highlight {index}",
                                     evidence=[dict(id=frame["id"], kind="frame", time=frame["time"])])]))
            self.store.save_overview(sid, self.store.source(sid)["context_version"], dict(
                title=f"{sid} overview", overview=f"{sid} visual overview " + "visual context " * 70,
                activities=[f"{sid} activity summary {index} " + "detail " * 10 for index in range(4)],
                chapters=chapters, uncertainties=[f"{sid} uncertainty {index}" for index in range(2)]))

    def _heavy_openai_provider(self, requests, *, fail_sub=False):
        def handler(request):
            data = json.loads(request.content)
            last = data["messages"][-1]["content"]
            prompt = last[0]["text"] if isinstance(last, list) else last
            if "Summarize one recording from the supplied bounded digest and indexed evidence." in prompt:
                if fail_sub:
                    return httpx.Response(500, json={"error": {"message": "Synthetic sub-synthesis failure"}})
                requests.append(("heavy_recording_summary", data))
                evidence = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias = next(iter(evidence)) if evidence else "R1"
                answer = {
                    "summary": "Both indexed activities and events are summarized from the bounded digest for this recording.",
                    "highlights": [{"text": "The recording shows the indexed activity described in the evidence.",
                                    "refs": [alias]}],
                    "uncertainty": "Bounded digest.",
                }
            elif "Independently check draft claims" in prompt:
                requests.append(("conversation_claim_review", data))
                draft = json.loads(prompt.split("Draft: ", 1)[1].rsplit(" Evidence: ", 1)[0])
                answer = {"verdicts": [{"claim": int(index), "status": "supported"} for index in draft]}
            elif " Evidence: " in prompt:
                requests.append(("conversation_answer", data))
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                aliases = list(packet)
                refs = [aliases[0], aliases[-1]] if len(aliases) > 1 else aliases
                answer = {
                    "claims": [{"type": "fact",
                                "text": "The recording digests show distinct activities and events across the two sessions.",
                                "refs": refs}],
                    "uncertainty": "", "more": [],
                }
            else:
                requests.append(("other", data))
                response = self.provider(request)
                return response
            return httpx.Response(200, json={
                "model": "fixture-model-reported",
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                "choices": [{"finish_reason": "stop", "message": {"content": encode(answer)}}]})
        return handler

    def test_heavy_project_synthesis_two_stage_progress_budget_and_cost(self):
        from backend.telemetry import observe_progress
        self._seed_heavy_sources()
        requests, phases = [], []
        engine, settings = self._heavy_openai_engine(
            self._heavy_openai_provider(requests),
            limits={"context_window": 4096, "max_output_tokens": 1024})
        with engine.store.connect() as db:
            for latency in (1200, 2400):
                db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,status,latency_ms)
                              VALUES ('2026-12-18',?,?,100,0,'ok',?)""",
                           (settings.provider, settings.reasoner_model, latency))
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        with observe_progress(phases.append):
            result = converse(engine, self.project, None, query, True, True, Event(), persist=False)
        self.assertEqual(result["mode"], "openai-compatible", result.get("failures"))
        self.assertEqual(result["diagnostics"]["route"], "heavy_synthesis")
        self.assertEqual(result["diagnostics"]["route_family"], "heavy_synthesis")
        heavy = result["heavy_synthesis"]
        self.assertEqual(heavy["mode"], "two_stage")
        self.assertTrue(heavy["two_stage"])
        self.assertEqual(heavy["effective_context_bytes"], result["diagnostics"]["context_budget"]["effective_bytes"])
        self.assertEqual(len(heavy["recordings"]), 2)
        self.assertTrue(all(entry["synthesis"] == "provider" for entry in heavy["recordings"]))
        self.assertGreater(heavy["combined_digest_bytes"], heavy["effective_context_bytes"])
        self.assertIn("heavy_synthesis", phases)
        self.assertEqual(result["diagnostics"]["review"]["outcome"], "completed")
        kinds = [kind for kind, _ in requests]
        self.assertEqual(kinds.count("heavy_recording_summary"), 2)
        self.assertEqual(kinds.count("conversation_answer"), 1)
        self.assertEqual(kinds.count("conversation_claim_review"), 1)
        sub_call = next(data for kind, data in requests if kind == "heavy_recording_summary")
        self.assertEqual(sub_call["response_format"]["type"], "json_schema")
        sub_prompt = sub_call["messages"][-1]["content"]
        sub_prompt = sub_prompt[0]["text"] if isinstance(sub_prompt, list) else sub_prompt
        self.assertLessEqual(len(sub_prompt.encode("utf-8")), 6808)
        answer_call = next(data for kind, data in requests if kind == "conversation_answer")
        self.assertLessEqual(answer_call["max_tokens"], 1024)
        self.assertEqual(answer_call["response_format"]["type"], "json_schema")
        frame_ids = set()
        with self.store.connect() as db:
            frame_ids = {row["id"] for row in db.execute("SELECT id FROM frame")}
        cited_ids = {ref["id"] for row in result["findings"] for ref in row["evidence"]}
        self.assertTrue(cited_ids)
        self.assertTrue(cited_ids <= frame_ids)
        self.assertFalse(any("heavy-highlight" in str(row.get("id")) and not row.get("evidence")
                             for row in result["findings"]))
        stages = result["diagnostics"]["budget"]["stages"]
        self.assertEqual(stages["p95_source"], "ledger")
        self.assertEqual(stages["measured_p95_seconds"], 2.4)
        self.assertLessEqual(stages["planning_seconds"] + stages["synthesis_seconds"]
                             + stages["review_seconds"], 32.0 + 1e-6)
        self.assertIn("limited_by", result["diagnostics"]["context_budget"])
        self.assertEqual(result["diagnostics"]["context_budget"]["limited_by"], "token_budget")
        execution = result["execution"]
        self.assertEqual(execution["mode"], "hybrid")
        self.assertGreater(execution["estimated_usd"], 0)

    def test_heavy_project_synthesis_uses_deterministic_fallback(self):
        self._seed_heavy_sources()
        requests = []
        engine, settings = self._heavy_openai_engine(
            self._heavy_openai_provider(requests, fail_sub=True),
            limits={"context_window": 4096, "max_output_tokens": 1024})
        query = "Compare what happens across both recordings and explain how the two sessions differ."
        result = converse(engine, self.project, None, query, True, True, Event(), persist=False)
        self.assertEqual(result["mode"], "openai-compatible", result.get("failures"))
        heavy = result["heavy_synthesis"]
        self.assertEqual(heavy["mode"], "two_stage")
        self.assertTrue(heavy["recordings"])
        self.assertTrue(all(entry["synthesis"] == "deterministic" for entry in heavy["recordings"]))
        self.assertTrue(all(entry["rows"] > 0 for entry in heavy["recordings"]))
        self.assertTrue(all(entry.get("fallback_reason") == "http_500" for entry in heavy["recordings"]))
        self.assertEqual(result["diagnostics"]["route"], "heavy_synthesis")
        self.assertEqual(result["diagnostics"]["review"]["outcome"], "completed")
        self.assertEqual([kind for kind, _ in requests].count("heavy_recording_summary"), 0)
        self.assertEqual([kind for kind, _ in requests].count("conversation_answer"), 1)
        self.assertTrue(result["findings"])
        self.assertTrue(all(row["evidence"] for row in result["findings"]))

    def test_openai_json_object_reasoning_profile_request_adaptation(self):
        requests = []

        def handler(request):
            data = json.loads(request.content)
            requests.append(data)
            last = data["messages"][-1]["content"]
            prompt = last[0]["text"] if isinstance(last, list) else last
            if "Independently check draft claims" in prompt:
                draft = json.loads(prompt.split("Draft: ", 1)[1].rsplit(" Evidence: ", 1)[0])
                answer = {"verdicts": [{"claim": int(index), "status": "supported"} for index in draft]}
            elif " Evidence: " in prompt:
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                alias = next(iter(packet))
                text = packet[alias].get("text") or packet[alias].get("answer", "")
                answer = {"claims": [{"type": "fact", "text": str(text), "refs": [alias]}],
                          "uncertainty": "", "more": []}
            else:
                return self.provider(request)
            return httpx.Response(200, json={
                "model": "fixture-model-reported",
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                "choices": [{"finish_reason": "stop", "message": {"content": encode(answer)}}]})

        engine, settings = self._heavy_openai_engine(
            handler, limits={"context_window": 8192, "max_output_tokens": 512},
            capabilities={"structured_output": "json_object", "temperature": False,
                          "output_token_parameter": "max_completion_tokens",
                          "reasoning_fields": ["thinking"]})
        result = converse(engine, self.project, ["first"], "What did they say about treasure maps?",
                          True, True, Event(), persist=False)
        self.assertEqual(result["mode"], "openai-compatible", result.get("failures"))
        adapted = [data for data in requests
                   if isinstance(data["messages"][0].get("content"), str)
                   and "JSON schema: " in data["messages"][0]["content"]]
        self.assertTrue(adapted)
        for data in adapted:
            self.assertEqual(data["response_format"], {"type": "json_object"})
            self.assertNotIn("temperature", data)
            self.assertNotIn("max_tokens", data)
            self.assertIn("max_completion_tokens", data)
            self.assertLessEqual(data["max_completion_tokens"], 512)
            self.assertEqual(data["thinking"], {"type": "disabled"})
            self.assertIn("Example JSON shape", data["messages"][0]["content"])
        self.assertTrue(result["findings"])
        self.assertTrue(all(row["evidence"] for row in result["findings"]))
