from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.answer_snapshot import EvidenceContractError, evidence_signature
from backend.app import create_app
from backend.conversation_context import attach_transcript_context
from backend.grounded_evidence import inspect_claim
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, US, encode
from backend.conversational import (apply_visual_only, converse, local_plan, mixed_component_rows,
                                   mixed_original_frame_rows, review_claims, source_range, structured_records,
                                   _mixed_balanced_limit)
from backend.conversations import Conversations, normalize_citation_labels
from backend.deadline import Budget
from backend.engine import Engine
from backend.projects import Projects
from backend.project_search import indexed_results, record_search_coverage, search_project
from backend.production_planning import Execution
from backend.intent import visual_clock_request
from backend import temporal_reasoning as temporal
from backend.source_references import resolve
from backend.store import add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class Fixture(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(dir=DATA_ROOT, prefix="reliability-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.settings = self.build_settings()
        self.engine = Engine(self.settings, encoder=Encoder())
        self.addCleanup(self.engine.close)
        self.store = self.engine.store
        self.projects = Projects(self.store)
        self.project = self.projects.create(dict(name="Reliability", description="", auto_ingest=False,
                                                 automatic_reasoning=False))["id"]

    def build_settings(self):
        return Settings(database=self.root / "fixture.sqlite3", auto_index=False,
                        ingest_reasoning=False, cloud_enabled=False, api_key="")

    def source(self, sid, *, filename=None, duration=300):
        path = self.root / (filename or (sid + ".mp4"))
        blob = ("Synthetic reliability fixture " + sid).encode()
        path.write_bytes(blob)
        with self.store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                          video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (sid, str(path), sha256(blob).hexdigest(), len(blob), path.stat().st_mtime_ns,
                        0, duration * US, "[]", 0, "fixture", "synthetic-clip", "complete",
                        "complete", "active", "complete"))
            db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)", (sid, 0, duration * US, 1, 0, 0))
        self.projects.add(self.project, sid)

    def speech(self, sid, at, text, *, label=None, length=3):
        ref = f"{sid}-t{label or at}"
        with self.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       (ref, sid, 1, at * US, (at + length) * US, text, "{}"))
            add_text(db, "transcript", sid, ref, at * US, (at + length) * US, text)
        return ref

    def visual(self, sid, at, text, *, label=None, environment=""):
        ref = f"{sid}-o{label or at}"
        frame = f"{ref}-frame"
        with self.store.connect() as db:
            db.execute("INSERT INTO image VALUES (?,?,?)", (frame, b"fixture", 0))
            db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)", (frame, sid, at * US, at, "1/1", frame, 1))
            body = dict(environment=environment, visible_entities=[], activities=[], events=[text], state_changes=[],
                        progression=text, uncertainty="", evidence=[dict(id=frame, kind="frame", time=at * US)])
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       (ref, sid, at * US, (at + 2) * US, encode(body), "fixture", "active"))
            add_text(db, "observation", sid, ref, at * US, (at + 2) * US, text)
        return ref, frame

    def ready(self):
        with self.store.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM source")]
        for sid in ids:
            self.engine.project_knowledge.prepare_source(sid)

    def conversation(self, scope="project", ids=(), speech=True):
        return Conversations(self.engine).create(self.project, "regression", scope, list(ids), speech)["id"]

    def send(self, conversation, text, *, cloud=False):
        return Conversations(self.engine).send(self.project, conversation, text, None, Event(), cloud=cloud,
                                               require_ready=True, request_key=None, strict_cloud=True)


class EvidenceIdentityTests(Fixture):

    def test_citation_only_response_rows_and_nested_citations_keep_source_identity(self):
        self.source("bake")
        ref = self.speech("bake", 40, "We rest the dough overnight so the flavour develops.")
        observation, _ = self.visual("bake", 60, "A tray of loaves cools on a wire rack.")
        source = self.store.source("bake")
        rows = indexed_results(self.store, source, dict(findings=[], citations=[{"id": ref}, {"id": observation}]), True)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["video_id"], "bake")
            self.assertTrue(row["citations"])
            self.assertTrue(all(cite["video_id"] == "bake" for cite in row["citations"]))

    def test_snapshot_rejects_rows_without_identity_as_contract_error_not_missing_resource(self):
        with self.store.connect() as db:
            with self.assertRaises(EvidenceContractError) as raised:
                evidence_signature(db, [dict(id="orphan", kind="transcript", evidence=[])])
        self.assertNotIsInstance(raised.exception, KeyError)

    def test_local_causal_question_answered_from_cited_context_does_not_crash(self):
        self.source("bake")
        ref = self.speech("bake", 40, "We rest the dough overnight so the flavour develops.")
        real_ask = self.engine.ask

        def cited_only(source_id, query, *args, **kwargs):
            response = real_ask(source_id, query, *args, **kwargs)
            return response | dict(findings=[], citations=[{"id": ref}], verdict="supported")

        self.ready()
        convo = self.conversation()
        with patch.object(self.engine, "ask", side_effect=cited_only):
            result = self.send(convo, "Why do they leave the dough overnight?")
        citations = result["assistant"]["citations"]
        self.assertTrue(all(c["video_id"] == "bake" for c in citations))
        history = Conversations(self.engine).history(self.project, convo, before=None, limit=20)
        self.assertEqual(len(history["turns"]), 1)

    def test_internal_contract_errors_are_not_reported_as_not_found(self):
        self.source("bake")
        self.speech("bake", 40, "We rest the dough overnight.")
        self.ready()
        with patch("backend.app.Engine", return_value=self.engine), \
                patch("backend.conversational.converse", side_effect=EvidenceContractError("broken row")), \
                TestClient(create_app(self.settings), base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
            convo = client.post(f"/api/projects/{self.project}/conversations",
                                json={"name": "x", "scope": "project"}).json()["id"]
            reply = client.post(f"/api/projects/{self.project}/conversations/{convo}/messages",
                                json={"text": "Why do they rest the dough?", "cloud": False})
            self.assertEqual(reply.status_code, 500, reply.text)
            self.assertEqual(reply.json()["error"]["code"], "internal_error")
            history = client.get(f"/api/projects/{self.project}/conversations/{convo}").json()
            self.assertEqual(history["turns"], [])


def sources(*names):
    return {f"s{i}": dict(id=f"s{i}", path=f"C:/footage/{name}") for i, name in enumerate(names)}


class SourceReferenceTests(unittest.TestCase):
    def resolve(self, query, scope, members=None):
        members = members or scope
        return resolve(query, scope, list(members.values()))

    def test_phrase_title_selects_one_recording_and_is_removed_from_the_question(self):
        scope = sources("Pottery Class Week 3.mp4", "Pottery Class Week 4.mp4")
        result = self.resolve("What do they shape at the start of week 4?", scope)
        self.assertEqual(result.named, ["s1"])
        self.assertNotIn("4", result.query)
        self.assertIn("start", result.query)

    def test_letter_digit_names_and_comparisons_select_every_named_recording(self):
        scope = sources("trail9-cam1-2025-03-02.mp4", "trail10-cam1-2025-03-09.mp4")
        self.assertEqual(self.resolve("Compare trail 9 and trail 10.", scope).named, ["s0", "s1"])
        self.assertEqual(self.resolve("What happens on trail 10?", scope).named, ["s1"])

    def test_ordinal_pair_is_not_narrowed_to_one_recording(self):
        scope = sources("a.mp4", "b.mp4")
        result = self.resolve("How does the second session build on the first one?", scope)
        self.assertEqual(result.named, ["s0", "s1"])

    def test_out_of_scope_ordinal_or_name_asks_for_scope_instead_of_guessing(self):
        members = sources("Harbour Walk.mp4", "Market Visit.mp4")
        scope = {"s0": members["s0"]}
        self.assertIn("outside", self.resolve("What happens in the second recording?", scope, members).clarification)
        self.assertIn("outside", self.resolve("What is sold during the market visit?", scope, members).clarification)

    def test_shared_name_is_ambiguous_unless_the_request_is_plural(self):
        scope = sources("Garden Build Part 1.mp4", "Garden Build Part 2.mp4", "Picnic.mp4")
        self.assertIn("more than one", self.resolve("What is planted in the garden build?", scope).clarification)
        self.assertEqual(self.resolve("Compare the garden build videos.", scope).named, ["s0", "s1"])

    def test_single_word_titles_need_reference_context(self):
        scope = sources("red.mp4", "blue.mp4", "green.mp4")
        self.assertEqual(self.resolve("Where is a blue kite visible?", scope).named, [])
        self.assertEqual(self.resolve("What is said in the blue video?", scope).named, ["s1"])
        self.assertEqual(self.resolve("Compare the red and green recordings.", scope).named, ["s0", "s2"])

    def test_relational_and_ordinal_words_in_file_names_are_not_titles(self):
        scope = sources("between_takes.mp4", "first_rehearsal.mp4")
        self.assertEqual(self.resolve("What happened between the warm-up and the final bow?", scope).named, [])

    def test_single_selected_named_source_is_resolved_and_cleaned(self):
        members = sources("Day 7.mp4", "Day 8.mp4")
        scope = {"s1": members["s1"]}
        result = self.resolve("What were they asking for when Day 8 starts?", scope, members)
        self.assertTrue(result.explicit)
        self.assertEqual(result.named, ["s1"])
        self.assertNotIn("Day 8", result.query)
        self.assertIn("the recording", result.query)
        self.assertFalse(self.resolve("Tell me about the last part of the video.", scope, members).explicit)


class TimeScopeTests(unittest.TestCase):
    def plan(self, query):
        command = local_plan(query)[0]
        return command["tool"], command["part"], command["seconds"], command["span_seconds"]

    def test_bounded_summaries_keep_their_requested_window(self):
        self.assertEqual(self.plan("Summarize the first ten minutes."), ("temporal", "beginning", 0, 600))
        self.assertEqual(self.plan("Recap the last 3 minutes."), ("temporal", "ending", 0, 180))
        self.assertEqual(self.plan("Summarize what happens from 12 to 15 minutes in."), ("temporal", "range", 720, 180))
        self.assertEqual(self.plan("Give me an overview of the whole lesson.")[0], "overview")

    def test_explicit_clock_range_is_not_changed_by_the_verb(self):
        for verb in ("say", "explain", "describe", "discuss"):
            self.assertEqual(self.plan(f"From 4:10 to 4:40, what do they {verb}?"), ("temporal", "range", 250, 30))

    def test_interval_commands_ignore_scope_only_words_when_filtering(self):
        from backend.conversation_relevance import temporal_topics
        self.assertEqual(temporal_topics("Summarize the first fifteen minutes of Day 8."), set())
        self.assertEqual(temporal_topics("Recap the first ten minutes of the session."), set())
        self.assertEqual(temporal_topics("Compare how Day 1 and Day 2 begin."), set())
        self.assertEqual(temporal_topics("Summarize the first five minutes about the clay.", explicit_range=True),
                         {"clay"})
        self.assertEqual(temporal_topics("Summarize what happened with giraffes between 0:02 and 0:04.",
                                         explicit_range=True), {"giraff"})
        self.assertEqual(temporal_topics("What had they accomplished by the end of Day 8?"), set())
        self.assertEqual(temporal_topics("What is shown near the end of the roundtable video?"), set())
        self.assertEqual(temporal_topics(
            "In the second video, what were they asking about at the very beginning?"), set())
        self.assertEqual(temporal_topics("What did they say about the clay at the end?"), {"clay"})

    def test_default_edges_are_clamped_and_fractions_stay_proportional(self):
        long = dict(id="x", duration=90 * 60 * US)
        short = dict(id="y", duration=10 * 60 * US)
        start = dict(part="beginning", span_seconds=0, seconds=0, query="What happens at the start?")
        part = dict(part="ending", span_seconds=0, seconds=0, query="What happens in the last part?")
        self.assertEqual(source_range(start, long, None), (0, 5 * 60 * US))
        self.assertEqual(source_range(start, short, None), (0, 2 * 60 * US))
        self.assertEqual(source_range(part, long, None), (72 * 60 * US, 90 * 60 * US))
        overrun = dict(part="range", span_seconds=600, seconds=8 * 60, query="")
        self.assertEqual(source_range(overrun, short, None), (8 * 60 * US, 10 * 60 * US))


class ScopedAnswerTests(Fixture):
    def pottery(self):
        self.source("week3", filename="Pottery Class Week 3.mp4", duration=1800)
        self.source("week4", filename="Pottery Class Week 4.mp4", duration=1800)
        self.speech("week3", 20, "Today we centre the clay and pull up a tall cylinder.")
        self.speech("week4", 15, "We start by trimming the foot ring on last week's bowl.")
        self.speech("week4", 1700, "Next session we glaze everything in a celadon wash.")
        self.speech("week4", 400, "Keep your elbows braced against your knees while you explain each pull.")
        self.ready()

    def ask(self, query, ids=None):
        return converse(self.engine, self.project, ids, query, True, False, Event(), persist=False)

    def test_named_recording_start_question_uses_that_recording_and_its_opening(self):
        self.pottery()
        result = self.ask("What are they trying to do at the start of week 4?")
        self.assertEqual({row["video_id"] for row in result["findings"]}, {"week4"})
        self.assertTrue(result["findings"])
        self.assertTrue(all(row["end"] <= 5 * 60 * US for row in result["findings"]))
        self.assertIn("trimming", result["answer"])

    def test_explicit_range_with_explain_verb_returns_in_range_speech(self):
        self.pottery()
        result = self.ask("From 6:30 to 7:00, what do they explain in week 4?")
        self.assertTrue(result["findings"], result["answer"])
        self.assertTrue(all(row["video_id"] == "week4" and 390 * US <= row["start"] < row["end"] <= 420 * US
                            for row in result["findings"]))

    def test_bounded_summary_does_not_return_whole_recording_content(self):
        self.pottery()
        result = self.ask("Summarize the last two minutes of week 4.")
        self.assertEqual(result["ranges"], [dict(video_id="week4", start=1680 * US, end=1800 * US)])
        self.assertTrue(all(row["start"] >= 1680 * US for row in result["findings"]))
        self.assertIn("celadon", result["answer"])

    def test_opening_interval_recap_keeps_subject_rows(self):
        self.pottery()
        result = self.ask("Recap the first ten minutes of the session.", ids=["week4"])
        self.assertTrue(result["findings"], result["answer"])
        self.assertTrue(all(row["video_id"] == "week4" and row["end"] <= 600 * US
                            for row in result["findings"]))
        self.assertIn("trimming", result["answer"])

    def test_out_of_scope_recording_reference_is_a_clarification(self):
        self.pottery()
        result = self.ask("What do they say in week 4?", ids=["week3"])
        self.assertEqual(result["outcome"], "clarification_required")
        self.assertEqual(result["findings"], [])
        self.assertIn("outside", result["answer"])

    def test_generic_end_window_keeps_end_visual_evidence(self):
        self.source("week5", filename="Pottery Class Week 5.mp4", duration=1800)
        self.visual("week5", 1700, "Crew credits roll over a black background.")
        self.speech("week5", 1750, "Thanks for watching the pottery class.")
        self.ready()
        result = self.ask("What is shown near the end of the pottery video?", ids=["week5"])
        self.assertTrue(result["findings"], result["answer"])
        self.assertTrue(any(row["start"] >= 1500 * US for row in result["findings"]))
        self.assertIn("credits", result["answer"].lower())


class QuoteBoundaryTests(Fixture):
    def rows(self):
        self.source("bench", duration=120)
        first = self.speech("bench", 10, "Then we sand the edge", length=2)
        second = self.speech("bench", 12, "until it feels smooth to the touch.", length=3)
        source = self.store.source("bench")
        row = dict(id=first, video_id="bench", start=10 * US, end=12 * US, kind="transcript",
                   answer="Then we sand the edge", evidence=[dict(id=first, kind="transcript", track=1,
                                                                  start=10 * US, end=12 * US)])
        other = dict(id=second, video_id="bench", start=12 * US, end=15 * US, kind="transcript",
                     answer="until it feels smooth to the touch.",
                     evidence=[dict(id=second, kind="transcript", track=1, start=12 * US, end=15 * US)])
        return attach_transcript_context(self.store, {"bench": source}, [row])[0], other

    def test_neighbouring_lines_are_context_not_citable_support(self):
        row, _ = self.rows()
        self.assertIn("smooth", row["context_text"])
        self.assertNotIn("support_text", row)

    def test_quote_from_uncited_neighbour_is_rejected(self):
        row, other = self.rows()
        claim = dict(type="fact", text='They sand it "until it feels smooth to the touch."', refs=["E1"])
        self.assertEqual(inspect_claim(claim, {"E1": row})[1], "unverified_quote")
        accepted, status = inspect_claim(claim | dict(refs=["E2"]), {"E1": row, "E2": other})
        self.assertIsNotNone(accepted)
        self.assertNotEqual(status, "unverified_quote")
        both, _ = inspect_claim(claim | dict(refs=["E1", "E2"]), {"E1": row, "E2": other})
        self.assertIsNotNone(both)

    def test_duration_claim_needs_matching_number_in_cited_evidence(self):
        row, _ = self.rows()
        aliases = {"E1": dict(id="x", video_id="x", start=0, end=5*US, kind="transcript",
                              answer="Eventually they cut it to a couple of minutes.", evidence=[])}
        claim = dict(type="fact", text="They shot 30 minutes straight and cut it down.", refs=["E1"])
        self.assertEqual(inspect_claim(claim, aliases)[1], "unverified_duration")
        aliases["E2"] = aliases["E1"] | {"id": "y", "answer": "We shot 30 minutes straight."}
        accepted, status = inspect_claim(claim | dict(refs=["E2"]), aliases)
        self.assertIsNotNone(accepted)
        self.assertEqual(status, "needs_review")
        self.assertEqual(inspect_claim(
            claim | dict(text="They shot 30 minutes straight [99].", refs=["E2"]), aliases)[0]["text"],
            "They shot 30 minutes straight.")

    def test_citation_labels_are_sequential_and_markers_remapped(self):
        citations = [dict(label="51", id="a"), dict(label="57", id="b"), dict(label="73", id="c")]
        message, removed = normalize_citation_labels("Facts. [51, 57, 73, 99]", citations)
        self.assertEqual([item["label"] for item in citations], ["1", "2", "3"])
        self.assertEqual(message, "Facts. [1, 2, 3]")
        self.assertEqual(removed, ["99"])


class AnchorTests(Fixture):
    def anchor(self, description):
        self.ready()
        sources = {"kiln": self.store.source("kiln")}

        def retrieve(query, speech, selected):
            return search_project(self.engine, self.project, "selected", selected, query, speech, Event(),
                                  allow_visual_suggestions=False)

        return temporal._resolve_single(self.engine, self.project, sources, description, speech_allowed=True,
                                        retrieve=retrieve)

    def studio(self):
        self.source("kiln", duration=900)
        self.speech("kiln", 60, "That glaze joke about the teapot was terrible.")
        self.speech("kiln", 200, "We will open the kiln now that it is hot.")
        self.speech("kiln", 400, "We will not open the kiln until the shelves cool down.")
        self.speech("kiln", 600, "Somebody asked whether the firing temperature was too high.")
        self.visual("kiln", 700, "A van crosses the bridge with crates.", environment="Nighttime riverside road")

    def test_spoken_comment_and_raised_topic_anchor_on_transcripts(self):
        self.studio()
        joke = self.anchor("the glaze joke")
        self.assertEqual(joke["status"], "resolved", joke.get("message"))
        self.assertEqual(joke["anchor"]["start"], 60 * US)
        raised = self.anchor("the firing temperature came up")
        self.assertEqual(raised["status"], "resolved", raised.get("message"))
        self.assertEqual(raised["anchor"]["start"], 600 * US)

    def test_negated_spoken_anchor_keeps_its_meaning(self):
        self.studio()
        result = self.anchor("they said they would not open the kiln")
        self.assertEqual(result["status"], "resolved", result.get("message"))
        self.assertEqual(result["anchor"]["start"], 400 * US)

    def test_negated_visible_event_is_not_anchored(self):
        self.studio()
        result = self.anchor("the van did not cross the bridge")
        self.assertEqual(result["status"], "missing")

    def test_visual_anchor_uses_the_full_observation_record(self):
        self.studio()
        result = self.anchor("the night van crossing")
        self.assertEqual(result["status"], "resolved", result.get("message"))
        self.assertTrue(any(ref["kind"] == "frame" for ref in result["anchor"]["evidence"]))

    def test_stemming_handles_doubled_consonants_irregular_forms_and_glued_tokens(self):
        self.assertEqual(temporal.content_terms("getting the stopped pump"), temporal.content_terms("get the stop pump"))
        self.assertEqual(temporal.content_terms("they found it"), temporal.content_terms("they find it"))
        self.assertIn("xp", temporal.content_terms("you get 7xp"))
        self.assertTrue(temporal.anchor_is_speech("the budget came up"))
        self.assertIn("com", temporal.content_terms("come back"))

    def test_joined_numeric_alpha_tokens_match_equivalent_spacing_forms(self):
        from backend.retrieval import token_variants

        self.assertIn("7xp", token_variants(["7", "xp"]))
        self.assertTrue({"7", "xp"} <= token_variants(["7xp"]))
        self.assertIn("12ab", token_variants(["12", "ab"]))
        self.assertTrue({"12", "ab"} <= token_variants(["12ab"]))
        self.assertIn("ab3", token_variants(["ab", "3"]))
        self.assertTrue({"ab", "3"} <= token_variants(["ab3"]))
        for sid, stored, description in (
                ("joined", "We get 7xp after clearing the lane.", "they said they got 7 XP"),
                ("spaced", "We get 7 XP after clearing the lane.", "they said they got 7xp")):
            with self.subTest(sid=sid):
                self.source(sid, duration=300)
                self.speech(sid, 100, stored)
                self.ready()
                sources = {sid: self.store.source(sid)}

                def retrieve(query, speech, selected):
                    return search_project(self.engine, self.project, "selected", selected, query, speech,
                                          Event(), allow_visual_suggestions=False)

                result = temporal._resolve_single(self.engine, self.project, sources, description,
                                                  speech_allowed=True, retrieve=retrieve)
                self.assertEqual(result["status"], "resolved", result.get("message"))
                self.assertEqual(result["anchor"]["start"], 100 * US)



class MixedModalityTests(Fixture):
    def workshop(self):
        self.source("shop", duration=600)
        self.speech("shop", 120, "Now we sand the walnut tabletop with a fine grit block.")
        self.speech("shop", 400, "Remember to wear gloves when you apply the oil finish.")
        self.visual("shop", 118, "A person kneels beside a long table in a garage workshop.",
                    environment="Garage workshop with pegboard tools")
        self.visual("shop", 300, "Sawdust is swept into a corner.")
        self.ready()

    def ask(self, query):
        return converse(self.engine, self.project, None, query, True, False, Event(), persist=False)

    def test_mixed_questions_are_planned_as_combined_search(self):
        for query in ("What do they say about the walnut tabletop and where are they?",
                      "When they talk about the walnut tabletop, what can be seen?",
                      "In the garage, what is said and what is shown?",
                      "At the start, what do they say about the walnut tabletop and what is on screen?",
                      "What do they say right at the end of the video, and what appears on screen?",
                      "What are they looking for on the map around 58 minutes, and what does the screen show?"):
            self.assertTrue(temporal.explicit_mixed(query), query)
            self.assertEqual(local_plan(query)[0]["tool"], "search", query)
        self.assertFalse(temporal.explicit_mixed("What do they say about the walnut tabletop?"))
        self.assertFalse(temporal.explicit_mixed("Using only the transcript, what is said and what is shown?"))
        self.assertEqual(local_plan("What do they say about the walnut tabletop?")[0]["tool"], "speech")

    def test_mixed_inflected_speech_topic_survives_focus_filter(self):
        self.source("shop", duration=600)
        self.speech("shop", 120, "Okay, do you want to upgrade our weapons?")
        self.visual("shop", 118, "Inventory screens alternate with wooden room views.")
        self.ready()
        result = self.ask("What do they say about upgrading weapons and what are they doing then?")
        kinds = {ref["kind"] for row in result["findings"] for ref in row["evidence"]}
        self.assertEqual(kinds, {"transcript", "frame"}, result["answer"])
        self.assertIn("upgrade our weapons", result["answer"])

    def test_mixed_answer_keeps_speech_and_adds_co_timed_visual_evidence(self):
        self.workshop()
        result = self.ask("What do they say about the walnut tabletop and where are they?")
        kinds = {ref["kind"] for row in result["findings"] for ref in row["evidence"]}
        self.assertEqual(kinds, {"transcript", "frame"}, result["answer"])
        visual = [row for row in result["findings"] if row["kind"] == "ai_observation"]
        self.assertTrue(all(90 * US <= row["start"] < row["end"] <= 150 * US for row in visual))
        self.assertNotIn("Sawdust", result["answer"])

    def test_mixed_answer_reports_missing_visual_half(self):
        self.workshop()
        result = self.ask("What do they say about the oil finish and what can be seen?")
        self.assertTrue(any(ref["kind"] == "transcript" for row in result["findings"] for ref in row["evidence"]))
        self.assertFalse(any(ref["kind"] == "frame" for row in result["findings"] for ref in row["evidence"]))
        self.assertIn("visual part", result["notice"])

    def test_discussion_question_without_saved_context_still_searches_speech(self):
        self.workshop()
        result = self.ask("When they talk about the oil finish, what can be seen?")
        self.assertTrue(any("gloves" in row["answer"] for row in result["findings"]), result["answer"])

    def test_mixed_detection_and_component_queries_avoid_reported_speech_false_positives(self):
        questions = {
            "What do they say about the walnut tabletop and where are they?": True,
            "When they talk about the walnut tabletop, what can be seen?": True,
            "What did they say and see right after the oven opened?": True,
            "Using only the transcript, what is said and what is shown?": False,
            "After saying they know what it looks like, what material do they say they need?": False,
            "What do they say about the walnut tabletop?": False,
        }
        for query, expected in questions.items():
            self.assertEqual(temporal.explicit_mixed(query), expected, query)
            if expected:
                components = temporal.requested_components(query)
                self.assertTrue(components["speech"] and components["visual"], query)
                self.assertTrue(components["speech_query"] and components["visual_query"])

    def test_mixed_retrieval_carries_three_candidate_moments_and_both_lanes(self):
        self.source("shop", duration=900)
        self.speech("shop", 120, "Now we sand the walnut tabletop with a fine grit block.")
        self.speech("shop", 520, "We sand the walnut tabletop again near the far bench.")
        self.speech("shop", 760, "The walnut tabletop needs a second coat by the window.")
        self.visual("shop", 118, "A person kneels beside a long table in a garage workshop.",
                    environment="Garage workshop with pegboard tools")
        self.visual("shop", 518, "A worker wipes dust from a walnut tabletop near the bench.")
        self.visual("shop", 758, "A walnut tabletop sits beside a bright window.")
        self.ready()
        source = self.store.source("shop")
        rows = mixed_component_rows(self.engine, self.project, {"shop": source},
                                    "What do they say about the walnut tabletop and where are they?",
                                    True, Event(), Budget(perf_counter() + 30, Event()), None)
        self.assertIn("transcript", {ref["kind"] for row in rows for ref in row["evidence"]})
        self.assertIn("frame", {ref["kind"] for row in rows for ref in row["evidence"]})
        visual = [row for row in rows if row.get("mixed_role") == "visual"]
        self.assertTrue(any(100 * US <= row["start"] <= 130 * US for row in visual), visual)
        self.assertTrue(any(500 * US <= row["start"] <= 530 * US for row in visual), visual)

    def test_balanced_mixed_truncation_never_drops_a_whole_lane(self):
        speech = [dict(id=f"s{i}", video_id="shop", kind="transcript", start=i * US, end=(i + 1) * US,
                       answer=f"speech {i}", evidence=[dict(id=f"s{i}", kind="transcript")])
                  for i in range(20)]
        visual = [dict(id=f"v{i}", video_id="shop", kind="ai_observation", start=i * US, end=(i + 1) * US,
                       answer=f"visual {i}", mixed_role="visual", evidence=[dict(id=f"v{i}", kind="frame")])
                   for i in range(2)]
        trimmed = _mixed_balanced_limit(speech + visual, 18)
        self.assertEqual(len(trimmed), 18)
        self.assertEqual({row.get("mixed_role") for row in trimmed if row["id"].startswith("v")}, {"visual"})
        self.assertTrue(any(row["id"].startswith("v") for row in trimmed))
        self.assertTrue(any(row["id"].startswith("s") for row in trimmed))

    def test_original_frame_fallback_uses_speech_anchor_only_without_indexed_visuals(self):
        self.source("pov", duration=300)
        self.speech("pov", 100, "We are standing in a field of red flowers.")
        self.ready()
        source = self.store.source("pov")
        speech_row = dict(id="pov-speech-100", video_id="pov", kind="transcript", start=100 * US, end=104 * US,
                          answer="We are standing in a field of red flowers.", mixed_role="speech",
                          evidence=[dict(id="pov-speech-100", kind="transcript")])
        seen = []

        def describe(store, reasoner, current, at, query, budget, **kwargs):
            seen.append((current["id"], at))
            return dict(id="pov-frame", video_id="pov", start=max(0, at - 250_000), end=at + 300_000,
                        kind="sampled_frame_observation", answer="A field of red flowers fills the frame.",
                        evidence=[dict(id="pov-frame", kind="frame", time=at)])

        with patch("backend.setup_profile.verified", return_value=True), \
                patch.object(self.engine.reasoner, "authorize"), \
                patch("backend.reaction_verification.describe_clock_frame", side_effect=describe):
            rows, errors = mixed_original_frame_rows(
                self.engine, {"pov": source}, [speech_row], "What is shown while they describe the flowers?",
                Budget(perf_counter() + 30, Event()), Event())
        self.assertEqual(errors, [])
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], "pov")
        self.assertTrue(100 * US <= seen[0][1] < 105 * US)
        self.assertEqual(rows[0]["mixed_role"], "visual")
        self.assertTrue(rows[0]["co_timed"])
        with patch("backend.reaction_verification.describe_clock_frame",
                   side_effect=AssertionError("Indexed visual evidence should skip original-frame fallback.")):
            rows, errors = mixed_original_frame_rows(
                self.engine, {"pov": source}, [speech_row, rows[0]], "What is shown?",
                Budget(perf_counter() + 30, Event()), Event())
        self.assertEqual((rows, errors), ([], []))


class MixedCloudTests(Fixture):
    def build_settings(self):
        return Settings(database=self.root / "fixture.sqlite3", auto_index=False, ingest_reasoning=False,
                        cloud_enabled=True, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                        reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION,
                        api_key="fixture", timeout=5)

    def authorize(self, sid, modalities=("context", "frames", "transcripts")):
        self.store.set_workspace_cloud_consent(self.settings, set(modalities))

    def provider(self, draft_modalities):
        def infer(source, prompt, schema, *args, kind, **kwargs):
            if kind == "conversation_plan":
                return dict(
                    intent="search", scope="project",
                    required_modalities=["visual"], optional_modalities=["speech"],
                    excluded_modalities=[], reach="targeted",
                    channels=["observations", "visual"], source_ordinals=[], reference=0,
                    count=0, count_min=0, count_max=0, window_position="none",
                    each_mode="none", total_mode="none", distinct=False,
                    chronological=False, non_overlap=False, disposition="plan",
                    at=-1, start=-1, end=-1, each_min=-1, each_max=-1, each_preferred=-1,
                    total_min=-1, total_max=-1, total_preferred=-1, window_seconds=-1)
            if kind == "conversation_answer":
                packet = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
                def aliases_for(modality):
                    return [alias for alias, row in packet.items()
                            if modality in row.get("provenance", [])]
                speech_aliases, visual_aliases = aliases_for("transcript"), aliases_for("frame")
                chosen = []
                if "speech" in draft_modalities and speech_aliases:
                    alias = speech_aliases[0]
                    chosen.append(dict(type="fact", text=packet[alias]["text"], refs=[alias]))
                if "visual" in draft_modalities and visual_aliases:
                    alias = visual_aliases[0]
                    chosen.append(dict(type="fact", text=packet[alias]["text"], refs=[alias]))
                return dict(claims=chosen, uncertainty="", more=[])
            if kind == "conversation_claim_review":
                return dict(verdicts=[])
            raise AssertionError(f"Unexpected provider call: {kind}")
        return infer

    def test_speech_only_provider_draft_is_supplemented_with_cited_visual_evidence(self):
        self.source("shop", duration=600)
        self.speech("shop", 120, "Now we sand the walnut tabletop with a fine grit block.")
        self.visual("shop", 118, "A person kneels beside a long table in a garage workshop.",
                    environment="Garage workshop with pegboard tools")
        self.ready()
        self.authorize("shop")
        with patch.object(self.engine.reasoner, "infer", side_effect=self.provider({"speech"})):
            result = converse(self.engine, self.project, ["shop"],
                              "What do they say about the walnut tabletop and where are they?",
                              True, True, Event(), persist=False)
        self.assertEqual(result["mode"], "deepseek", result)
        kinds = {ref["kind"] for row in result["findings"] for ref in row["evidence"]}
        self.assertEqual(kinds, {"transcript", "frame"}, result["answer"])
        self.assertNotIn("visual part", result["notice"])
        self.assertIn("mixed_visual_supplement",
                      [item["reason"] for item in result["claim_diagnostics"]])
        self.assertTrue(any("garage workshop" in claim["text"].lower() or "long table" in claim["text"].lower()
                            for claim in result["claims"]), result["claims"])

    def test_visual_only_provider_draft_keeps_both_component_citations(self):
        self.source("shop", duration=600)
        self.speech("shop", 120, "Now we sand the walnut tabletop with a fine grit block.")
        self.visual("shop", 118, "A person kneels beside a long table in a garage workshop.",
                    environment="Garage workshop with pegboard tools")
        self.ready()
        self.authorize("shop")
        with patch.object(self.engine.reasoner, "infer", side_effect=self.provider({"visual"})):
            result = converse(self.engine, self.project, ["shop"],
                              "What do they say about the walnut tabletop and where are they?",
                              True, True, Event(), persist=False)
        kinds = {ref["kind"] for row in result["findings"] for ref in row["evidence"]}
        self.assertEqual(kinds, {"transcript", "frame"}, result["answer"])
        self.assertIn("mixed_speech_supplement",
                      [item["reason"] for item in result["claim_diagnostics"]])

    def test_missing_visual_evidence_sets_partial_notice_and_outcome(self):
        self.source("talk", duration=600)
        self.speech("talk", 120, "Now we sand the walnut tabletop with a fine grit block.")
        self.ready()
        self.authorize("talk")
        with patch.object(self.engine.reasoner, "infer", side_effect=self.provider({"speech"})):
            result = converse(self.engine, self.project, ["talk"],
                              "What do they say about the walnut tabletop and where are they?",
                              True, True, Event(), persist=False)
        self.assertIn("visual part", result["notice"])
        self.assertEqual(result["outcome"], "partial")
        self.assertTrue(all(ref["kind"] == "transcript" for row in result["findings"]
                            for ref in row["evidence"]))


class PartialCoverageTests(Fixture):
    def test_later_successful_search_does_not_hide_an_earlier_gap(self):
        aggregate = {}
        record_search_coverage(aggregate, dict(coverage=[
            dict(video_id="a", filename="a.mp4", state="searched"),
            dict(video_id="b", filename="b.mp4", state="deferred", reason="deadline")]))
        record_search_coverage(aggregate, dict(coverage=[
            dict(video_id="a", filename="a.mp4", state="searched"),
            dict(video_id="b", filename="b.mp4", state="searched")]))
        self.assertTrue(aggregate["incomplete"])
        self.assertEqual(aggregate["outcome"], "partial")
        self.assertEqual(aggregate["searched_videos"], 1)

    def test_positive_evidence_from_searched_recordings_survives_a_gap(self):
        self.source("kiln", duration=600)
        self.source("glaze", duration=600)
        self.speech("kiln", 200, "We open the kiln door and check the cones.")
        self.visual("kiln", 230, "Shelves of fired pots are lifted out of the kiln.")
        self.ready()
        sources = {sid: self.store.source(sid) for sid in ("kiln", "glaze")}
        real = search_project

        def partial(engine, project, scope, selected, query, *args, **kwargs):
            result = real(engine, project, scope, ["kiln"], query, *args, **kwargs)
            result["coverage"].append(dict(video_id="glaze", filename="glaze.mp4", state="deferred",
                                           reason="deadline", detail="The recording search reached its time limit."))
            result["incomplete"] = True
            return result

        diagnostics = {}
        execution = Execution("sequence", "sequence", tuple(sources))
        with patch("backend.conversational.search_project", side_effect=partial):
            rows, ranges = structured_records(self.engine, self.project, sources, execution,
                                              "What happens around opening the kiln door?", True, None, Event(),
                                              self.engine_budget(), search_diagnostics=diagnostics)
        self.assertTrue(rows)
        self.assertTrue(all(row["video_id"] == "kiln" for row in rows))
        self.assertTrue(diagnostics["incomplete"])

    def engine_budget(self):
        return Budget(perf_counter() + 60, Event())


class HybridFailureTests(Fixture):
    def failure(self, *reasons):
        from backend.conversations import HybridUnavailable

        return HybridUnavailable(dict(mode="local", requested_mode="hybrid", fallback=list(reasons)), {})

    def test_failure_causes_are_distinguished(self):
        from backend.chat_streams import ChatStreams

        cases = {("citation_validation",): ("unverified_output", True, "hybrid_unverified"),
                 ("output_limit", "malformed_output"): ("unverified_output", True, "hybrid_unverified"),
                 ("provider_timeout", "citation_validation"): ("unavailable", True, "hybrid_unavailable"),
                 ("http_503",): ("unavailable", True, "hybrid_unavailable"),
                 ("http_401",): ("settings", False, "hybrid_unavailable"),
                 ("frame_authorization", "citation_validation"): ("settings", False, "hybrid_unavailable")}
        for reasons, (cause, retryable, code) in cases.items():
            error = self.failure(*reasons)
            self.assertEqual((error.cause, error.retryable), (cause, retryable), reasons)
            body = ChatStreams.describe_error(error, False)
            self.assertEqual((body["code"], body["retryable"], body["cause"]), (code, retryable, cause), reasons)

    def test_http_status_reflects_the_cause(self):
        self.source("bake")
        self.speech("bake", 40, "We rest the dough overnight.")
        self.ready()
        for reasons, status, code in ((["citation_validation"], 502, "hybrid_unverified"),
                                      (["provider_transport"], 503, "hybrid_unavailable")):
            with patch("backend.app.Engine", return_value=self.engine), \
                    patch("backend.conversations.Conversations.send", side_effect=self.failure(*reasons)), \
                    TestClient(create_app(self.settings), base_url="http://127.0.0.1",
                               raise_server_exceptions=False) as client:
                convo = client.post(f"/api/projects/{self.project}/conversations",
                                    json={"name": "x", "scope": "project"}).json()["id"]
                reply = client.post(f"/api/projects/{self.project}/conversations/{convo}/messages",
                                    json={"text": "Why do they rest the dough?", "cloud": True})
            self.assertEqual(reply.status_code, status, reply.text)
            error = reply.json()["error"]
            self.assertEqual(error["code"], code)
            self.assertEqual(error["details"]["fallback"], reasons)


class CloudVisualTests(Fixture):
    def build_settings(self):
        return Settings(database=self.root / "fixture.sqlite3", auto_index=False, ingest_reasoning=False,
                        cloud_enabled=True, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                        reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION,
                        api_key="fixture", timeout=5)

    def authorize(self, sid, modalities=("context", "frames")):
        self.engine.consent(sid, list(modalities), DEEPSEEK_URL, DEEPSEEK_MODEL, DEEPSEEK_VERSION)

    def test_unauthorized_visual_request_does_not_dispatch_frames_to_provider(self):
        self.source("camera", duration=120)
        self.visual("camera", 40, "A person holds a red cup near a workbench.")
        self.ready()
        self.authorize("camera", ["context"])
        query = "At 0:40, what is the person holding?"
        with patch("backend.setup_profile.verified", return_value=True), \
                patch.object(self.engine.reasoner, "infer",
                             side_effect=AssertionError("Unauthorized frames reached the provider.")):
            result = converse(self.engine, self.project, ["camera"], query, True, True, Event())
        self.assertIn("frame_authorization", [failure["reason"] for failure in result["failures"]])
        self.assertIn("permissions", result["answer"].lower())
        self.assertNotIn("red cup", result["answer"])

    def test_uncertain_visual_interpretation_is_labelled_possible_match(self):
        self.source("camera", duration=120)
        frame = "camera-investigation-frame"
        with self.store.connect() as db:
            db.execute("INSERT INTO image VALUES (?,?,?)", (frame, b"fixture", 0))
            db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)",
                       (frame, "camera", 10 * US, 10, "1/1", frame, 1))
        self.ready()
        self.authorize("camera", ["context", "frames", "transcripts"])
        query = "Describe what is visible from 0:10 to 0:20."
        response = dict(source="camera", clips=[dict(
            verdict="supported", basis="visible_state", start=10 * US, end=12 * US,
            answer="A red square sits on a table.",
            uncertainty="The object may be a folded cloth rather than a square.",
            evidence=[dict(id=frame, kind="frame", time=10 * US)],
        )])
        with patch.object(self.engine, "ask", return_value=response):
            result = converse(self.engine, self.project, ["camera"], query, True, True, Event())
        self.assertIn("Possible match, not confirmed", result["answer"])
        self.assertIn("folded cloth", result["answer"])
        self.assertTrue(result["findings"])
        self.assertTrue(all(ref["kind"] == "frame" for row in result["findings"]
                            for ref in row["evidence"]))


class VisualClaimTests(Fixture):
    def test_without_using_speech_is_an_explicit_visual_constraint(self):
        self.assertFalse(apply_visual_only("Without using speech: where is the red corridor?", True))
        self.assertFalse(apply_visual_only("Use visual evidence only: where is the red corridor?", True))

    def test_visual_clock_holding_or_wearing_routes_to_clock_inspection(self):
        for query in ("At 0:45, what is the person holding?",
                      "At 0:45, what is the person wearing?"):
            self.assertTrue(visual_clock_request(query), query)
            plan = local_plan(query)[0]
            self.assertEqual((plan["tool"], plan["part"], plan["seconds"]), ("temporal", "clock", 45))
            self.assertFalse(apply_visual_only(query, True))

    def test_explicit_visual_timestamp_uses_frame_inspection_not_speech_only(self):
        self.source("camera", duration=120)
        self.visual("camera", 40, "A person holds a red cup near a workbench.")
        self.speech("camera", 40, "The speaker mentions a red cup on the workbench.")
        self.ready()
        query = "At 0:40, what is the person holding?"
        result = converse(self.engine, self.project, ["camera"], query, True, False, Event())
        self.assertEqual(result["evidence_plan"]["verification"], "original_frame")
        self.assertTrue(all(ref["kind"] == "frame" for row in result["findings"]
                            for ref in row["evidence"]))
        self.assertTrue(any(row["kind"] == "frame_candidate" for row in result["findings"]))
        self.assertNotIn("speaker mentions", result["answer"].lower())

    def test_speech_only_request_does_not_dispatch_frame_inspection(self):
        self.source("camera", duration=120)
        self.speech("camera", 40, "The speaker explains the red cup on the workbench.")
        self.visual("camera", 40, "A person holds a red cup near a workbench.")
        self.ready()
        query = "At 0:40, what did the speaker say? Use only the transcript."
        self.assertFalse(visual_clock_request(query))
        self.assertTrue(apply_visual_only(query, True))
        with patch("backend.reaction_verification.inspect_clock_points",
                   side_effect=AssertionError("Speech-only request inspected original frames.")), \
                patch("backend.reaction_verification.describe_clock_frame",
                      side_effect=AssertionError("Speech-only request described original frames.")):
            result = converse(self.engine, self.project, ["camera"], query, True, False, Event())
        self.assertTrue(result["findings"])
        self.assertTrue(all(ref["kind"] == "transcript" for row in result["findings"]
                            for ref in row["evidence"]))

    def test_frame_citation_does_not_auto_verify_unrelated_or_hedged_claims(self):
        aliases = {"E1": dict(id="frame-row", video_id="camera", start=10 * US, end=12 * US,
                              kind="sampled_frame_observation",
                              answer="A blue mug sits on the table.",
                              evidence=[dict(id="frame-1", kind="frame", time=10 * US)])}
        plain, status = inspect_claim(dict(type="fact", text="A red cup is held by a person.", refs=["E1"]),
                                      aliases)
        self.assertIsNotNone(plain)
        self.assertEqual(status, "needs_review")
        hedged, status = inspect_claim(
            dict(type="fact", text="It is possibly a red cup held by a person.", refs=["E1"]), aliases)
        self.assertIsNotNone(hedged)
        self.assertEqual(status, "needs_review")
        quoted, status = inspect_claim(
            dict(type="fact", text='It is possibly "a red cup held by a person."', refs=["E1"]), aliases)
        self.assertIsNone(quoted)
        self.assertEqual(status, "unverified_quote")
        inference, status = inspect_claim(
            dict(type="inference", text="A red cup is possibly visible.", refs=["E1"]), aliases)
        self.assertIsNone(inference)
        self.assertEqual(status, "inference_needs_distinct_evidence")

    def test_uncertainty_wording_does_not_turn_unsupported_visual_claim_into_verified_fact(self):
        aliases = {"E1": dict(id="frame-row", video_id="camera", start=10 * US, end=12 * US,
                              kind="sampled_frame_observation",
                              answer="A blue mug sits on the table.",
                              evidence=[dict(id="frame-1", kind="frame", time=10 * US)])}
        draft = dict(claims=[dict(type="fact", text="A red cup is possibly held by a person.",
                                  refs=["E1"])], uncertainty="", more=[])

        def reject(prompt, schema, limit, kind):
            self.assertEqual(kind, "conversation_claim_review")
            return {"verdicts": [{"claim": 1, "status": "unsupported"}]}

        accepted, diagnostics, failure = review_claims(
            draft, aliases, {"E1": dict(text=aliases["E1"]["answer"], kind=aliases["E1"]["kind"],
                                        video=1, start_us=10 * US, end_us=12 * US)},
            reject, 0, None, query="What is the person holding?")
        self.assertEqual(accepted, [])
        self.assertIsNone(failure)
        self.assertIn("unsupported", [item["reason"] for item in diagnostics])


class SpeechAvailabilityTests(Fixture):
    def test_missing_speech_model_is_recorded_and_reported(self):
        from backend.context import audio_pass

        self.source("silent", duration=120)
        self.visual("silent", 30, "A kettle boils on a camping stove.")
        with self.store.connect() as db:
            db.execute("UPDATE source SET audio_status='pending' WHERE id='silent'")
        settings = Settings(database=self.root / "fixture.sqlite3", auto_index=False, whisper=None)
        missing = ValueError("Set VIDEO_WHISPER_DIR to the existing offline Faster Whisper Small snapshot.")
        with patch("backend.audio_index.transcribe", side_effect=missing):
            audio_pass(self.store, self.store.source("silent"), settings, Event())
        source = self.store.source("silent")
        self.assertEqual(source["audio_status"], "disabled")
        self.assertIn("no local speech model", source["audio_error"])
        self.ready()
        result = converse(self.engine, self.project, None, "What do they say about the kettle?", True, False, Event(),
                          persist=False)
        self.assertIn("Speech was not indexed", result["notice"])

if __name__ == "__main__":
    unittest.main()
