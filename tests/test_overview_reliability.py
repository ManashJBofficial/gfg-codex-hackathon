"""Failure-injection and recovery tests for hierarchical overview generation."""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, RLock
from time import monotonic, sleep, time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ConfigurationError, Settings, US, encode
from backend.engine import Engine
from backend.ingestion import Ingestion
from backend.multimodal import build_multimodal, enrich_episode
from backend.overview import DIGEST_LIMIT, FINAL_LIMIT, OverviewRecoveryError, generate_overview
from backend.provider_usage import usage
from backend.reasoner import (InvalidModelOutput, RateLimited, Reasoner, StructuredOutputLimit,
                              TemporaryProviderError, object_schema, short_text)
from backend.store import Store
from test_ingestion import Encoder, OfflineReasoner

DATA_ROOT.mkdir(parents=True, exist_ok=True)
OBSERVATION_SECONDS = 30


def _source(store, source_id="source-1", count=40, *, context_version="v1", fingerprint="fp-1",
            audio_status="silent"):
    duration = count * OBSERVATION_SECONDS * US
    with store.connect() as db:
        db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                      video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (source_id, f"fixture://{source_id}.mp4", fingerprint, 1, 0, 0, duration, "[]", 0,
                    "visual-v1", "fixture", "complete", "complete", context_version, audio_status))
        body = dict(environment="studio", visible_entities=["square"], activities=["square shown"],
                    events=["square changes"], state_changes=["color changes"],
                    progression="A square changes color.", uncertainty="", evidence=[])
        for index in range(count):
            start = index * OBSERVATION_SECONDS * US
            end = (index + 1) * OBSERVATION_SECONDS * US
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       (f"o-{index:03d}", source_id, start, end, encode(body), "fixture-model", context_version))
    return store.source(source_id)


def _digest(start_observation, end_observation, chapters=None):
    count = end_observation - start_observation + 1
    chapter_count = min(chapters if chapters is not None else 2, count)
    ends = [start_observation - 1 + (index * count) // chapter_count
            for index in range(1, chapter_count + 1)]
    previous = start_observation - 1
    items = []
    for index, end in enumerate(ends, 1):
        items.append({
            "end_observation": end, "title": f"Chapter {index}",
            "description": f"Visible changes in observations {previous + 1}-{end}.",
            "activities": ["Observing a square"], "highlights": [min(end, previous + 1)],
            "uncertainty": "",
        })
        previous = end
    return {
        "title": f"Segment {start_observation}-{end_observation}",
        "overview": f"Observations {start_observation}-{end_observation} show a colored square changing.",
        "activities": ["Observing a square"],
        "chapters": items,
        "notable": [end_observation],
        "uncertainties": [],
        "questions": [{"question": "What changed?", "observation": start_observation}],
    }


def _final(observation_count, chapters=None):
    chapter_count = min(chapters if chapters is not None else (7 if observation_count >= 12 else 2),
                        observation_count)
    ends = [(index * observation_count) // chapter_count for index in range(1, chapter_count + 1)]
    previous = 0
    items = []
    for index, end in enumerate(ends, 1):
        items.append({
            "end_observation": end, "title": f"Part {index}",
            "description": f"Visible square activity in observations {previous + 1}-{end}.",
            "activities": ["Observing a square"], "highlights": [min(end, previous + 1)],
            "uncertainty": "",
        })
        previous = end
    return {
        "title": "Color square overview",
        "overview": "A colored square appears and changes throughout the recording.",
        "activities": ["Observing a square"],
        "chapters": items,
        "notable": [observation_count],
        "uncertainties": [],
        "questions": [{"question": "What happens overall?", "observation": 1}],
    }


def _batch_range(prompt):
    match = re.search(r"Summarize observations (\d+)-(\d+)", prompt)
    if match:
        return int(match.group(1)), int(match.group(2))
    match = re.search(r"Covered range: observations (\d+)-(\d+)", prompt)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


class ScriptedReasoner:
    def __init__(self, responder, *, provider="deepseek", model="deepseek-flash"):
        self.settings = SimpleNamespace(provider=provider, reasoner_model=model,
                                        reasoner_version="fixture-version", model_scope="fixture-scope")
        self.authorization_lock = RLock()
        self.responder = responder
        self.calls = []

    def authorize(self, source, modalities):
        return None

    def close(self):
        return None

    def infer(self, source, prompt, schema, images=(), transcript=False, *, kind="context",
              normalize=None, limit=360, **kwargs):
        call = {"kind": kind, "prompt": prompt, "limit": limit, "schema": schema,
                "number": len(self.calls) + 1}
        self.calls.append(call)
        result = self.responder(self, call)
        if callable(normalize):
            result = normalize(result)
        return result


def _default_responder(total, *, fail=None):
    def respond(reasoner, call):
        kind, prompt = call["kind"], call["prompt"]
        if fail is not None:
            outcome = fail(reasoner, call)
            if outcome is not None:
                return outcome
        if kind.startswith("structured_overview"):
            return _final(total)
        if kind.startswith("overview_batch"):
            start, end = _batch_range(prompt)
            return _digest(start, end)
        if kind.startswith("overview_reduction"):
            start, end = _batch_range(prompt)
            return _digest(start, end, chapters=2)
        if kind.startswith("overview_final"):
            return _final(total)
        raise AssertionError(f"Unexpected request kind {kind}")
    return respond


def _count_observations(store, source_id="source-1", context_version="v1"):
    with store.connect() as db:
        return db.execute("SELECT COUNT(*) FROM observation WHERE source=? AND context_key=?",
                          (source_id, context_version)).fetchone()[0]


def _settings(database, *, cloud=True):
    return Settings(database=database, provider="deepseek", cloud_enabled=cloud,
                    reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                    reasoner_version=DEEPSEEK_VERSION, api_key="fixture-key" if cloud else "",
                    timeout=5, auto_index=False, ingest_reasoning=False, decode_backend="cpu",
                    observation_seconds=OBSERVATION_SECONDS, context_workers=1)


class OverviewReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=DATA_ROOT, prefix="overview-reliability-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_output_truncation_splits_small_recording_without_repeating_request(self):
        store = Store(self.root / "split-small.sqlite3")
        source = _source(store, count=2, audio_status="silent")
        state = {"truncated": False}

        def fail(reasoner, call):
            if call["kind"] == "structured_overview" and not state["truncated"]:
                state["truncated"] = True
                raise StructuredOutputLimit("Model output reached the structured response token limit.")
            return None

        reasoner = ScriptedReasoner(_default_responder(2, fail=fail))
        output = generate_overview(store, reasoner, source)
        self.assertEqual(output["observation_count"], 2)
        self.assertEqual(reasoner.calls[0]["kind"], "structured_overview")
        self.assertEqual(reasoner.calls[0]["limit"], FINAL_LIMIT)
        self.assertEqual([call["kind"] for call in reasoner.calls],
                         ["structured_overview", "overview_batch", "overview_batch", "overview_final"])
        self.assertEqual([_batch_range(call["prompt"]) for call in reasoner.calls[1:3]], [(1, 1), (2, 2)])
        self.assertEqual(reasoner.calls[1]["limit"], DIGEST_LIMIT)
        self.assertEqual(len({call["prompt"] for call in reasoner.calls}), len(reasoner.calls))
        self.assertIsNone(store.overview_checkpoint(source["id"], source["context_version"]))

    def test_adaptive_batch_splitting_persists_partial_checkpoints(self):
        store = Store(self.root / "split-batch.sqlite3")
        source = _source(store, count=60)
        state = {"failed": False}

        def fail(reasoner, call):
            if call["kind"] == "overview_batch" and _batch_range(call["prompt"]) == (1, 24) and not state["failed"]:
                state["failed"] = True
                raise StructuredOutputLimit("Model output reached the structured response token limit.")
            return None

        reasoner = ScriptedReasoner(_default_responder(60, fail=fail))
        output = generate_overview(store, reasoner, source)
        batch_ranges = [_batch_range(call["prompt"]) for call in reasoner.calls if call["kind"].startswith("overview_batch")]
        self.assertEqual(batch_ranges[:4], [(1, 24), (1, 12), (13, 24), (25, 48)])
        self.assertNotIn((1, 24), batch_ranges[1:])
        self.assertEqual(output["observation_count"], 60)
        self.assertEqual(output["chapters"][-1]["end"], source["duration"])
        self.assertEqual(_count_observations(store), 60)
        self.assertIsNone(store.overview_checkpoint(source["id"], source["context_version"]))

    def test_partial_checkpoint_resumes_only_missing_batches_after_connection_failure(self):
        database = self.root / "resume.sqlite3"
        store = Store(database)
        source = _source(store, count=40)

        def fail_second(reasoner, call):
            if call["kind"] == "overview_batch" and _batch_range(call["prompt"]) == (25, 40):
                raise TemporaryProviderError("DeepSeek inference timed out.")
            return None

        first = ScriptedReasoner(_default_responder(40, fail=fail_second))
        with self.assertRaises(TemporaryProviderError):
            generate_overview(store, first, source)
        checkpoint = store.overview_checkpoint(source["id"], source["context_version"])
        self.assertIsNotNone(checkpoint)
        self.assertIn("L0:1-24", checkpoint["units"])
        completed = checkpoint["units"]["L0:1-24"]
        self.assertEqual(completed["status"], "complete")
        self.assertEqual(completed["source_id"], source["id"])
        self.assertEqual(completed["context_version"], source["context_version"])
        self.assertEqual(completed["start"], 0)
        self.assertEqual(completed["end"], 24 * OBSERVATION_SECONDS * US)
        self.assertEqual(completed["digest"]["chapters"][-1]["end_observation"], 24)
        self.assertIsNone(store.overview(source["id"], source["context_version"]))

        reopened = Store(database)
        second = ScriptedReasoner(_default_responder(40))
        output = generate_overview(reopened, second, reopened.source(source["id"]))
        requested_ranges = [_batch_range(call["prompt"]) for call in second.calls
                            if call["kind"].startswith("overview_batch")]
        self.assertEqual(requested_ranges, [(25, 40)])
        self.assertEqual([call["kind"] for call in second.calls], ["overview_batch", "overview_final"])
        self.assertEqual(output["observation_count"], 40)
        self.assertEqual(_count_observations(reopened), 40)
        self.assertIsNone(reopened.overview_checkpoint(source["id"], source["context_version"]))

    def test_repeated_truncation_exhausts_bounded_adaptive_attempts(self):
        store = Store(self.root / "repeated-truncation.sqlite3")
        source = _source(store, count=24)

        def always_truncate(reasoner, call):
            raise StructuredOutputLimit("Model output reached the structured response token limit.")

        reasoner = ScriptedReasoner(_default_responder(24, fail=always_truncate))
        with self.assertRaises(OverviewRecoveryError) as context:
            generate_overview(store, reasoner, source)
        self.assertIn("structured output limit", str(context.exception))
        batch_ranges = [_batch_range(call["prompt"]) for call in reasoner.calls]
        self.assertTrue(all(batch_ranges))
        self.assertEqual(len(batch_ranges), len(set(batch_ranges)))
        self.assertLessEqual(len(reasoner.calls), 8)
        checkpoint = store.overview_checkpoint(source["id"], source["context_version"])
        self.assertIsNotNone(checkpoint)
        self.assertTrue(any(unit.get("status") in {"split", "failed"}
                            for unit in checkpoint["units"].values()))
        self.assertIsNone(store.overview(source["id"], source["context_version"]))

    def test_invalid_structured_output_is_corrected_then_split_when_needed(self):
        store = Store(self.root / "invalid.sqlite3")
        source = _source(store, count=2)
        state = {"single": 0}

        def fail_single_once(reasoner, call):
            if call["kind"] == "structured_overview":
                state["single"] += 1
                raise InvalidModelOutput("Model output failed the structured evidence contract at response.notable.")
            return None

        corrected = ScriptedReasoner(_default_responder(2, fail=fail_single_once))
        output = generate_overview(store, corrected, source)
        self.assertEqual([call["kind"] for call in corrected.calls],
                         ["structured_overview", "structured_overview_retry"])
        self.assertIn("Correct the JSON contract failure", corrected.calls[1]["prompt"])
        self.assertEqual(output["observation_count"], 2)

        store2 = Store(self.root / "invalid-split.sqlite3")
        source2 = _source(store2, count=2)
        state2 = {"single": 0}

        def fail_single_always(reasoner, call):
            if call["kind"].startswith("structured_overview"):
                state2["single"] += 1
                raise InvalidModelOutput("Model returned an unreadable structured result.")
            return None

        split = ScriptedReasoner(_default_responder(2, fail=fail_single_always))
        output2 = generate_overview(store2, split, source2)
        self.assertEqual(state2["single"], 2)
        self.assertEqual([call["kind"] for call in split.calls],
                         ["structured_overview", "structured_overview_retry",
                          "overview_batch", "overview_batch", "overview_final"])
        self.assertEqual(output2["observation_count"], 2)

    def test_reduction_levels_cover_long_recording_without_dropping_observations(self):
        store = Store(self.root / "long.sqlite3")
        source = _source(store, count=96)
        reasoner = ScriptedReasoner(_default_responder(96))
        with (patch("backend.overview.FINAL_MAX_UNITS", 1),
              patch("backend.overview.REDUCTION_GROUP_ITEMS", 2)):
            output = generate_overview(store, reasoner, source)
        batch_calls = [call for call in reasoner.calls if call["kind"] == "overview_batch"]
        reduction_calls = [call for call in reasoner.calls if call["kind"] == "overview_reduction"]
        final_calls = [call for call in reasoner.calls if call["kind"] == "overview_final"]
        self.assertEqual(len(batch_calls), 4)
        self.assertEqual(len(reduction_calls), 3)
        self.assertEqual(len(final_calls), 1)
        self.assertEqual(output["observation_count"], 96)
        self.assertEqual(output["chapters"][0]["start"], 0)
        self.assertEqual(output["chapters"][-1]["end"], source["duration"])
        self.assertTrue(all(chapter["observations"] for chapter in output["chapters"]))
        self.assertEqual(_count_observations(store), 96)

    def test_provider_permission_revocation_stops_before_transport_and_resumes(self):
        store = Store(self.root / "revoked.sqlite3")
        source = _source(store, count=40)
        settings = _settings(store.path)
        store.set_workspace_cloud_consent(settings, ["context", "frames", "transcripts"])
        requests = []
        revoked = {"done": False}

        def handler(request):
            body = json.loads(request.content)
            prompt = body["messages"][-1]["content"][0]["text"]
            requests.append(prompt)
            match = re.search(r"Summarize observations (\d+)-(\d+)", prompt)
            if match:
                content = _digest(int(match.group(1)), int(match.group(2)))
            else:
                content = _final(40)
            if not revoked["done"]:
                revoked["done"] = True
                store.set_workspace_cloud_consent(settings, [])
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}})

        reasoner = Reasoner(settings, store)
        reasoner._client.close()
        reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(reasoner.close)
        with self.assertRaises(ConfigurationError):
            generate_overview(store, reasoner, source)
        self.assertEqual(len(requests), 1)
        checkpoint = store.overview_checkpoint(source["id"], source["context_version"])
        self.assertIsNotNone(checkpoint)
        self.assertEqual(checkpoint["units"]["L0:1-24"]["status"], "complete")

        store.set_workspace_cloud_consent(settings, ["context", "frames", "transcripts"])
        output = generate_overview(store, reasoner, source)
        self.assertEqual(output["observation_count"], 40)
        self.assertEqual(len(requests), 3)
        self.assertNotIn("Summarize observations 1-24", requests[1:][0])
        self.assertIsNone(store.overview_checkpoint(source["id"], source["context_version"]))

    def test_structured_generation_telemetry_separates_http_and_validation_outcomes(self):
        store = Store(self.root / "telemetry.sqlite3")
        settings = _settings(store.path)
        schema = object_schema(dict(answer=short_text(20)))

        def respond(request):
            choice = json.loads(request.content)
            marker = choice["messages"][-1]["content"][0]["text"].split(":")[-1].strip()
            if marker == "valid":
                return httpx.Response(200, json={
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"ok"}'}}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 4}})
            if marker == "truncated":
                return httpx.Response(200, json={
                    "choices": [{"finish_reason": "length", "message": {"content": '{"answer":"cut'}}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 20}})
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": '{"answer":3}'}}],
                "usage": {"prompt_tokens": 16, "completion_tokens": 5}})

        reasoner = Reasoner(settings, store)
        reasoner._client.close()
        reasoner._client = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(reasoner.close)
        with patch.object(reasoner, "authorize"):
            self.assertEqual(reasoner.infer({"id": "s"}, "mode: valid", schema), {"answer": "ok"})
            with self.assertRaises(StructuredOutputLimit):
                reasoner.infer({"id": "s"}, "mode: truncated", schema)
            with self.assertRaises(InvalidModelOutput):
                reasoner.infer({"id": "s"}, "mode: invalid", schema)
        with store.connect() as db:
            rows = [dict(row) for row in db.execute(
                "SELECT status, day, input_tokens, output_tokens FROM provider_request ORDER BY id")]
            totals = usage(db, rows[0]["day"])
        self.assertEqual([row["status"] for row in rows], ["ok", "truncated", "invalid"])
        self.assertEqual(rows[1]["output_tokens"], 20)
        self.assertEqual(totals["attempts"], 3)
        self.assertEqual(totals["successes"], 1)
        self.assertEqual(totals["failures"], 2)
        self.assertEqual(totals["http_successes"], 3)
        self.assertEqual(totals["truncated_responses"], 1)
        self.assertEqual(totals["invalid_responses"], 1)

    def test_validation_failure_marks_provider_request_invalid(self):
        store = Store(self.root / "telemetry-evidence.sqlite3")
        source = _source(store, count=2)
        settings = _settings(store.path)
        store.set_workspace_cloud_consent(settings, ["context", "frames", "transcripts"])
        responses = {"count": 0}

        def handler(request):
            responses["count"] += 1
            # First response is schema-valid but cites an observation outside its chapter.
            final = _final(2)
            if responses["count"] == 1:
                final["chapters"][0]["highlights"] = [2]
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(final)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40}})

        reasoner = Reasoner(settings, store)
        reasoner._client.close()
        reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(reasoner.close)
        output = generate_overview(store, reasoner, source)
        self.assertEqual(output["observation_count"], 2)
        self.assertEqual(responses["count"], 2)
        with store.connect() as db:
            statuses = [row["status"] for row in db.execute("SELECT status FROM provider_request ORDER BY id")]
        self.assertEqual(statuses, ["invalid", "ok"])

    def test_restart_recovery_reuses_checkpoint_without_repeating_semantic_observations(self):
        database = self.root / "restart.sqlite3"
        store = Store(database)
        source = _source(store, count=40, audio_status="silent")
        with store.connect() as db:
            db.execute("""INSERT INTO ingestion_job(source,state,stages,reasoning,enhanced,updated)
                          VALUES (?,'running','{}',0,1,?)""", (source["id"], time()))
        failing = ScriptedReasoner(_default_responder(40, fail=lambda reasoner, call: (
            (_ for _ in ()).throw(TemporaryProviderError("Could not connect to the DeepSeek API."))
            if call["kind"] == "overview_batch" and _batch_range(call["prompt"]) == (25, 40) else None)))
        with self.assertRaises(TemporaryProviderError):
            generate_overview(store, failing, source)
        self.assertIsNotNone(store.overview_checkpoint(source["id"], source["context_version"]))

        settings = _settings(database)
        resumed = ScriptedReasoner(_default_responder(40))
        engine = Engine(settings, encoder=SimpleNamespace(identity="fixture"), reasoner=resumed)
        self.addCleanup(engine.close)
        engine.ingestion.worker = SimpleNamespace(ident=None)
        # A process restart must requeue an interrupted running job before resuming it.
        with patch("backend.ingestion.asdict", return_value={}):
            engine.ingestion.worker = SimpleNamespace(ident=None, start=lambda: None, join=lambda: None)
            engine.ingestion.start(recover=True)
        with engine.store.connect() as db:
            job = dict(db.execute("SELECT state,active_since FROM ingestion_job WHERE source=?",
                                  (source["id"],)).fetchone())
        self.assertEqual((job["state"], job["active_since"]), ("queued", None))
        with engine.store.connect() as db:
            db.execute("UPDATE ingestion_job SET state='running' WHERE source=?", (source["id"],))
        current = engine.store.source(source["id"])
        result = engine.ingestion.run_visual_reasoning(
            current, SimpleNamespace(done=lambda: True), SimpleNamespace(done=lambda: True))
        self.assertEqual(result, "complete")
        self.assertEqual([call["kind"] for call in resumed.calls], ["overview_batch", "overview_final"])
        self.assertEqual(_batch_range(resumed.calls[0]["prompt"]), (25, 40))
        self.assertEqual(_count_observations(engine.store), 40)
        saved = engine.store.overview(source["id"], source["context_version"])
        self.assertEqual(saved["observation_count"], 40)
        self.assertIsNone(engine.store.overview_checkpoint(source["id"], source["context_version"]))
        self.assertNotIn("observation", [call["kind"] for call in resumed.calls])

    def test_bounded_scheduled_retry_exhaustion_exposes_manual_retry_error(self):
        database = self.root / "exhaustion.sqlite3"
        store = Store(database)
        source = _source(store, count=2, audio_status="silent")
        with store.connect() as db:
            db.execute("""INSERT INTO ingestion_job(source,state,stages,reasoning,enhanced,updated)
                          VALUES (?,'running','{}',0,1,?)""", (source["id"], time()))
        settings = _settings(database)
        reasoner = ScriptedReasoner(_default_responder(2, fail=lambda r, call: (
            (_ for _ in ()).throw(StructuredOutputLimit("Model output reached the structured response token limit.")))))
        engine = Engine(settings, encoder=SimpleNamespace(identity="fixture"), reasoner=reasoner)
        self.addCleanup(engine.close)
        engine.ingestion.worker = SimpleNamespace(ident=None)
        source_obj = engine.store.source(source["id"])
        visual = audio = SimpleNamespace(done=lambda: True)
        for attempt in range(3):
            with engine.store.connect() as db:
                db.execute("UPDATE ingestion_job SET state='running',retry_at=NULL WHERE source=?", (source["id"],))
            with self.assertRaises(TemporaryProviderError) as failure:
                engine.ingestion.run_visual_reasoning(source_obj, visual, audio)
            engine.ingestion.finish(source["id"], "retry_pending", str(failure.exception), 5)
            with engine.store.connect() as db:
                state = db.execute("SELECT state,retries,error,retry_at FROM ingestion_job WHERE source=?",
                                   (source["id"],)).fetchone()
            if attempt < 2:
                self.assertEqual(state["state"], "retry_pending")
                self.assertEqual(state["retries"], attempt + 1)
                self.assertIsNotNone(state["retry_at"])
            else:
                self.assertEqual(state["state"], "error")
                self.assertIn("Automatic retries exhausted", state["error"])
        stages = engine.ingestion.state(source["id"])["stages"]
        self.assertEqual(stages["overview"]["state"], "error")
        self.assertIn("Automatic retries exhausted", stages["overview"]["reason"])
        self.assertIsNotNone(engine.store.overview_checkpoint(source["id"], source["context_version"]))
        self.assertIsNone(engine.store.overview(source["id"], source["context_version"]))

    def test_fusion_episode_truncation_gets_compact_retry(self):
        observations = [dict(id="v1", start=0, end=OBSERVATION_SECONDS * US,
                             body=dict(environment="room", visible_entities=[], activities=[],
                                       state_changes=[], progression="", uncertainty="", evidence=[]))]
        speech = [dict(id="a1", start=0, end=5 * US, track=1, text="hello world")]

        def respond(reasoner, call):
            if call["kind"] == "multimodal_episode":
                raise StructuredOutputLimit("Model output reached the structured response token limit.")
            self.assertEqual(call["kind"], "multimodal_episode_retry")
            self.assertEqual(call["limit"], 2600)
            self.assertIn("previous response was truncated", call["prompt"])
            return dict(title="Episode", activity={"text": "A room is visible.", "refs": ["V1"]},
                        discussion={"text": "Someone speaks.", "refs": ["A1"]},
                        objectives=[], reactions=[], events=[], outcomes=[], uncertainty="")

        reasoner = ScriptedReasoner(respond)
        result = enrich_episode(reasoner, {"id": "source-1"}, observations, speech)
        self.assertEqual(result["title"], "Episode")
        self.assertEqual([call["limit"] for call in reasoner.calls], [1400, 2600])

    def test_downstream_fusion_consumes_generated_overview(self):
        store = Store(self.root / "fusion.sqlite3")
        source = _source(store, count=6, audio_status="complete")
        with store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       ("speech-1", source["id"], 1, 0, source["duration"], "The square changes color.", "{}"))
        generated = generate_overview(store, ScriptedReasoner(_default_responder(6)), source)
        self.assertTrue(generated["chapters"])
        settings = Settings(database=store.path, provider="llama.cpp", cloud_enabled=False,
                            auto_index=False, ingest_reasoning=False, timeout=2)
        reasoner = OfflineReasoner(settings, store, [])
        self.addCleanup(reasoner.close)
        result = build_multimodal(store, reasoner, store.source(source["id"]), lambda: False)
        self.assertTrue(result["complete"])
        self.assertTrue(result["episodes"])
        self.assertTrue(result["overview"])
        self.assertEqual(result["failures"], [])
        saved = store.overview(source["id"], source["context_version"])
        self.assertEqual(saved["observation_count"], 6)
        self.assertEqual(saved["chapters"][-1]["end"], source["duration"])


if __name__ == "__main__":
    unittest.main()
