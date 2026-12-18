from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from backend import provider_budget, setup_profile
from backend.config import (DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ConfigurationError, Settings,
                            US, encode)
from backend.conversational import context_omission_notice
from backend.heavy_synthesis import (build_recording_digest, deterministic_rows, rows_from_sub_synthesis,
                                     sub_synthesis_prompt)
from backend.provider_usage import reconcile, reserve
from backend.reasoner import (InvalidModelOutput, Reasoner, SETUP_PALETTE, SETUP_POSITIONS, choice, object_schema)
from backend.store import Store, add_text

DATA_ROOT.mkdir(parents=True, exist_ok=True)


def openai_settings(path, **changes):
    values = dict(database=path, provider="openai-compatible", cloud_enabled=True,
                  reasoner_url="https://fixture.example/v1", reasoner_model="fixture-model",
                  reasoner_version="structured-vision-v1", api_key="fixture-key",
                  auto_index=False, ingest_reasoning=False, timeout=5)
    values.update(changes)
    return Settings(**values)


def probe_answer(data):
    url = data["messages"][-1]["content"][1]["image_url"]["url"]
    with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as image:
        pixels = [image.getpixel((x, y)) for y in (64, 192) for x in (64, 192)]
    answer = {position: min(SETUP_PALETTE, key=lambda color: sum(
        (a - b) ** 2 for a, b in zip(pixel, SETUP_PALETTE[color])))
        for position, pixel in zip(SETUP_POSITIONS, pixels)}
    answer["code"] = "AYF-17"
    return answer


class ProviderProfileAndPayloadTests(unittest.TestCase):
    def test_deepseek_fixed_profile_and_openai_defaults(self):
        deepseek = SimpleNamespace(provider="deepseek", reasoner_model=DEEPSEEK_MODEL, reasoner_url=DEEPSEEK_URL)
        fixed = setup_profile.resolved_profile({}, deepseek)
        self.assertEqual(fixed["capabilities"], {
            "structured_output": "json_object", "vision": True, "output_token_parameter": "max_tokens",
            "temperature": True, "reasoning_fields": ["thinking"]})
        self.assertEqual(fixed["limits"]["context_window"], 131072)
        self.assertEqual(fixed["limits"]["max_output_tokens"], 8192)
        self.assertEqual(fixed["limits"]["prices_per_million"],
                         {"input": 0.30, "cached_input": 0.006, "output": 1.20})
        openai = SimpleNamespace(provider="openai-compatible", reasoner_model="fixture-model",
                                 reasoner_url="https://fixture.example/v1")
        defaults = setup_profile.resolved_profile({}, openai)
        self.assertEqual(defaults["capabilities"], setup_profile.DEFAULT_CAPABILITIES)
        self.assertEqual(defaults["limits"], setup_profile.DEFAULT_LIMITS)

    def test_profile_advanced_limits_and_stored_capabilities(self):
        body = SimpleNamespace(context_window=32768, max_output_tokens=2048,
                               prices_per_million={"input": 0.5, "cached_input": 0.1, "output": 1.5},
                               prices=None, limits=None)
        limits = setup_profile.apply_advanced_limits(setup_profile.normalized_limits(None), body)
        self.assertEqual(limits["context_window"], 32768)
        self.assertEqual(limits["max_output_tokens"], 2048)
        self.assertEqual(limits["prices_per_million"], {"input": 0.5, "cached_input": 0.1, "output": 1.5})
        nested = SimpleNamespace(context_window=None, max_output_tokens=None, prices_per_million=None, prices=None,
                                 limits={"context_window": 16384, "max_output_tokens": 1024,
                                         "prices_per_million": {"output": 2.0}})
        limits = setup_profile.apply_advanced_limits(setup_profile.normalized_limits(None), nested)
        self.assertEqual((limits["context_window"], limits["max_output_tokens"]), (16384, 1024))
        self.assertEqual(limits["prices_per_million"]["output"], 2.0)
        with self.assertRaises(ConfigurationError):
            setup_profile.apply_advanced_limits(
                setup_profile.normalized_limits(None),
                SimpleNamespace(context_window=100, max_output_tokens=None, prices_per_million=None, prices=None,
                                limits=None))
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            store = Store(Path(directory) / "profile.sqlite3")
            profile = {"source": "managed", "provider": "openai-compatible",
                       "endpoint": "https://fixture.example/v1", "model": "fixture-model",
                       "capabilities": {"structured_output": "json_schema"}}
            with store.connect() as db:
                db.execute("INSERT INTO application_setup(slot,provider_profile) VALUES (1,?)", (encode(profile),))
            setup_profile.store_capabilities(store, {
                "structured_output": "json_object", "vision": True,
                "output_token_parameter": "max_completion_tokens", "temperature": False,
                "reasoning_fields": ["thinking", "bogus"]})
            stored = setup_profile.profile_metadata(setup_profile.read(store))
            self.assertEqual(stored["capabilities"], {
                "structured_output": "json_object", "vision": True,
                "output_token_parameter": "max_completion_tokens", "temperature": False,
                "reasoning_fields": ["thinking"]})

    def test_openai_strict_payload_adaptation(self):
        reasoner = object.__new__(Reasoner)
        reasoner.settings = openai_settings(Path("unused"))
        reasoner.store = None
        schema = object_schema({"ok": choice([True, False], kind="boolean")})
        data = {"model": "fixture-model", "max_tokens": 9000, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "fixture", "strict": True, "schema": schema}},
                "messages": [{"role": "user", "content": "Return JSON."}]}
        capabilities = {"structured_output": "json_schema", "vision": True,
                        "output_token_parameter": "max_completion_tokens", "temperature": False,
                        "reasoning_fields": ["thinking", "reasoning_effort"]}
        reasoner._apply_compatible_payload(data, capabilities, {"max_output_tokens": 2048})
        self.assertEqual(data["response_format"]["type"], "json_schema")
        self.assertNotIn("max_tokens", data)
        self.assertEqual(data["max_completion_tokens"], 2048)
        self.assertNotIn("temperature", data)
        self.assertEqual(data["thinking"], {"type": "disabled"})
        self.assertEqual(data["reasoning_effort"], "none")

    def test_openai_json_object_and_unsupported_payload_adaptation(self):
        reasoner = object.__new__(Reasoner)
        reasoner.settings = openai_settings(Path("unused"))
        reasoner.store = None
        schema = object_schema({"ok": choice([True, False], kind="boolean")})
        data = {"model": "fixture-model", "max_tokens": 400, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "fixture", "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": "Existing system."},
                             {"role": "user", "content": "Return JSON."}]}
        capabilities = {"structured_output": "json_object", "vision": True,
                        "output_token_parameter": "max_tokens", "temperature": True, "reasoning_fields": []}
        reasoner._apply_compatible_payload(data, capabilities, {"max_output_tokens": 4096})
        self.assertEqual(data["response_format"], {"type": "json_object"})
        self.assertEqual(data["max_tokens"], 400)
        self.assertEqual(data["temperature"], 0)
        self.assertNotIn("max_completion_tokens", data)
        system = data["messages"][0]["content"]
        self.assertIn("Existing system.", system)
        self.assertIn("JSON schema: ", system)
        self.assertIn("Example JSON shape", system)
        unsupported = {"structured_output": "unsupported", "vision": True,
                       "output_token_parameter": "max_tokens", "temperature": True, "reasoning_fields": []}
        with self.assertRaises(ConfigurationError):
            reasoner._apply_compatible_payload(
                {"messages": [{"role": "user", "content": "x"}], "max_tokens": 10,
                 "response_format": {"type": "json_object"}}, unsupported, {})

    def test_deepseek_payload_is_byte_identical(self):
        reasoner = object.__new__(Reasoner)
        reasoner.settings = SimpleNamespace(provider="deepseek")
        schema = object_schema({"ok": choice([True, False], kind="boolean")})
        data = {"model": DEEPSEEK_MODEL, "max_tokens": 120, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "fixture", "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": "Existing."},
                             {"role": "user", "content": "Return JSON."}]}
        reasoner._prepare_payload(data)
        self.assertEqual(data["response_format"], {"type": "json_object"})
        self.assertEqual(data["max_tokens"], 120)
        self.assertEqual(data["temperature"], 0)
        self.assertEqual(data["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", data)
        self.assertEqual(data["messages"][0]["role"], "system")
        self.assertTrue(data["messages"][0]["content"].startswith("Existing.\nReturn one JSON object"))
        self.assertIn("JSON schema: ", data["messages"][0]["content"])
        self.assertEqual(data["messages"][1], {"role": "user", "content": "Return JSON."})

    def test_probe_adapts_schema_tokens_temperature_and_records_capabilities(self):
        requests = []

        def handler(request):
            data = json.loads(request.content)
            requests.append(data)
            if data.get("response_format", {}).get("type") == "json_schema":
                return httpx.Response(400, json={"error": {"message": "response_format json_schema unsupported"}})
            if "max_completion_tokens" not in data:
                return httpx.Response(400, json={"error": {"message": "Unsupported parameter max_tokens; use max_completion_tokens"}})
            if "temperature" in data:
                return httpx.Response(400, json={"error": {"message": "temperature is not supported with this model"}})
            answer = probe_answer(data)
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                           "message": {"content": encode(answer)}}]})

        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER": ""}):
            settings = openai_settings(Path(directory) / "probe.sqlite3")
            store = Store(settings.database)
            reasoner = Reasoner(settings, store)
            self.addCleanup(reasoner.close)
            reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
            result = reasoner.setup_probe(True)
            self.assertTrue(result["compatible"])
            self.assertEqual(result["capabilities"], {
                "structured_output": "json_object", "vision": True,
                "output_token_parameter": "max_completion_tokens", "temperature": False,
                "reasoning_fields": []})
            self.assertEqual(len(requests), 4)
            final = requests[-1]
            self.assertEqual(final["response_format"], {"type": "json_object"})
            self.assertIn("max_completion_tokens", final)
            self.assertNotIn("max_tokens", final)
            self.assertNotIn("temperature", final)
            self.assertIn("JSON schema: ", final["messages"][0]["content"])
            with store.connect() as db:
                rows = list(db.execute("SELECT status, frames FROM provider_request ORDER BY id"))
            self.assertEqual([row["status"] for row in rows], ["failed", "failed", "failed", "ok"])
            self.assertTrue(all(row["frames"] == 1 for row in rows))

    def test_probe_capability_detection_for_reasoning_fields_and_vision(self):
        reasoner = object.__new__(Reasoner)
        caps = {"structured_output": "json_schema", "vision": True, "output_token_parameter": "max_tokens",
                "temperature": True, "reasoning_fields": ["thinking", "reasoning_effort"]}
        adapted, changed = reasoner._adapt_probe_capabilities(
            caps, "unsupported parameter reasoning_effort for this model")
        self.assertTrue(changed)
        self.assertEqual(adapted["reasoning_fields"], ["thinking"])
        adapted, changed = reasoner._adapt_probe_capabilities(
            {"structured_output": "json_object", "vision": True, "output_token_parameter": "max_tokens",
             "temperature": True, "reasoning_fields": []},
            "supported parameters include reasoning_effort and thinking")
        self.assertTrue(changed)
        self.assertEqual(adapted["reasoning_fields"], ["reasoning_effort", "thinking"])
        with self.assertRaisesRegex(ConfigurationError, "inline image"):
            reasoner._adapt_probe_capabilities(caps, "image_url is not supported for this model")

    def test_probe_rejects_vision_unsupported_and_structured_unsupported(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER": ""}):
            settings = openai_settings(Path(directory) / "probe-no-vision.sqlite3")
            store = Store(settings.database)
            reasoner = Reasoner(settings, store)
            self.addCleanup(reasoner.close)
            reasoner._client = httpx.Client(transport=httpx.MockTransport(
                lambda request: httpx.Response(400, json={"error": {"message": "image_url is not supported"}})))
            with self.assertRaisesRegex(ConfigurationError, "inline image"):
                reasoner.setup_probe(True)
            calls = []

            def no_schema(request):
                calls.append(json.loads(request.content))
                return httpx.Response(400, json={"error": {"message": "response_format is not supported"}})

            reasoner._client = httpx.Client(transport=httpx.MockTransport(no_schema))
            with self.assertRaisesRegex(ConfigurationError, "does not support structured JSON"):
                reasoner.setup_probe(True)
            self.assertEqual({call["response_format"]["type"] for call in calls}, {"json_schema", "json_object"})

    def test_repair_retry_is_bounded_and_recorded_in_ledger(self):
        responses = [
            httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                    "message": {"content": "{broken"}}],
                                      "usage": {"prompt_tokens": 50, "completion_tokens": 4}}),
            httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                    "message": {"content": "{\"ok\": true}"}}],
                                      "usage": {"prompt_tokens": 60, "completion_tokens": 5}}),
        ]
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return responses[len(requests) - 1]

        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER": ""}):
            settings = openai_settings(Path(directory) / "repair.sqlite3")
            store = Store(settings.database)
            path = Path(directory) / "repair.mp4"
            path.write_bytes(b"fixture")
            with store.connect() as db:
                db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                    video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                    VALUES ('fixture-source',?,?,?,?,0,1000,'[]',0,'fixture','synthetic-clip',
                            'complete','complete','ctx','silent')""",
                           (str(path), "fingerprint", 7, path.stat().st_mtime_ns))
            store.set_workspace_cloud_consent(settings, {"context"})
            reasoner = Reasoner(settings, store)
            self.addCleanup(reasoner.close)
            reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
            schema = object_schema({"ok": choice([True, False], kind="boolean")})
            result = reasoner.infer(store.source("fixture-source"), "Return JSON.", schema, kind="context")
            self.assertEqual(result, {"ok": True})
            self.assertEqual(len(requests), 2)
            self.assertIn("previous response", requests[1]["messages"][-1]["content"])
            with store.connect() as db:
                rows = [dict(row) for row in db.execute(
                    "SELECT status,request_bytes,latency_ms FROM provider_request ORDER BY id")]
            self.assertEqual([row["status"] for row in rows], ["invalid", "ok"])
            self.assertTrue(all(row["request_bytes"] > 0 and row["latency_ms"] >= 0 for row in rows))

    def test_repair_retry_stops_after_one_invalid_response(self):
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                           "message": {"content": "{broken"}}],
                                              "usage": {"prompt_tokens": 50, "completion_tokens": 4}})

        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER": ""}):
            settings = openai_settings(Path(directory) / "repair-fail.sqlite3")
            store = Store(settings.database)
            path = Path(directory) / "repair-fail.mp4"
            path.write_bytes(b"fixture")
            with store.connect() as db:
                db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                    video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                    VALUES ('fixture-source',?,?,?,?,0,1000,'[]',0,'fixture','synthetic-clip',
                            'complete','complete','ctx','silent')""",
                           (str(path), "fingerprint", 7, path.stat().st_mtime_ns))
            store.set_workspace_cloud_consent(settings, {"context"})
            reasoner = Reasoner(settings, store)
            self.addCleanup(reasoner.close)
            reasoner._client = httpx.Client(transport=httpx.MockTransport(handler))
            schema = object_schema({"ok": choice([True, False], kind="boolean")})
            with self.assertRaises(InvalidModelOutput):
                reasoner.infer(store.source("fixture-source"), "Return JSON.", schema, kind="context")
            self.assertEqual(len(calls), 2)
            with store.connect() as db:
                statuses = [row["status"] for row in db.execute("SELECT status FROM provider_request ORDER BY id")]
            self.assertEqual(statuses, ["invalid", "invalid"])


class TokenBudgetAndStageTests(unittest.TestCase):
    def test_ratio_calibration_and_effective_context_budget(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            settings = Settings(database=Path(directory) / "budget.sqlite3", provider="deepseek",
                                reasoner_model=DEEPSEEK_MODEL, reasoner_url=DEEPSEEK_URL,
                                reasoner_version=DEEPSEEK_VERSION, api_key="fixture", cloud_enabled=True, timeout=5)
            store = Store(settings.database)
            default = provider_budget.tokens_per_byte(store, "deepseek", DEEPSEEK_MODEL)
            self.assertFalse(default["calibrated"])
            self.assertEqual(default["ratio"], provider_budget.DEFAULT_TOKENS_PER_BYTE)
            with store.connect() as db:
                for request_bytes, input_tokens in ((1000, 300), (1000, 400), (1000, 380), (1000, 300)):
                    db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,status,
                        input_tokens,output_tokens,request_bytes)
                        VALUES ('2026-12-18','deepseek',?,100,0,'ok',?,10,?)""",
                               (DEEPSEEK_MODEL, input_tokens, request_bytes))
            calibrated = provider_budget.tokens_per_byte(store, "deepseek", DEEPSEEK_MODEL)
            self.assertTrue(calibrated["calibrated"])
            self.assertAlmostEqual(calibrated["ratio"], 0.34, places=6)
            self.assertEqual(calibrated["samples"], 4)
            with store.connect() as db:
                db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,status,
                    input_tokens,output_tokens,request_bytes)
                    VALUES ('2026-12-18','deepseek',?,100,1,'ok',9000,10,100)""", (DEEPSEEK_MODEL,))
            self.assertEqual(provider_budget.tokens_per_byte(store, "deepseek", DEEPSEEK_MODEL)["samples"], 4)
            profile = {"limits": {"context_window": 4096, "max_output_tokens": 1024,
                                  "prices_per_million": {"input": None, "cached_input": None, "output": None}}}
            budget = provider_budget.context_budget(store, settings, profile)
            self.assertEqual(budget["token_budget"], 4096 - 1024 - 409)
            self.assertEqual(budget["effective_bytes"], min(135_000, int((4096 - 1024 - 409) / 0.34)))
            self.assertEqual(budget["limited_by"], "token_budget")
            self.assertAlmostEqual(budget["tokens_per_byte"], 0.34, places=6)

    def test_reserve_and_reconcile_store_request_bytes_and_latency(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            settings = Settings(database=Path(directory) / "ledger.sqlite3", provider="deepseek",
                                reasoner_model=DEEPSEEK_MODEL, reasoner_url=DEEPSEEK_URL,
                                reasoner_version=DEEPSEEK_VERSION, api_key="fixture", cloud_enabled=True, timeout=5)
            store = Store(settings.database)
            data = {"model": DEEPSEEK_MODEL, "max_tokens": 32,
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 500},
                                                              {"type": "image_url",
                                                               "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}]}
            identifier = reserve(store, settings, data)
            response = SimpleNamespace(is_success=True, json=lambda: {
                "usage": {"prompt_tokens": 120, "completion_tokens": 10}}, text="")
            reconcile(store, identifier, response, elapsed_ms=345.678)
            with store.connect() as db:
                row = dict(db.execute("SELECT * FROM provider_request WHERE id=?", (identifier,)).fetchone())
            expected = len(json.dumps(data, ensure_ascii=False).encode()) - len(data["messages"][0]["content"][1]["image_url"]["url"])
            self.assertEqual(row["request_bytes"], expected)
            self.assertEqual(row["latency_ms"], 345.678)
            self.assertEqual(row["input_tokens"], 120)
            self.assertEqual(row["status"], "ok")

    def test_stage_budgets_use_ledger_p95_and_hard_cap(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            settings = openai_settings(Path(directory) / "stages.sqlite3")
            store = Store(settings.database)
            default = provider_budget.stage_budgets(store, settings, "heavy_synthesis", 32)
            self.assertEqual(default["p95_source"], "route_default")
            self.assertLessEqual(default["planning_seconds"] + default["synthesis_seconds"]
                                 + default["review_seconds"], 32.0 + 1e-6)
            with store.connect() as db:
                for latency in (1000, 2000, 3000, 4000, 5000):
                    db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,status,latency_ms)
                        VALUES ('2026-12-18','openai-compatible','fixture-model',100,0,'ok',?)""", (latency,))
            measured = provider_budget.ledger_p95_seconds(store, "openai-compatible", "fixture-model")
            self.assertEqual(measured, 5.0)
            stages = provider_budget.stage_budgets(store, settings, "heavy_synthesis", 100)
            self.assertEqual(stages["p95_source"], "ledger")
            self.assertEqual(stages["measured_p95_seconds"], 5.0)
            self.assertEqual(stages["total_seconds"], 60.0)
            self.assertEqual(stages["hard_cap_seconds"], 60.0)
            self.assertLessEqual(stages["planning_seconds"] + stages["synthesis_seconds"]
                                 + stages["review_seconds"], 60.0 + 1e-6)

    def test_stage_budgets_reallocate_unused_planning_to_answer(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            settings = openai_settings(Path(directory) / "stages-unused-planning.sqlite3")
            store = Store(settings.database)
            planned = provider_budget.stage_budgets(store, settings, "broad_progression", 32)
            without_planning = provider_budget.stage_budgets(
                store, settings, "broad_progression", 32, planning_used=False)
            self.assertEqual(without_planning["planning_seconds"], 0.0)
            self.assertFalse(without_planning["planning_used"])
            self.assertAlmostEqual(
                without_planning["unused_planning_seconds"], planned["planning_seconds"], places=3)
            self.assertAlmostEqual(
                without_planning["review_seconds"], planned["review_seconds"], places=3)
            self.assertAlmostEqual(without_planning["review_seconds"], 6.4, places=3)
            self.assertAlmostEqual(without_planning["synthesis_seconds"], 25.6, places=3)
            self.assertAlmostEqual(
                without_planning["synthesis_seconds"],
                planned["synthesis_seconds"] + planned["planning_seconds"], places=3)
            self.assertAlmostEqual(
                without_planning["planning_seconds"] + without_planning["synthesis_seconds"]
                + without_planning["review_seconds"], 32.0, places=3)

    def test_compaction_notice_discloses_omitted_evidence(self):
        notice = context_omission_notice({"omitted_rows": 4, "omitted_episodes": 2,
                                          "available_relationships": 3, "included_relationships": 1,
                                          "summaries_shortened": True})
        self.assertIn("4 evidence rows omitted", notice)
        self.assertIn("2 episodes omitted", notice)
        self.assertIn("2 relationships omitted", notice)
        self.assertIn("overviews shortened", notice)
        self.assertEqual(context_omission_notice({"omitted_rows": 0}), "")


class HeavySynthesisUnitTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(dir=DATA_ROOT, prefix="heavy-unit-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.settings = Settings(database=self.root / "heavy.sqlite3", provider="deepseek",
                                 reasoner_model=DEEPSEEK_MODEL, reasoner_url=DEEPSEEK_URL,
                                 reasoner_version=DEEPSEEK_VERSION, api_key="fixture",
                                 auto_index=False, ingest_reasoning=False, timeout=5)
        self.store = Store(self.settings.database)
        for sid in ("one", "two"):
            path = self.root / (sid + ".mp4")
            path.write_bytes(b"fixture")
            with self.store.connect() as db:
                db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                    video_stream,visual_version,encoder,status,context_status,context_version,audio_status)
                    VALUES (?,?,?,?,?,0,1800000000,'[]',0,'fixture','synthetic-clip',
                            'complete','complete','ctx','silent')""",
                           (sid, str(path), sid + "-fp", 7, path.stat().st_mtime_ns))
                for index, at in enumerate((0, 600, 1200)):
                    obs_id = f"{sid}-obs-{index}"
                    frame_id = f"{sid}-frame-{index}"
                    db.execute("INSERT OR IGNORE INTO image VALUES (?,?,0)", (frame_id, b"fixture"))
                    db.execute("""INSERT OR IGNORE INTO frame(id,source,time,pts,time_base,image,flags)
                                  VALUES (?,?,?,?,'1/1',?,1)""", (frame_id, sid, at * US, at, frame_id))
                    body = dict(environment="", visible_entities=[], activities=[f"{sid} activity {index}"],
                                events=[f"{sid} event {index}"], state_changes=[], progression="",
                                uncertainty="", evidence=[dict(id=frame_id, kind="frame", time=at * US)])
                    db.execute("""INSERT INTO observation(id,source,start,end,body,model,context_key)
                                  VALUES (?,?,?,?,?,'fixture','ctx')""",
                               (obs_id, sid, at * US, (at + 30) * US, encode(body)))
                    add_text(db, "observation", sid, obs_id, at * US, (at + 30) * US,
                             f"{sid} event {index} in the recording")
                refs = [dict(id=f"{sid}-obs-{index}", kind="visual", start=at * US, end=(at + 30) * US)
                        for index, at in enumerate((0, 600, 1200))]
                episode = dict(start=0, end=1230 * US, title=f"{sid} episode",
                               activity=dict(text=f"{sid} activity across the session", references=refs),
                               events=dict(text=f"{sid} events across the session", references=refs),
                               outcomes=dict(text=f"{sid} outcome across the session", references=refs),
                               discussion=dict(text=f"{sid} discussion across the session", references=refs),
                               objectives=dict(text=f"{sid} objective across the session", references=refs),
                               uncertainty="")
                overview = dict(title=f"{sid} overview", overview=f"{sid} overview " + "context " * 120,
                                activities=[f"{sid} activity " + "detail " * 10] * 3,
                                chapters=[dict(title=f"{sid} chapter", description=f"{sid} chapter " + "detail " * 25,
                                               start=at * US, end=(at + 300) * US,
                                               highlights=[dict(id=f"{sid}-hl-{index}", start=at * US,
                                                                end=(at + 30) * US,
                                                                description=f"{sid} highlight {index}",
                                                                evidence=[dict(id=f"{sid}-frame-{index}", kind="frame",
                                                                               time=at * US)])])
                                          for index, at in enumerate((0, 600, 1200))],
                                uncertainties=[f"{sid} uncertainty"])
            self.store.save_multimodal(self.store.source(sid), dict(
                complete=True, overview=overview["overview"], episodes=[episode], uncertainty="",
                questions=[], total=1, pending=0, failures=[]))

    def test_digest_is_bounded_and_uses_overview_and_fused_episodes(self):
        source = self.store.source("one")
        digest = build_recording_digest(self.store, source, True, "event activity", max_bytes=1200)
        self.assertLessEqual(digest["bytes"], 1200)
        self.assertEqual(digest["source_id"], "one")
        self.assertTrue(digest["rows"])
        self.assertTrue(any(row["kind"].startswith("episode_") for row in digest["rows"]))
        self.assertIn("overview", digest["content"])
        self.assertIn("episodes", digest["content"])

    def test_sub_synthesis_prompt_is_bounded_and_remaps_citations(self):
        source = self.store.source("one")
        digest = build_recording_digest(self.store, source, True, "activity", max_bytes=2200)
        prompt, aliases = sub_synthesis_prompt(digest, max_bytes=1800)
        self.assertLessEqual(len(prompt.encode("utf-8")), 1800)
        self.assertTrue(aliases)
        for alias, row in aliases.items():
            self.assertRegex(alias, r"^R\d+$")
            self.assertTrue(row["video_id"])
        first_alias = next(iter(aliases))
        result = {"summary": "Summary of the recording.", "uncertainty": "Limited digest.",
                  "highlights": [{"text": "A highlighted event.", "refs": [first_alias, "R999"]},
                                 {"text": "Unsupported.", "refs": ["R999"]}]}
        rows = rows_from_sub_synthesis(digest, result, aliases)
        self.assertEqual(len(rows), 2)
        summary, highlight = rows
        self.assertEqual(summary["kind"], "heavy_recording_summary")
        self.assertEqual(highlight["kind"], "heavy_synthesis_highlight")
        self.assertEqual(summary["video_id"], "one")
        self.assertTrue(summary["evidence"])
        self.assertTrue(highlight["evidence"])
        original_ids = {ref["id"] for row in aliases.values() for ref in row["evidence"]}
        self.assertTrue({ref["id"] for ref in highlight["evidence"]} <= original_ids)
        self.assertNotIn("R999", json.dumps(rows))

    def test_deterministic_fallback_builds_one_summary_per_recording(self):
        digests = [build_recording_digest(self.store, self.store.source(sid), True, "activity", max_bytes=3000)
                   for sid in ("one", "two")]
        rows = deterministic_rows(digests)
        summaries = [row for row in rows if row["kind"] == "heavy_recording_summary"]
        self.assertEqual({row["video_id"] for row in summaries}, {"one", "two"})
        self.assertTrue(all(row["evidence"] for row in rows))
