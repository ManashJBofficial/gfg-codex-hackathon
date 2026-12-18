"""Local checks for the milestone's external request boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from backend.multimodal import EpisodeContractError, enrich_episode
from backend.overview import generate_overview
from backend.reasoner import InvalidModelOutput, ModelError, StructuredOutputLimit
from scripts import minecraft_series_milestone as milestone


class MilestoneBillingTests(unittest.TestCase):
    def test_spend_and_scope_checks_run_before_transport(self):
        with TemporaryDirectory() as folder, patch.object(milestone, "WORK", Path(folder)):
            meter = milestone.BillingTransport()
            meter.actual.close()
            sent = []
            meter.actual = httpx.MockTransport(lambda request: (
                sent.append(str(request.url)),
                httpx.Response(200, json={"usage": {"prompt_tokens": 100, "completion_tokens": 25}}),
            )[1])
            meter.REQUESTS = 1
            with httpx.Client(transport=meter) as client:
                envelope = {"model": milestone.DEEPSEEK_MODEL, "messages": [{"role":"user","content":"indexed text"}],
                            "max_tokens":100}
                with self.assertRaises(ModelError):
                    client.post("https://example.test/chat/completions", json=envelope)
                with self.assertRaises(ModelError):
                    client.post(milestone.DEEPSEEK_URL+"/chat/completions",json=envelope|{"tools":[{}]})
                self.assertFalse(sent)
                self.assertEqual(client.post(milestone.DEEPSEEK_URL+"/chat/completions",json=envelope).status_code,200)
                with self.assertRaisesRegex(ModelError,"spending cap"):
                    client.post(milestone.DEEPSEEK_URL+"/chat/completions",json=envelope)
                self.assertEqual(len(sent),1)
                self.assertEqual(meter.rows[0]["usage"]["prompt_tokens"],100)

    def test_missing_provider_usage_retains_the_pre_send_reservation(self):
        with TemporaryDirectory() as folder, patch.object(milestone, "WORK", Path(folder)):
            meter = milestone.BillingTransport()
            meter.actual.close()
            meter.actual = httpx.MockTransport(lambda _: httpx.Response(429,json={"error": "rate limited"}))
            request = {"model": milestone.DEEPSEEK_MODEL, "messages": [{"role":"user","content": [
                {"type":"text","text":"indexed text"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,YQ=="}}]}],
                "max_tokens":100}
            with httpx.Client(transport=meter) as client:
                self.assertEqual(client.post(milestone.DEEPSEEK_URL+"/chat/completions",json=request).status_code,429)
            row=meter.rows[0]
            self.assertEqual(row["frames"],1)
            self.assertEqual(row["image_bytes"],1)
            self.assertEqual(row["usage"],{})
            self.assertGreater(row["peak_charge_bound_usd"],0)
            restarted=milestone.BillingTransport()
            try:
                self.assertEqual(restarted.rows,meter.rows)
            finally:
                restarted.close()


class OverviewRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(id="source", duration=2_000_000, context_version="v1")
        body = dict(environment="room", visible_entities=[], activities=[], state_changes=[],
                    progression="visible change", uncertainty="")
        self.store = Mock()
        self.store.observations.return_value = [dict(id="early", start=0, end=1_000_000, body=body),
                                                dict(id="ending", start=1_000_000, end=2_000_000, body=body)]
        self.reasoner = Mock(settings=SimpleNamespace(provider="deepseek", reasoner_model="deepseek-flash"))

    def test_length_failure_switches_to_smaller_batches_and_preserves_ending(self):
        def digest(number):
            return dict(title="Segment", overview="A scene changes", activities=[],
                        chapters=[dict(end_observation=number, title="Scene",
                                       description="A change is visible", activities=[],
                                       highlights=[number], uncertainty="")],
                        notable=[number], uncertainties=[], questions=[])

        valid = dict(title="Overview", overview="A scene changes", activities=[],
                     chapters=[dict(end_observation=2, title="Scene", description="A change is visible",
                                    activities=[], highlights=[2], uncertainty="")],
                     notable=[2], uncertainties=[], questions=[])
        self.reasoner.infer.side_effect = [StructuredOutputLimit(), digest(1), digest(2), valid]
        result = generate_overview(self.store, self.reasoner, self.source)
        calls = self.reasoner.infer.call_args_list
        self.assertEqual([call.kwargs["kind"] for call in calls],
                         ["structured_overview", "overview_batch", "overview_batch", "overview_final"])
        self.assertEqual([call.kwargs["limit"] for call in calls], [4400, 2800, 2800, 4400])
        self.assertEqual([row["id"] for row in result["chapters"][0]["observations"]], ["early", "ending"])
        self.store.save_overview.assert_called_once()

    def test_truncation_and_validation_retries_are_bounded(self):
        from backend.overview import OverviewRecoveryError

        for error, expected in ((StructuredOutputLimit, 2), (InvalidModelOutput, 4)):
            self.reasoner.infer.reset_mock(side_effect=True)
            self.reasoner.infer.side_effect = error
            with self.assertRaises(OverviewRecoveryError):
                generate_overview(self.store, self.reasoner, self.source)
            self.assertEqual(self.reasoner.infer.call_count, expected)
        self.store.save_overview.assert_not_called()


class EpisodePromptTests(unittest.TestCase):
    def test_json_mode_prompt_contains_limits_and_retry_preserves_strict_schema(self):
        reasoner = Mock()
        reasoner.infer.side_effect = InvalidModelOutput("response.discussion.text is too long")
        visual = dict(id="observed", start=0, end=1_000_000,
                      body=dict(environment="room", visible_entities=[], activities=[], state_changes=[],
                                progression="", uncertainty=""))
        speech = dict(id="spoken", start=0, end=1_000_000, track=2, text="Some words")
        with self.assertRaises(EpisodeContractError):
            enrich_episode(reasoner, {"id": "video"}, [visual], [speech])
        first, second = reasoner.infer.call_args_list
        self.assertIn("under 200 characters", first.args[1])
        self.assertIn('"events":5', first.args[1])
        self.assertIn("keep its supporting IDs", second.args[1])
        self.assertEqual(first.args[2], second.args[2])
        claim = second.args[2]["properties"]["discussion"]["properties"]
        self.assertEqual(claim["text"]["maxLength"], 290)
        self.assertEqual(claim["refs"]["items"]["enum"], ["A1"])


if __name__ == "__main__":
    unittest.main()
