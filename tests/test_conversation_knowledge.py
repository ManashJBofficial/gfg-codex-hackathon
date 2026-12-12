"""Bounded coverage and claim-processing fixtures for the compact assistant."""
import json
import unittest

from backend.conversation_knowledge import knowledge_context, playback_segments, recommended_clip, with_phase
from backend.conversational import (format_claims, missing_closing_evidence, normalize_draft, objective_terms,
                                    review_claims)
from backend.reasoner import ModelError


US = 1_000_000


def observation(i, source="documentary", *, subject="river"):
    at = (i * 4 + 1) * US
    return dict(id=f"{source}-{i}", video_id=source, start=at, end=at + 2*US, kind="episode_events",
                answer=f"A field researcher records {subject} sample {i} and seals the sample container.",
                episode=f"Field work {i}", episode_start=at, episode_end=at+2*US,
                evidence=[dict(id=f"{source}-frame-{i}", kind="frame", time=at)])


class CompactKnowledgeTests(unittest.TestCase):
    def test_progression_digest_leaves_playable_evidence_in_its_aliases(self):
        class Store:
            def overview(self, sid, version):
                return {"overview": "Overview " * 150}

        sources = {sid: dict(id=sid, path=sid+".mp4", duration=140*US, context_version="saved", revision=3)
                   for sid in ("north", "south")}
        rows = [observation(1, sid) | {"support_text": "Repeated source excerpt " * 100} for sid in sources]
        _, _, _, full = knowledge_context(Store(), sources, rows, False, "Compare the sessions.", 24_000)
        aliases, packet, navigation, digest = knowledge_context(
            Store(), sources, rows, False, "Compare the sessions.", 24_000, overview_digest=True)
        self.assertLess(digest["bytes"], full["bytes"])
        self.assertTrue(all("excerpt" not in entry for entry in packet.values()))
        self.assertEqual({row["evidence"][0]["id"] for row in aliases.values()},
                         {"north-frame-1", "south-frame-1"})
        self.assertTrue(all(len(row["overview"]) <= 800 for row in navigation["videos"]))

    def test_clip_prioritizes_the_headline_over_secondary_context(self):
        row = dict(video_id="a", start=0, end=110*US, answer="The director met consultants before filming.",
                   support_units=[dict(start=0, end=8*US, text="The scene was filmed on a long lens."),
                                  dict(start=90*US, end=98*US, text="Talking to the consultants was important.")])
        cut = recommended_clip([row], "a", target=row["answer"] + " Filming used a long lens.",
                               headline="Talking to consultants")
        self.assertEqual((cut["start"], cut["end"]), (90*US, 98*US))
        self.assertIsNone(recommended_clip([row], "a", target=row["answer"], headline="Unrelated bicycle"))
    def test_long_reference_lists_reach_review_and_unreviewed_endings_have_saved_evidence(self):
        aliases = {f"E{i+1}": observation(i) | {"phase": "Ending"} for i in range(8)}
        refs = list(aliases)
        later = dict(type="fact", text="The final surveys are recorded and the sample containers sealed.", refs=refs)
        earlier = dict(type="fact", text=aliases["E1"]["answer"], refs=["E1"])
        unknown = dict(later, refs=refs + ["E999"])
        bad_shape = dict(later, refs=refs + [42])
        draft = {"claims": [earlier, later, unknown, bad_shape]}

        def approve(prompt, schema, tokens, kind):
            evidence = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            self.assertEqual(set(evidence), set(refs))
            return {"verdicts": [{"claim": 2, "status": "supported"}]}

        claims, diagnostics, _ = review_claims(draft, aliases, {}, approve, 0, None)
        self.assertEqual(claims[1]["refs"], refs)
        self.assertEqual([row["reason"] for row in diagnostics], ["invalid_evidence_id", "invalid_reference_shape"])
        formatted = format_claims(claims, aliases, story=True)
        self.assertIn("## Ending", formatted)
        self.assertIn(earlier["text"] + " [1] " + later["text"], formatted)
        self.assertIn("[1, 2, 3, 4, 5, 6, 7, 8]", formatted)
        self.assertEqual(missing_closing_evidence(list(aliases.values()), list(aliases.values())), [])
        claims, diagnostics, _ = review_claims(draft, aliases, {}, lambda *_: {"verdicts": []}, 0, None)
        self.assertEqual(claims, [earlier])
        self.assertEqual(diagnostics[0]["reason"], "review_missing")
        self.assertEqual(missing_closing_evidence(list(aliases.values()), [aliases["E1"]]),
                         [aliases["E7"], aliases["E8"]])

    def test_review_preserves_all_supported_claims_and_reports_missing_verdicts(self):
        aliases = {f"E{i+1}": observation(i) for i in range(16)}
        claims = [dict(type="fact", text=f"The field notes show cataloguing step {i}.", refs=[ref])
                  for i, ref in enumerate(aliases)]
        claims += [dict(type="fact", text="A boat arrived at 13:14.", refs=["E1"]),
                   dict(type="fact", text="A turtle was tagged.", refs=["E99"])]
        draft = normalize_draft(dict(claims=claims, more=[]))
        self.assertEqual(len(draft["claims"]), 18)

        def approve(prompt, schema, tokens, kind):
            evidence = json.loads(prompt.rsplit(" Evidence: ", 1)[1])
            self.assertEqual(len(evidence), 16)
            self.assertTrue(all(row["video"] == 1 for row in evidence.values()))
            return dict(verdicts=[dict(claim=i, status="supported") for i in range(1, 17)])

        retained, diagnostics, failure = review_claims(draft, aliases, {}, approve, 0, None)
        self.assertEqual(len(retained), 16)
        self.assertEqual(len({ref for claim in retained for ref in claim["refs"]}), 16)
        self.assertIsNone(failure)
        self.assertEqual([row["reason"] for row in diagnostics], ["timestamp_in_claim", "invalid_evidence_id"])
        retained, diagnostics, _ = review_claims(draft, aliases, {}, lambda *_: {
            "verdicts": [{"claim": i, "status": "supported"} for i in range(1, 9)]}, 0, None)
        self.assertEqual(len(retained), 8)
        self.assertEqual(sum(row["reason"] == "review_missing" for row in diagnostics), 8)

    def test_budgets_prioritize_scope_with_explicit_omissions(self):
        class Store:
            def overview(self, sid, version):
                return {"overview": f"{sid} samples a river section."}

        sources = {sid: dict(id=sid, path=sid+".mp4", duration=140*US, context_version="saved", revision=3)
                   for sid in ("north", "south")}
        rows = [with_phase(observation(i, sid, subject="sediment from separate stream sites"), source)
                for sid, source in sources.items() for i in range(30)]
        all_rows, _, _, full = knowledge_context(Store(), sources, rows, False, "Explain the full project.", 60_000)
        self.assertEqual(len(all_rows), 60)
        self.assertEqual(full["omitted_episodes"], 0)
        selected, _, _, restricted = knowledge_context(
            Store(), sources, rows, False, "Explain the full project.", 4_096)
        self.assertGreater(restricted["omitted_rows"], 0)
        self.assertLessEqual(restricted["bytes"], 4096 - 2048)
        self.assertEqual({row["video_id"] for row in selected.values()}, set(sources))
        self.assertIn("Ending", {row["phase"] for row in selected.values()})
        self.assertEqual(objective_terms(
            "What were the main objectives, how did they progress, and what remained unresolved?"), set())
        self.assertEqual(objective_terms("Did we finish the bridge?"), {"bridge"})

    def test_editorial_repair_checks_real_references_and_keeps_playback_separate(self):
        first = observation(0) | dict(answer="The crew reaches the bridge.", editorial=True)
        second = observation(12) | dict(kind="episode_discussion", answer="The crew says the bridge needs repairs.",
                                        episode_start=first["episode_start"], editorial=True)
        aliases = {"E1": first, "E2": second}
        claim = dict(type="editorial", text="The crew reaches the bridge and says it needs repairs.",
                     title="A bridge in need of repairs", why="The repair plan gives the scene a purpose.",
                     angle="Consider a cut from the bridge to the discussion.", hook="Can the crew cross?",
                     refs=["E1"])

        def repaired(prompt, schema, tokens, kind):
            self.assertIn('"optional_refs":["E2"]', prompt)
            return {"verdicts": [{"claim": 1, "status": "supported", "refs": ["E1", "E2"]}]}

        retained, diagnostics, _ = review_claims({"claims": [claim]}, aliases, {}, repaired, 0, {"requested": 5})
        self.assertEqual(retained[0]["refs"], ["E1", "E2"])
        self.assertEqual(diagnostics[0]["reason"], "reference_repaired")
        presented = format_claims(retained, aliases)
        for field in ("title", "hook", "why", "angle"):
            self.assertIn(claim[field], presented)
        segments = playback_segments([first, second])
        self.assertEqual([(row["start"], row["end"]) for row in segments], [(1*US, 3*US), (49*US, 51*US)])
        clip = recommended_clip([first, second], first["video_id"])
        self.assertEqual((clip["start"], clip["end"]), (1*US, 3*US))
        accepted, diagnostics, _ = review_claims({"claims": [claim | {"refs": ["E1", "E2"]}]},
                                                 aliases, {}, lambda *_: {"verdicts": []}, 0, {"requested": 5})
        self.assertEqual(accepted, [])
        self.assertEqual(diagnostics[0]["reason"], "review_missing")
        extracts = {"claims": [{"type": "fact", "text": first["answer"], "refs": ["E1"]},
                                {"type": "fact", "text": "The crew crosses and inspects the bridge.", "refs": ["E1"]}]}

        def fail(*_):
            raise ModelError("Synthetic provider failure")

        accepted, diagnostics, failure = review_claims(extracts, aliases, {}, fail, 0, None)
        self.assertEqual([row["text"] for row in accepted], [first["answer"]])
        self.assertEqual(diagnostics[0]["reason"], "review_unavailable")
        self.assertIsInstance(failure, ModelError)
