"""Synthetic persisted evidence for the local cross-recording engine."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from time import monotonic, sleep
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ROOT, Settings, US, encode
from backend.engine import Engine
from backend.projects import Projects
from backend.store import Store, add_text
from test_ingestion import Encoder

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class ProjectKnowledgeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=DATA_ROOT, prefix="project-knowledge-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(database=self.root / "fixture.sqlite3", auto_index=False, ingest_reasoning=False)
        self.engine = Engine(self.settings, encoder=Encoder())
        self.addCleanup(self.engine.close)
        self.store = self.engine.store
        self.projects = Projects(self.store)
        self.project = self.make_project("Workshop")

    def make_project(self, name):
        return self.projects.create(dict(name=name, description="", auto_ingest=False,
                                         automatic_reasoning=False))["id"]

    def source(self, name, project=None, *, silent=False):
        path = self.root / (name + ".mp4")
        path.write_bytes(name.encode())
        stat = path.stat()
        streams = [{"codec_type": "video", "index": 0}]
        if not silent:
            streams.append({"codec_type": "audio", "index": 1})
        with self.store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                          visual_version,encoder,status,context_status,context_version,audio_status)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (name, str(path), name, stat.st_size, stat.st_mtime_ns, 0, 12*US, encode(streams), 0,
                        "fixture", "synthetic-clip", "complete", "complete", "active", "silent" if silent else "complete"))
            db.execute("INSERT INTO chunk VALUES (?,?,?,?,?,?)", (name, 0, 12*US, 1, 0, 0))
        self.projects.add(project or self.project, name)
        return name

    def speech(self, video, text, start=1, label="speech"):
        ref = video + "-" + label
        with self.store.connect() as db:
            db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                       (ref, video, 1, start*US, (start+2)*US, text, "{}"))
            add_text(db, "transcript", video, ref, start*US, (start+2)*US, text)
        return ref

    def visual(self, video, *, start=1, text="", entities=(), label="view"):
        ref = video + "-" + label
        evidence = [{"id": ref+"-frame", "kind": "frame", "time": start*US}]
        body = dict(environment="", visible_entities=list(entities), activities=[], events=[text] if text else [],
                    state_changes=[], progression="", evidence=evidence, uncertainty="")
        with self.store.connect() as db:
            db.execute("INSERT INTO image VALUES (?,?,?)", (ref, b"fixture", 0))
            db.execute("INSERT INTO frame VALUES (?,?,?,?,?,?,?)",
                       (evidence[0]["id"], video, start*US, start, "1/1", ref, 1))
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       (ref, video, start*US, (start+2)*US, encode(body), "fixture", "active"))
            if text:
                add_text(db, "observation", video, ref, start*US, (start+2)*US, text)
        return ref

    def fixture(self):
        first = self.source("briefing")
        second = self.source("workshop", silent=True)
        self.speech(first, "We plan to install beacon BX-17.")
        self.speech(first, "We need to repair panel PX-22.", start=5, label="requirement")
        self.visual(first, start=1, entities=["Portable orange beacon BX-19"])
        outcome = self.visual(second, text="Beacon BX-17 was installed.", entities=["Portable orange beacon BX-17"])
        self.speech(first, "Gate GT-42 is open.", start=8, label="gate")
        self.visual(first, start=8, text="Gate GT-42 remains closed.", label="gate")
        return first, second, outcome

    def test_chronology_fulfillment_conflict_distinct_entities_and_silent_source(self):
        first, second, _ = self.fixture()
        refresh = self.engine.project_knowledge.refresh
        unknown = refresh(self.project)
        fulfillment, = [r for r in unknown["relationships"] if r["kind"] == "fulfillment"]
        self.assertEqual(fulfillment["state"], "unresolved")
        self.assertEqual(fulfillment["chronology"]["order"], "unknown")
        self.assertEqual(len(unknown["unresolved"]), 2)
        self.assertFalse(any(r["kind"] == "related_entity" for r in unknown["relationships"]))
        conflict, = [r for r in unknown["relationships"] if r["kind"] == "conflicting_evidence"]
        self.assertEqual(conflict["state"], "contradicted")
        self.assertEqual(conflict["chronology"], {"order": "overlap", "basis": "source_timestamps"})
        self.assertEqual({conflict["left"]["evidence"][0]["kind"], conflict["right"]["evidence"][0]["kind"]},
                         {"frame", "transcript"})

        self.projects.order(self.project, [first, second])
        supported = refresh(self.project)
        link, = [r for r in supported["relationships"] if r["kind"] == "fulfillment"]
        self.assertEqual(link["state"], "supported")
        self.assertEqual(link["chronology"], {"order": "before", "basis": "explicit_project_order"})
        self.assertEqual([item["video_id"] for item in supported["accomplishments"]], [second])
        self.assertEqual([item["text"] for item in supported["unresolved"]], ["We need to repair panel PX-22."])
        self.assertGreater(supported["version"], unknown["version"])
        self.assertEqual(supported["refresh"]["sources_scanned"], 0)

        self.projects.set_date(self.project, first, "2025-05-03")
        self.projects.set_date(self.project, second, "2025-05-02")
        inconsistent = refresh(self.project)
        link, = [r for r in inconsistent["relationships"] if r["kind"] == "fulfillment"]
        self.assertEqual(link["chronology"]["basis"], "conflicting_recording_metadata")
        self.assertEqual(link["state"], "unresolved")

    def test_new_member_reuses_prior_items_and_removal_invalidates(self):
        first, second, observation = self.fixture()
        self.projects.order(self.project, [first, second])
        refresh = self.engine.project_knowledge.refresh
        before = refresh(self.project)
        with self.store.connect() as db:
            previous = [tuple(row) for row in db.execute("SELECT * FROM project_relation ORDER BY 1,2,3,4")]
        third = self.source("garden", silent=True)
        self.visual(third, text="Found a monarch chrysalis.")
        after = refresh(self.project)
        self.assertEqual(after["refresh"]["sources_scanned"], 1)
        self.assertEqual(after["refresh"]["pairs_evaluated"], 0)
        self.assertEqual(after["discoveries"][0]["video_id"], third)
        with self.store.connect() as db:
            self.assertEqual(previous, [tuple(row) for row in db.execute("SELECT * FROM project_relation ORDER BY 1,2,3,4")])
            db.execute("DELETE FROM observation WHERE id=?", (observation,))
        removed = refresh(self.project)
        self.assertFalse(any(r["kind"] == "fulfillment" for r in removed["relationships"]))
        self.assertEqual(len(removed["unresolved"]), 2)
        self.projects.remove(self.project, first)
        final = refresh(self.project)
        self.assertEqual(final["relationships"], [])
        self.assertEqual(final["unresolved"], [])
        self.assertGreater(final["version"], before["version"])
        # Stored histories survive reopen. The remaining source did not need extraction.
        reopened = Store(self.settings.database)
        with reopened.connect() as db:
            self.assertGreater(db.execute("SELECT COUNT(*) FROM project_knowledge_summary").fetchone()[0], 3)

    def test_order_refresh_restarts_at_latest_revision_and_resumes_in_batches(self):
        first, second, _ = self.fixture()
        self.speech(first, "We plan to install bracket JB-41.", start=4, label="bracket")
        self.visual(second, start=5, text="Bracket JB-41 was installed.",
                    entities=["Bracket JB-41"], label="bracket")
        refresh = self.engine.project_knowledge.refresh
        self.projects.order(self.project, [first, second])
        original = refresh(self.project)
        self.assertGreaterEqual(sum(row["kind"] == "fulfillment" for row in original["relationships"]), 2)
        self.projects.order(self.project, [second, first])
        with patch("backend.project_knowledge.ORDER_BATCH", 1):
            result = refresh(self.project)
            self.assertEqual(result["refresh"]["pairs_evaluated"], 1)
            self.assertFalse(any(row["kind"] == "fulfillment" for row in result["relationships"]))
            with Store(self.settings.database).connect() as db:
                self.assertIsNotNone(db.execute("SELECT 1 FROM project_order_cursor WHERE project=?",
                                                (self.project,)).fetchone())
            self.projects.order(self.project, [first, second])
            with self.store.connect() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM project_order_cursor WHERE project=?",
                                             (self.project,)).fetchone())
            for _ in range(12):
                self.engine.project_knowledge.refresh_pending()
                with self.store.connect() as db:
                    if not db.execute("SELECT 1 FROM project_order_dirty WHERE project=?",
                                      (self.project,)).fetchone():
                        break
            else:
                self.fail("The project order refresh did not complete")
        latest = refresh(self.project)
        self.assertEqual([(row["kind"], row["state"], row["chronology"]) for row in latest["relationships"]],
                         [(row["kind"], row["state"], row["chronology"]) for row in original["relationships"]])

    def test_query_routes_isolate_members_and_keep_speech_local(self):
        first, second, _ = self.fixture()
        other = self.make_project("Unrelated")
        isolated = self.source("other", other)
        self.speech(isolated, "We plan to publish archive AR-58.")
        self.projects.order(self.project, [first, second])
        route = f"/api/projects/{self.project}"
        with (patch("backend.app.Engine", return_value=self.engine),
              patch.object(self.engine.reasoner, "infer", side_effect=AssertionError("No provider expected")),
              patch.object(self.engine.project_knowledge, "refresh_pending"),
              TestClient(create_app(self.settings), base_url="http://127.0.0.1") as client):
            response = client.get(route + "/context")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["videos"], 2)
            query = client.post(route + "/query", json={"query": "Which previously discussed plans were later completed?"})
            self.assertEqual(query.status_code, 200, query.text)
            value = query.json()
            self.assertEqual({item["video_id"] for item in value["findings"]}, {first, second})
            self.assertTrue(all(item["evidence"] and item["coverage"] for item in value["findings"]))
            self.assertEqual(value["project_context"]["relationships"][0]["state"], "supported")
            related = client.post(route + "/query", json={
                "query": "Find earlier discussions related to this event.",
                "focus": {"video_id": second, "start": US, "end": 2*US},
            }).json()
            self.assertTrue(any(item["kind"] == "fulfillment" for item in related["project_context"]["relationships"]))
            focus = {"video_id": isolated, "start": US, "end": 2*US}
            self.assertEqual(client.post(route + "/query", json={
                "query": "Find earlier discussions related to this event.", "focus": focus,
            }).status_code, 404)
            local_visual = client.get(route + "/context?include_transcripts=false").json()
            self.assertEqual(local_visual["objectives"], [])
            self.assertTrue(all(link["kind"] != "fulfillment" for link in local_visual["relationships"]))
            other_context = client.get(f"/api/projects/{other}/context").json()
            self.assertEqual([item["video_id"] for item in other_context["objectives"]], [isolated])

    def test_saved_episode_projection_refreshes_in_background_and_checks_original_refs(self):
        first = self.source("planning")
        second = self.source("result", silent=True)
        transcript = self.speech(first, "The installation of beacon BX-17 is our plan.")
        visual = self.visual(second, text="A mounted beacon BX-17 is visible.")
        self.projects.set_date(self.project, first, "2025-04-01")
        self.projects.set_date(self.project, second, "2025-04-03")
        original = self.engine.project_knowledge.refresh(self.project)
        self.engine.start()
        self.store.save_multimodal(self.store.source(first), {"episodes": [{
            "objectives": [{"text": "Install beacon BX-17.", "references": [{"kind": "speech", "id": transcript}]}],
        }]})
        self.store.save_multimodal(self.store.source(second), {"episodes": [{
            "outcomes": [{"text": "Beacon BX-17 was installed.", "references": [{"kind": "visual", "id": visual}]}],
        }]})
        deadline = monotonic() + 5
        matches = []
        while monotonic() < deadline:
            with self.store.connect() as db:
                matches = db.execute("""SELECT state,body FROM project_relation WHERE project=?
                                        AND kind='fulfillment' AND state='supported'""", (self.project,)).fetchall()
            if matches:
                break
            sleep(.05)
        self.assertEqual(len(matches), 1)
        overview = self.engine.project_knowledge.refresh(self.project)
        self.assertGreater(overview["version"], original["version"])
        fulfilled = next(link for link in overview["relationships"] if link["kind"] == "fulfillment")
        self.assertEqual((fulfilled["left"]["origin"], fulfilled["right"]["origin"]), ("episode_speech", "episode_visual"))
        self.assertEqual(fulfilled["chronology"]["basis"], "recording_date")
        # Save a stale episode blob and remove one of its source observations.
        with self.store.connect() as db:
            db.execute("DELETE FROM observation WHERE id=?", (visual,))
        after = self.engine.project_knowledge.refresh(self.project)
        self.assertFalse(any(link["kind"] == "fulfillment" for link in after["relationships"]))
        self.assertEqual(after["accomplishments"], [])

    def test_an_observed_outcome_without_an_identifier_does_not_resolve_a_plan(self):
        first = self.source("discussion")
        second = self.source("visual-result", silent=True)
        self.speech(first, "We plan to repair the entry panel.")
        self.speech(first, "I don't think we will publish the inspection.", start=6, label="hedged")
        self.visual(second, text="The entry panel was repaired.")
        self.projects.order(self.project, [first, second])
        result = self.engine.project_knowledge.refresh(self.project)
        self.assertEqual([item["text"] for item in result["accomplishments"]], ["The entry panel was repaired."])
        self.assertEqual([item["text"] for item in result["unresolved"]], ["We plan to repair the entry panel."])
        link, = [link for link in result["relationships"] if link["kind"] == "fulfillment"]
        self.assertEqual(link["state"], "candidate")
