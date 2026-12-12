"""Open read-only backups of the existing workspaces with the release API."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings
from backend.contracts import AnswerEnvelope, Processing
from backend.store import Store


def counts(db):
    return {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("source", "frame", "image", "chunk", "embedding", "speech_checkpoint",
                          "transcript", "transcript_embedding", "observation", "observation_embedding",
                          "overview", "multimodal", "project", "project_video", "conversation_turn")}


def check(path, project_name=None):
    with TemporaryDirectory(dir=DATA_ROOT, prefix="release-workspace-") as directory:
        copy = Path(directory) / "snapshot.sqlite3"
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as source, closing(sqlite3.connect(copy)) as target:
            source.execute("PRAGMA query_only=ON")
            source.backup(target)
            original = counts(target)
        store = Store(copy)
        with store.connect() as db:
            assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            assert not db.execute("PRAGMA foreign_key_check").fetchall()
            assert original == counts(db)
        settings = Settings(database=copy, auto_index=False, ingest_reasoning=False,
                            provider="deepseek", reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                            reasoner_version=DEEPSEEK_VERSION, timeout=4)
        results, answers = [], []
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as api:
            library = api.get("/api/library").json()["items"]
            for source in library:
                route = f"/api/sources/{source['id']}"
                state = Processing.model_validate(api.get(route + "/processing").json())
                transcript = api.get(route + "/transcript?limit=1")
                media = api.get(route + "/media", headers={"Range": "bytes=0-31"})
                assert transcript.status_code == 200
                assert media.status_code in (206, 404, 409)
                results.append(dict(source_id=source["id"], original_playback_http=media.status_code,
                                    processing=state.state, local_chat_ready=state.readiness.ready,
                                    transcript_http=transcript.status_code))
            project = next((project for project in api.get("/api/projects").json()
                            if project["name"] == project_name or not project_name and project["id"] == "library"), None)
            if project and all(row["local_chat_ready"] for row in results):
                questions = ["What happened throughout the recording?"]
                if project_name:
                    questions = ["What happened across both recordings?",
                                 "Where does a neurosurgeon implant a retinal prosthesis?"]
                for question in questions:
                    started = perf_counter()
                    reply = api.post(f"/api/projects/{project['id']}/ask",
                                     json=dict(query=question, cloud=False, read_only=True))
                    seconds = round(perf_counter()-started, 3)
                    reply.raise_for_status()
                    value = AnswerEnvelope.model_validate(reply.json()).contract
                    answers.append(dict(query=question, seconds=seconds, outcome=value.outcome,
                                        evidence_intervals=len(value.evidence),
                                        cited_sources=len({ref.source_id for ref in value.evidence})))
            assert api.get("/api/system/provider-usage").json()["attempts"] == 0
        with store.connect() as db:
            assert original == counts(db)
        return dict(counts=original, sqlite_check="ok", runtime_sources=results, local_answers=answers)


if __name__ == "__main__":
    selected = ("phase3/original.sqlite3", "fresh-deepseek-gpu.sqlite3", "minecraft-series/series.sqlite3")
    report = {name: check(DATA_ROOT / name, "Minecraft Series" if name.startswith("minecraft-series/") else None)
              for name in selected}
    (DATA_ROOT / "backend-release-workspaces.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, result in report.items():
        print(name, "SQLite and source contracts verified", len(result["runtime_sources"]), flush=True)
