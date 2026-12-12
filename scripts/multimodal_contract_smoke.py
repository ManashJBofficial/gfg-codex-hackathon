"""One local contract and checkpoint smoke test. No network or media access."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from backend import multimodal
from backend.config import DATA_ROOT, ROOT, encode
from backend.reasoner import InvalidModelOutput, invalid_field
from backend.store import Store


def observation(number):
    start = number * 30_000_000
    return dict(id=f"observation-{number}", start=start, end=start + 30_000_000, body=dict(
        environment="Room", visible_entities=["window"], activities=["approaches window"],
        events=[], state_changes=[], progression="A person approaches a window.", uncertainty="", evidence=[]))


def speech(number):
    start = number * 30_000_000 + 1_000_000
    return dict(id=f"speech-{number}", track=2, start=start, end=start+1_000_000, text="Please close it.")


class ScriptedReasoner:
    settings = SimpleNamespace(model_scope="offline")
    def __init__(self, modes):
        self.modes = iter(modes)
        self.calls = []
        self.prompts = []

    def authorize(self, source, modalities):
        assert modalities == {"context", "transcripts"}

    def infer(self, source, prompt, schema, *, normalize=None, **options):
        self.prompts.append(prompt)
        if options["kind"] == "multimodal_overview":
            self.calls.append("summary")
            raise InvalidModelOutput("Model output reached the structured response token limit.")
        if options["kind"] == "multimodal_overview_retry":
            self.calls.append("summary-retry")
            assert options["limit"] == 2600 and "token limit" in prompt
            return {"overview":"Chronological activity.", "uncertainty":""}
        mode = next(self.modes)
        self.calls.append(mode)
        empty = {"text":"", "refs":[]}
        activity = {"text":"Approaches the window.", "refs":{
            "missing": [], "invented":["V99"], "speech":["A1"], "scalar":"V1",
            "six":["V1","V2","V3","V4","V5","V6","V1"],
            "late-invalid":["V1","V2","V3","V4","A1"],
        }.get(mode, ["V1"])}
        if mode == "no-key":
            del activity["refs"]
        result = dict(title="Window", activity=activity,
                      discussion={"text":"Requests closing the window.", "refs":["A1"]},
                      objectives=[], reactions=[], events=[], outcomes=[], uncertainty="")
        result = normalize(result)
        if error := invalid_field(result, schema):
            raise InvalidModelOutput(error)
        return result


def check():
    source = {"id":"fixture", "context_version":"visual-context", "audio_status":"complete"}
    first = observation(0)
    dialogue = speech(0)
    for mode in ("missing","invented","speech","scalar","no-key"):
        model = ScriptedReasoner([mode, "valid"])
        result = multimodal.enrich_episode(model, source, [first], [dialogue])
        assert result["activity"]["references"][0]["id"] == first["id"]
        assert result["discussion"]["references"][0]["id"] == dialogue["id"]
        assert result["activity"]["references"][0]["kind"] == "visual"
        assert result["discussion"]["references"][0]["kind"] == "speech"
        assert "response.activity" in model.prompts[1] and len(model.calls) == 2
    model = ScriptedReasoner(["six"])
    result = multimodal.enrich_episode(model, source, [observation(n) for n in range(6)], [dialogue])
    assert len(model.calls) == 1 and len(result["activity"]["references"]) == 6
    model = ScriptedReasoner(["late-invalid", "valid"])
    multimodal.enrich_episode(model, source, [observation(n) for n in range(6)], [dialogue])
    assert "response.activity.refs[4]" in model.prompts[1]
    with TemporaryDirectory(dir=DATA_ROOT, prefix="multimodal-contract-") as tmp:
        store = Store(Path(tmp)/"smoke.sqlite")
        with store.connect() as db:
            db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,
                     visual_version,encoder,context_version,audio_status)
                     VALUES ('fixture','local','fingerprint',0,0,0,90000000,'[]',0,'visual','test','visual-context','complete')""")
            for n in range(3):
                row = observation(n)
                db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                           (row["id"], source["id"], row["start"],row["end"], encode(row["body"]), "test", source["context_version"]))
                row = speech(n)
                db.execute("INSERT INTO transcript VALUES (?,?,?,?,?,?,?)",
                           (row["id"],source["id"],row["track"],row["start"],row["end"],row["text"], "{}"))
        store.save_overview(source["id"], source["context_version"],
                            {"chapters":[{"start":n*30_000_000} for n in range(3)]})
        with patch.object(multimodal, "encoder", return_value=None):
            model = ScriptedReasoner(["invented","invented","valid","valid"])
            partial = multimodal.build_multimodal(store,model,source,lambda:False)
            assert not partial["complete"] and len(partial["episodes"]) == 2
            assert len(partial["failures"]) == 1 and partial["failures"][0]["start"] == 0
            assert "V99" in partial["failures"][0]["error"] and partial["pending"] == 0
            assert store.multimodal(source["id"],source["context_version"]) == partial
            model = ScriptedReasoner(["valid"])
            saved = multimodal.build_multimodal(store,model,source,lambda:False)
            assert saved["complete"] and not saved["failures"] and model.calls == ["valid","summary","summary-retry"]
            assert [ep["start"] for ep in saved["episodes"]] == [0,30_000_000,60_000_000]
            assert store.multimodal(source["id"],source["context_version"]) == saved
    print("PASS: valid, missing, invented, wrong provenance, scalar and omitted refs; one retry; isolated failure; later checkpoints; failed-only resume and persisted retrieval.")


def audit():
    pilot = DATA_ROOT / "phase3"
    source_id = json.loads((pilot/"pilot-source.json").read_text())["source_id"]
    with sqlite3.connect((pilot/"original.sqlite3").as_uri()+"?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        source = db.execute("SELECT * FROM source WHERE id=?",(source_id,)).fetchone()
        arguments=(source_id, source["context_version"])
        rows = [dict(r)|{"body":json.loads(r["body"])} for r in db.execute(
            "SELECT id,start,end,body FROM observation WHERE source=? AND context_key=? ORDER BY start",arguments)]
        segments = [dict(r) for r in db.execute(
            "SELECT id,track,start,end,text FROM transcript WHERE source=? ORDER BY start,track",(source_id,))]
        overview = db.execute("SELECT body FROM overview WHERE source=? AND context_key=?",arguments).fetchone()
        checkpoint = db.execute("SELECT body FROM multimodal WHERE source=? AND context_key=?",arguments).fetchone()
    chapters = {item["start"] for item in json.loads(overview[0])["chapters"]} if overview else set()
    grouped = [[item for item in segments if item["start"] < row["end"] and item["end"] > row["start"]] for row in rows]
    first, last = next(multimodal.partition(rows, grouped, chapters))
    count = len({item["id"] for group in grouped[first:last] for item in group})
    print(json.dumps(dict(visual_observations=len(rows), speech_segments=len(segments),
        saved_episodes=len(json.loads(checkpoint[0])["episodes"]) if checkpoint else 0,
        first_interval_seconds=[rows[first]["start"]/1e6,rows[last-1]["end"]/1e6],
        old_visual_aliases=[f"V{i}" for i in range(1,last-first+1)],
        old_speech_alias_count=min(24,count), old_activity_ref_limit=4)))


if __name__ == "__main__":
    check()
    audit()
