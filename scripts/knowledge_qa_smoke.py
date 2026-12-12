"""Bounded silent-video and grounded discovery regressions, without media or network."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ROOT, Settings, encode
from backend.store import add_text

with TemporaryDirectory(dir=DATA_ROOT, prefix="qa-silent-") as tmp:
    app = create_app(Settings(database=Path(tmp)/"silent.sqlite",auto_index=False))
    with TestClient(app,base_url="http://127.0.0.1") as client:
        engine=app.state.engine
        with engine.store.connect() as db:
            db.execute("""INSERT INTO source
                (id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,visual_version,encoder,
                 status,audio_status,context_version)
                VALUES ('silent','unopened','silent',0,0,0,30000000,'[]',0,'test','none','complete','silent','visual')""")
            evidence=dict(kind="frame",id="visual-ref",time=1000000,pts=1,time_base="1/1")
            body=encode(dict(activities=["blue umbrella on the shelf"],evidence=[evidence]))
            db.execute("INSERT INTO observation VALUES (?,?,?,?,?,?,?)",
                       ("visual-id","silent",0,30_000_000,body,"fixture","visual"))
            add_text(db,"observation","silent","visual-id",0,30_000_000,"blue umbrella on the shelf")
        with patch("backend.indexed_lookup.semantic_encoder",return_value=None), patch.object(
            engine.reasoner,"infer",side_effect=AssertionError("Offline query may not infer")):
            result=client.post("/api/sources/silent/query",json={"query":"Find the blue umbrella",
                               "read_only":True,"reason_over_text":False}).raise_for_status().json()
            assert result["findings"][0]["kind"]=="ai_observation",result
            assert result["findings"][0]["evidence"][0]["id"]=="visual-ref"
            assert not result["profile"]["model_calls"]
print("PASS: synthetic silent source returns the original visual finding without decoding or provider calls.")
