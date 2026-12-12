"""Exercise the real semantic preview with six seconds of generated color-state video."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, ROOT, Settings, encode
from backend.context import context_pass
from backend.engine import Engine
from backend.media import register_metadata
from backend.retrieval import retrieve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", choices=("before", "after"))
    args = parser.parse_args()
    audit = DATA_ROOT / "phase3" / f"semantic-contract-{args.audit}.json"
    calls = []
    def count(request):
        if calls:
            raise RuntimeError("Synthetic audit limited to one request.")
        calls.append({"http_status": None})

    def capture(response):
        response.read()
        try:
            body = json.loads(response.text.replace(settings.api_key, "[redacted]"))
        except ValueError:
            body = {"parse_error": "The HTTP response was not JSON."}
        calls[-1].update(http_status=response.status_code, response=body)
        audit.write_text(json.dumps(calls, indent=2, ensure_ascii=False), encoding="utf-8")

    with TemporaryDirectory(prefix="semantic-contract-", dir=DATA_ROOT) as temporary:
        folder = Path(temporary)
        original = folder / "synthetic-color-switch.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=red:s=640x360:r=24:d=3",
                        "-f", "lavfi", "-i", "color=blue:s=640x360:r=24:d=3",
                        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(original)], check=True, timeout=12)
        settings = replace(Settings.environment(), database=folder / "synthetic.sqlite",
                           auto_index=False, observation_seconds=6, context_frames=6, timeout=20, whisper=None)
        if settings.provider != "deepseek":
            raise RuntimeError("This smoke requires DeepSeek.")
        with ExitStack() as stack:
            if args.audit == "after":
                app = create_app(settings)
                client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1"))
                engine = app.state.engine
            else:
                engine = Engine(settings)
                stack.callback(engine.close)
            engine.reasoner._client.event_hooks = {"request": [count], "response": [capture]}
            asset, stream, stat = register_metadata(original)
            encoder = engine.encoder.identity
            with engine.store.connect() as db:
                db.execute("""INSERT INTO source
                    (id,path,fingerprint,size,mtime_ns,origin,duration,streams,video_stream,visual_version,encoder,
                     status,audio_status) VALUES (?,?,?,?,?,?,?,?,?,?,?,'complete','silent')""",
                    (asset.id, asset.path, asset.revision, stat.st_size, stat.st_mtime_ns, asset.origin,
                     asset.duration, encode(asset.streams), stream, settings.visual_version(encoder), encoder))
            began = perf_counter()
            if args.audit == "after":
                route = f"/api/sources/{asset.id}"
                assert client.post(route + "/context-preview", json={"max_windows": 4}).status_code == 422
                forbidden = client.post(route + "/context-preview", json={"max_windows": 1})
                assert forbidden.status_code == 503 and not calls, forbidden.text
                consent = client.post(route + "/consent", json=dict(
                    endpoint=settings.reasoner_url, model=settings.reasoner_model, version=settings.reasoner_version,
                    modalities=["context", "frames"]))
                assert consent.status_code == 202, consent.text
                response = client.post(route + "/context-preview", json={"max_windows": 1})
                assert response.status_code == 200, response.text
                result = response.json()["observations"]
                assert client.get(route + "/context").json()["observations"][0]["id"] == result[0]["id"]
            else:
                engine.consent(asset.id, {"context", "frames"}, settings.reasoner_url,
                               settings.reasoner_model, settings.reasoner_version)
                result = context_pass(engine.store, engine.reasoner, engine.store.source(asset.id),
                                      settings, lambda: False, preview_limit=1)
            saved = engine.store.observations(asset.id)
            with engine.store.connect() as db:
                vectors = db.execute("SELECT COUNT(*) FROM observation_embedding").fetchone()[0]
                candidates, _ = retrieve(db, engine.store.source(asset.id), engine.encoder,
                                         "When does the screen change from red to blue?", False)
            assert len(result) == len(saved) == vectors == 1 and len(calls) == 1
            assert any(row["ranks"].get("semantic") == 1 for row in candidates), candidates
            observation = saved[0]["body"]
            observed = " ".join([*observation["state_changes"], *observation["events"],
                                 observation["progression"]]).lower()
            assert "red" in observed and "blue" in observed and observation["state_changes"], observed
            print(json.dumps(dict(http=calls[0]["http_status"], elapsed_s=round(perf_counter() - began, 3),
                                  saved=saved, vectors=vectors, first_candidate=candidates[0],
                                  requests=len(calls)), ensure_ascii=False))


if __name__ == "__main__":
    main()
