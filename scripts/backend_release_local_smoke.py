"""Run one bounded real local import with installed models and no provider."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, ROOT, Settings


def run(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "json", str(path)], check=True, capture_output=True, text=True, timeout=10)
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    if not 0 < duration <= 120:
        raise ValueError("Use a local smoke fixture no longer than 120 seconds.")
    with TemporaryDirectory(dir=DATA_ROOT, prefix="release-real-") as directory:
        settings = Settings(database=Path(directory) / "fixture.sqlite3", ingest_reasoning=False,
                            reasoner_url=DEEPSEEK_URL, provider="deepseek", reasoner_model=DEEPSEEK_MODEL,
                            reasoner_version=DEEPSEEK_VERSION, timeout=5, clip_device="cpu")
        before = monotonic()
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as api:
            registered = api.post("/api/sources", json={"path": str(path)})
            registered.raise_for_status()
            source = f"/api/sources/{registered.json()['id']}"
            deadline = monotonic() + 120
            while monotonic() < deadline:
                status = api.get(source + "/processing").json()
                if status["state"] in {"ready", "failed", "blocked"}:
                    break
                sleep(.2)
            if status["state"] != "ready":
                raise RuntimeError(f"Local ingestion did not finish: {status['state']} {status.get('error')}")
            ready_seconds = monotonic() - before
            media = api.get(source + "/media", headers={"Range": "bytes=8-39"})
            assert media.status_code == 206 and len(media.content) == 32
            ledger = api.get("/api/system/provider-usage").json()
            assert ledger["attempts"] == 0
            result = dict(duration_seconds=duration, registration_and_ready_seconds=round(ready_seconds, 3),
                          coverage=status["coverage"], visual_hardware=status["stages"]["visual"]["hardware"],
                          speech_state=status["stages"]["speech"]["state"], readiness=status["readiness"],
                          range_http=media.status_code, external_request_attempts=ledger["attempts"])
    (DATA_ROOT / "acceptance/backend-release-local-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, nargs="?", default=DATA_ROOT / "acceptance/fresh-cpu.mp4")
    print(json.dumps(run(parser.parse_args().fixture.resolve(strict=True)), indent=2))
