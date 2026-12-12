"""Compare two versus four initial candidates with fresh copies of the same input index."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from dataclasses import replace
import json
from pathlib import Path

from backend.config import DATA_ROOT, ROOT, Settings
from backend.engine import Engine
from backend.telemetry import Profile
from scripts.phase2_diagnostics import clone_index

DATA = DATA_ROOT / "phase2"


def main():
    records = []
    cases = json.loads((DATA_ROOT / "acceptance/legacy-fixtures/evaluation_cases.json").read_text(encoding="utf-8"))
    for initial in (2, 4):
        directory = DATA / f"budget-{initial}"
        directory.mkdir(exist_ok=False)
        db = directory / "input.sqlite3"
        clone_index(DATA_ROOT / "phase1.sqlite3", db)
        engine = Engine(replace(Settings.environment(), database=db,
                                initial_candidates=initial, max_candidates=6))
        try:
            source = next(row for row in engine.store.sources()
                          if Path(row["path"]).name == "eval-silent.mp4")
            for example in (0, 1):
                profile = Profile(directory / f"case-{example}")
                with profile.use():
                    checked = engine.ask(source["id"], cases[example]["query"])
                records.append({"initial": initial, "query": cases[example]["query"], "result": checked})
                print(json.dumps(dict(initial=initial, case=example, verdict=checked["verdict"],
                                      elapsed=checked["elapsed_seconds"],
                                      investigated=checked["inspected_intervals"],
                                      calls=len(profile.calls))), flush=True)
        finally:
            engine.close()
    (DATA / "budget-results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
