"""Score the three comparison stages on loopback even when the hosted provider is unavailable."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from dataclasses import replace
import json

from backend.config import DATA_ROOT, ROOT, Settings
from backend.reasoner import Reasoner
from backend.store import Store
from scripts.phase2_diagnostics import clone_index
from scripts.phase3_compare import DATA, identify, packets, rubric, send, decode


def main():
    target = DATA / "local-audit"
    target.mkdir(parents=True, exist_ok=False)
    database = target / "working.sqlite3"
    clone_index(DATA_ROOT / "phase2/working.sqlite3", database)
    settings = replace(Settings.environment(), database=database, provider="llama.cpp",
                       reasoner_url="http://127.0.0.1:8081/v1", reasoner_model="dashboard-qwen", api_key="")
    store = Store(database)
    reasoner = Reasoner(settings, store)
    try:
        for i, (description, filename, case, packet, payload, modalities) in enumerate(packets()):
            source = identify(store, filename, packet["images"])
            annotated, schema = rubric(payload, [item["alias"] for item in packet["images"]])
            result = send(reasoner, source, annotated, modalities, schema)
            exact = decode(packet["result"], payload["response_format"]["json_schema"]["schema"])
            artifact = dict(case=case, description=description, source=filename, evidence=packet["images"],
                            model=settings.reasoner_version, exact=exact, rubric=result)
            (target / f"case-{i:02d}.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
            print(json.dumps({"case": description, "status": result.get("status"),
                              "valid": result["valid"], "parsed": result.get("parsed")}), flush=True)
    finally:
        reasoner.close()


if __name__ == "__main__":
    main()
