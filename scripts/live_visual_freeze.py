"""Bounded live verification for the visual freeze. Originals remain local."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, process_time
from unittest.mock import patch

import httpx

from backend.config import DATA_ROOT, ROOT, US, Settings, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION
from backend.engine import Engine
from backend import temporal
from backend.reasoner import ModelError
from diagnose_day7_knowledge import api_key
from evaluate_intelligence import open_snapshot
from evaluate_visual_freeze import match
from live_intelligence_acceptance import Meter, source_for


def run(output, cases, prior):
    output.mkdir(exist_ok=False)
    meter = Meter(output, prior, max_requests=30, max_input=300_000, max_case_requests=4)
    original_frames = temporal.frames
    result = []
    media_us = 0

    def bounded_frames(asset, start, end, *args, **kwargs):
        nonlocal media_us
        permitted = min(end-start, 120*US-media_us)
        if permitted <= 0:
            return
        media_us += permitted
        with closing(original_frames(asset, start, start+permitted, *args, **kwargs)) as generator:
            yield from generator

    try:
        with TemporaryDirectory(prefix="visual-freeze-", dir=DATA_ROOT) as tmp:
            database = Path(tmp)/"snapshot.sqlite3"
            open_snapshot(DATA_ROOT / "phase3/original.sqlite3",database)
            settings = Settings(database=database, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION, api_key=api_key(),
                cloud_enabled=True, cloud_modalities=("context","frames"), auto_index=False, ingest_reasoning=False,
                clip_device="cpu", decode_backend="cpu", audio_device="cpu", query_seconds=15, timeout=14,
                query_workers=1, max_candidates=2, packet_frames=7)
            engine = Engine(settings)
            engine.reasoner._client.close()
            engine.reasoner._client = httpx.Client(transport=meter, trust_env=False, follow_redirects=False,
                                                   timeout=httpx.Timeout(14, connect=8))
            try:
                source = source_for(engine, "day7", None)
                with engine.store.connect() as db:
                    db.execute("DELETE FROM verification WHERE source=?", (source["id"],))
                    db.execute("DELETE FROM investigation WHERE source=?", (source["id"],))
                for case_id, case in cases:
                    meter.case, meter.since = f"v1-visual-{case_id}", len(meter.entries)
                    before, cpu = media_us, process_time()
                    start = perf_counter()
                    query = case["query"]
                    try:
                        with patch.object(temporal, "frames", bounded_frames):
                            answer = engine.ask(source["id"], query, persist=False, transcripts=False, cancelled=Event(),
                                                investigate_visual=True, reason_over_text=False)
                    except (ValueError, ModelError) as error:
                        answer = dict(verdict="insufficient", answer="", error=str(error), checked=[], clips=[], candidates=[])
                    result.append(dict(case=case_id, query=query, split=case["split"], category=case["category"],
                        markers=[dict(at=at, candidate=match(answer["candidates"],at),
                                      displayed=match(answer["clips"],at), displayed_near=match(answer["clips"],at,3))
                                 for at in case["markers"]], result=answer, seconds=round(perf_counter()-start,3),
                        cpu_seconds=round(process_time()-cpu,3), decode_seconds_reserved=(media_us-before)/US,
                        calls=meter.entries[meter.since:]))
                    meter.save()
                    (output/"report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(case_id, answer["verdict"], [r["displayed"] for r in result[-1]["markers"]],
                          len(result[-1]["calls"]), result[-1]["seconds"], flush=True)
            finally:
                engine.close()
    finally:
        meter.transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-live-deepseek", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-ledger", type=Path)
    parser.add_argument("--case", type=int, action="append")
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(DATA_ROOT) or output==DATA_ROOT:
        parser.error("Use a new private directory under runtime/.")
    cases=json.loads((DATA_ROOT / "acceptance/legacy-fixtures/phase3_long_labels.json").read_text(encoding="utf-8"))
    # Test the five shared marker queries first. The relative-context and negative cases remain separate.
    prior = json.loads(args.prior_ledger.read_text(encoding="utf-8")) if args.prior_ledger else []
    run(output, [(i,cases[i]) for i in (args.case or (0,1,3,5,6,4,7))], prior)


if __name__ == "__main__":
    main()
