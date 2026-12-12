"""Audit and compact one isolated Phase 2 copy without changing any benchmark database."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from backend.config import DATA_ROOT, ROOT, Settings
from backend.encoder import ClipEncoder
from backend.media import thumbnail
from backend.retrieval import retrieve
from backend.store import Store
from scripts.phase2_diagnostics import clone_index

DATA = DATA_ROOT / "phase3/storage-audit"
STATEMENTS = {
    "image_jpeg": ("image", "jpeg"),
    "embedding_blob": ("embedding", "vector"),
    "observation_json": ("observation", "body"),
    "summary_json": ("summary", "body"),
    "verification_json": ("verification", "body"),
    "investigation_json": ("investigation", "body"),
    "event_json": ("event", "body"),
    "transcript_text": ("transcript", "text"),
}
QUERIES = ["Where are the red flowers?", "Show the deer in the field.", "When does the inventory open?"]


def wal_size(path):
    wal = path.with_name(path.name + "-wal")
    return wal.stat().st_size if wal.exists() else 0


def checkpoint(path):
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        db.execute("VACUUM")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


def audit(store, sid, encoder):
    with store.connect() as db:
        payload = {name: db.execute(
            f"SELECT COUNT(*),COALESCE(SUM(length(CAST({field} AS BLOB))),0) FROM {table}"
        ).fetchone() for name, (table, field) in STATEMENTS.items()}
        digest = sha256()
        for row in db.execute("SELECT id,time,pts,time_base,image,flags FROM frame ORDER BY id"):
            digest.update(repr(tuple(row)).encode())
        before = {}
        source = store.source(sid)
        for query in QUERIES:
            candidates, _ = retrieve(db, source, encoder, query)
            before[query] = [[item["start"], item["end"]] for item in candidates]
        try:
            pages = dict(db.execute("SELECT name,SUM(pgsize) FROM dbstat GROUP BY name"))
        except sqlite3.OperationalError:
            pages = None
        counts = dict(db.execute("SELECT dtype,COUNT(*) FROM embedding GROUP BY dtype"))
        frame_count = db.execute("SELECT COUNT(*) FROM frame").fetchone()[0]
    return dict(database_bytes=store.path.stat().st_size, wal_bytes=wal_size(store.path),
                payload={name: {"rows": row[0], "bytes": row[1]} for name, row in payload.items()},
                sqlite_page_bytes=pages, source_frames=frame_count, frame_reference_digest=digest.hexdigest(),
                embeddings_by_type=counts, shortlist=before)


def compact(store):
    peak = 0
    started = perf_counter()
    with store.connect() as db:
        db.execute("PRAGMA wal_autocheckpoint=0")
        while images := db.execute("SELECT hash,jpeg FROM image WHERE is_thumbnail=0 LIMIT 128").fetchall():
            db.executemany("UPDATE image SET jpeg=?,is_thumbnail=1 WHERE hash=?",
                           [(thumbnail(row["jpeg"]), row["hash"]) for row in images])
            db.commit()
            peak = max(peak, wal_size(store.path))
        while vectors := db.execute("SELECT image,model,vector FROM embedding WHERE dtype='f32' LIMIT 256").fetchall():
            db.executemany("UPDATE embedding SET vector=?,dtype='f16' WHERE image=? AND model=?",
                           [(np.frombuffer(row["vector"], dtype="<f4").astype("<f2").tobytes(),
                             row["image"], row["model"]) for row in vectors])
            db.commit()
            peak = max(peak, wal_size(store.path))
    return {"manual_checkpoint_wal_peak_bytes": peak, "compaction_seconds": perf_counter() - started}


def main():
    DATA.mkdir(parents=True, exist_ok=False)
    baseline = DATA / "original-format.sqlite3"
    clone_index(DATA_ROOT / "phase2/working.sqlite3", baseline)
    store = Store(baseline)
    sid = next(row["id"] for row in store.sources() if Path(row["path"]).name == "pilot-her-5m.mp4")
    with store.connect() as db:
        db.execute("DELETE FROM search WHERE source<>?", (sid,))
        db.execute("DELETE FROM source WHERE id<>?", (sid,))
        db.execute("DELETE FROM embedding WHERE image NOT IN (SELECT image FROM frame)")
        db.execute("DELETE FROM image WHERE hash NOT IN (SELECT image FROM frame)")
    checkpoint(baseline)
    encoder = ClipEncoder(Settings.environment().clip_cache)
    before = audit(store, sid, encoder)
    target = DATA / "compact-format.sqlite3"
    clone_index(baseline, target)
    optimized = Store(target)
    operation = compact(optimized)
    checkpoint(target)
    after = audit(optimized, sid, encoder)
    if before["frame_reference_digest"] != after["frame_reference_digest"]:
        raise RuntimeError("Compaction changed evidence references.")
    comparison = dict(before=before, after=after, operation=operation,
                      volume_reduction=1 - after["database_bytes"] / before["database_bytes"],
                      same_shortlist_order={query: before["shortlist"][query] == after["shortlist"][query]
                                            for query in QUERIES})
    (DATA / "results.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in comparison.items() if k not in {"before", "after"}}))
    for label, item in (("before", before), ("after", after)):
        print(json.dumps(dict(state=label, database_bytes=item["database_bytes"],
                              wal_bytes=item["wal_bytes"], payload=item["payload"])), flush=True)


if __name__ == "__main__":
    main()
