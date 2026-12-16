"""Revalidate selected evidence against the SQLite snapshot that preceded retrieval."""
from pathlib import Path

from .config import key
from .conversations import TurnChanged, coverage_snapshot
from .evidence import evidence_record


class EvidenceContractError(RuntimeError):
    pass


def source_identity(row):
    sid = row.get("video_id") if isinstance(row, dict) else None
    if not sid or not row.get("id"):
        raise EvidenceContractError("Selected evidence is missing its recording or evidence identity.")
    return sid


def scope_snapshot(db, project, ids):
    return coverage_snapshot(db, dict(project=project, scope="project" if ids is None else "selected",
                                      video_ids=ids or []))["material"]


def original_stats(db, ids):
    assets = dict.fromkeys(ids)
    for sid in assets:
        row = db.execute("SELECT path FROM source WHERE id=?", (sid,)).fetchone()
        if row:
            try:
                stat = Path(row["path"]).stat()
                assets[sid] = (stat.st_size, stat.st_mtime_ns)
            except (OSError, ValueError):
                pass
    return assets


def evidence_signature(db, rows):
    refs, records, episode_spans = set(), set(), set()
    for row in rows:
        sid = source_identity(row)
        records.add((sid, row["id"]))
        refs.update((sid, ref["kind"], ref["id"]) for ref in row.get("evidence", []))
        records.update((sid, unit["id"]) for unit in row.get("support_units", []))
        if "episode_start" in row:
            episode_spans.add((sid, row["episode_start"]))
    support = []
    for sid, kind, ref in sorted(refs):
        record = evidence_record(db, sid, ref, kind=kind)
        if kind == "frame" and record:
            record["asset"] = db.execute("SELECT image FROM frame WHERE source=? AND id=?", (sid, ref)).fetchone()[0]
        support.append(record)
    for sid, ref in sorted(records):
        for table in ("observation", "event", "transcript"):
            record = db.execute(f"SELECT * FROM {table} WHERE source=? AND id=?", (sid, ref)).fetchone()
            if record is not None:
                support.append([table, dict(record)])
    for sid, start in sorted(episode_spans):
        row = db.execute("""SELECT e.value FROM multimodal m JOIN source s ON s.id=m.source
            JOIN json_each(m.body,'$.episodes') e WHERE m.source=? AND m.context_key=s.context_version
            AND json_extract(e.value,'$.start')=?""", (sid, start)).fetchone()
        support.append(row[0] if row else None)
    return key(support)


def overview_signature(db, ids, speech):
    results = []
    for sid in ids:
        row = db.execute("""SELECT o.body, json_extract(m.body,'$.overview') FROM source s
            LEFT JOIN overview o ON o.source=s.id AND o.context_key=s.context_version
            LEFT JOIN multimodal m ON m.source=s.id AND m.context_key=s.context_version WHERE s.id=?""",
            (sid,)).fetchone()
        results.append(row[1] if row and speech and row[1] else row[0] if row else None)
    return key(results)


def validator(before, project, ids, rows, whole_ids, speech, authorized, assets):
    scope = scope_snapshot(before, project, ids)
    evidence = evidence_signature(before, rows)
    projected = {}
    for row in rows:
        sid, item = source_identity(row), row["id"]
        record = before.execute("SELECT * FROM knowledge_item WHERE source=? AND id=?", (sid, item)).fetchone()
        if record:
            projected[sid, item] = dict(record)
        elif row.get("origin") and row.get("text"):
            # The local query may build a missing projection from saved evidence.
            projected[sid, item] = dict(text=row["text"], start=row["start"], end=row["end"])
    overview = overview_signature(before, whole_ids, speech)

    def validate(db):
        if scope_snapshot(db, project, ids) != scope:
            raise TurnChanged("The selected recording scope changed while answering. Retry with current evidence.")
        if original_stats(db, assets) != assets:
            raise TurnChanged("An original recording changed while answering. Retry with current evidence.")
        if evidence_signature(db, rows) != evidence or overview_signature(db, whole_ids, speech) != overview:
            raise TurnChanged("The cited evidence changed while answering. Retry with current evidence.")
        for (sid, item), expected in projected.items():
            record = db.execute("SELECT * FROM knowledge_item WHERE source=? AND id=?", (sid, item)).fetchone()
            if not record or any(record[field] != value for field, value in expected.items()):
                raise TurnChanged("The cited knowledge record changed while answering. Retry with current evidence.")
        if authorized and not authorized():
            raise TurnChanged("Cloud authorization changed while answering. Retry with current permissions.")

    return validate
