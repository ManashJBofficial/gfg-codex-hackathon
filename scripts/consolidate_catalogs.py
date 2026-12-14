"""Merge local SQLite catalogs without probing media, generating evidence or copying consent."""
import argparse
from contextlib import closing
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import key
from backend.runtime import workspace_owner
from backend.store import Store


TABLES = (
    "source", "project", "project_video", "chunk", "image", "embedding", "frame", "screen_text",
    "semantic_evidence", "transcript", "audio_chunk", "speech_checkpoint", "ingestion_job",
    "transcript_embedding", "multimodal", "observation", "observation_embedding", "summary", "event",
    "verification", "investigation", "overview", "knowledge_source", "knowledge_item", "knowledge_term",
    "project_knowledge_seen", "project_relation", "project_order_dirty", "project_order_cursor",
    "project_knowledge_summary", "conversation", "conversation_turn", "screen_text_sample",
    "native_ocr_checkpoint", "knowledge_dirty", "project_knowledge_dirty",
)
OMITTED = {"dashboard_migration", "consent", "workspace_cloud_consent", "provider_request", "provider_account",
           "conversational_cache", "application_setup"}
OPTIONAL = ("conversation_stream_request", "conversation_failure_diagnostics")
ACTIVE = ("queued", "running", "pausing", "canceling", "rate_limited", "retry_pending")
FTS = "text,kind,source,ref,start,end"


def uri(path):
    return path.as_uri() + "?mode=ro"


def quoted(name):
    return '"' + name.replace('"', '""') + '"'


def verify(db, schema):
    if db.execute(f"PRAGMA {schema}.integrity_check").fetchone()[0] != "ok":
        raise ValueError(f"SQLite integrity check failed for {schema}.")
    if db.execute(f"PRAGMA {schema}.foreign_key_check").fetchone():
        raise ValueError(f"Foreign-key check failed for {schema}.")
    if db.execute(f"""SELECT 1 FROM {schema}.search t
                      WHERE NOT EXISTS (SELECT 1 FROM {schema}.source s WHERE s.id=t.source) LIMIT 1""").fetchone():
        raise ValueError(f"Orphaned search records in {schema}.")
    for kind in ("transcript", "observation", "event"):
        if db.execute(f"""SELECT 1 FROM {schema}.search t WHERE t.kind=?
                          AND NOT EXISTS (SELECT 1 FROM {schema}.{kind} e
                                          WHERE e.id=t.ref AND e.source=t.source) LIMIT 1""", (kind,)).fetchone():
            raise ValueError(f"Orphaned {kind} search references in {schema}.")


def sqlite_backup(source, destination):
    with destination.open("xb"):
        pass
    with closing(sqlite3.connect(uri(source), uri=True)) as original, closing(sqlite3.connect(destination)) as copy:
        original.backup(copy)
        verify(copy, "main")


def columns(db, schema, table):
    return {row[1]: row[5] for row in db.execute(f"PRAGMA {schema}.table_info({quoted(table)})")}


def identity_maps(db, catalog, label, changes):
    db.execute("CREATE TEMP TABLE project_map(old TEXT PRIMARY KEY,new TEXT UNIQUE NOT NULL,name TEXT NOT NULL)")
    db.execute("CREATE TEMP TABLE conversation_map(old TEXT PRIMARY KEY,new TEXT UNIQUE NOT NULL)")
    for project in db.execute(f"SELECT * FROM {catalog}.project ORDER BY id").fetchall():
        old = project["id"]
        new, name = old, project["name"]
        if old == "library":
            new, name = key("catalog-library", label), f"{label.title()} Library"
        elif seen := db.execute("SELECT * FROM main.project WHERE id=?", (old,)).fetchone():
            memberships = "SELECT source,position,recorded_on,explicitly_ordered FROM {}.project_video WHERE project=? ORDER BY source"
            a = db.execute(memberships.format("main"), (old,)).fetchall()
            b = db.execute(memberships.format(catalog), (old,)).fetchall()
            if dict(seen) != dict(project) or a != b:
                new = key("catalog-project", label, old)
        db.execute("INSERT INTO project_map VALUES (?,?,?)", (old, new, name))
        if old != new:
            changes["projects"][old] = new

    for conversation in db.execute(f"SELECT * FROM {catalog}.conversation ORDER BY id").fetchall():
        old = new = conversation["id"]
        project = db.execute("SELECT new FROM project_map WHERE old=?", (conversation["project"],)).fetchone()[0]
        if seen := db.execute("SELECT * FROM main.conversation WHERE id=?", (old,)).fetchone():
            turns = "SELECT * FROM {}.conversation_turn WHERE conversation=? ORDER BY turn"
            a = db.execute(turns.format("main"), (old,)).fetchall()
            b = db.execute(turns.format(catalog), (old,)).fetchall()
            if dict(seen) != (dict(conversation) | {"project": project}) or a != b:
                new = key("catalog-conversation", label, old)
        db.execute("INSERT INTO conversation_map VALUES (?,?)", (old, new))
        if old != new:
            changes["conversations"][old] = new


def copy_table(db, catalog, table):
    metadata = columns(db, "main", table)
    if not metadata or metadata != columns(db, catalog, table):
        raise ValueError(f"Catalog table {table} does not match the current schema.")
    if table == "project":
        overrides = {"id": "p.new", "name": "p.name"}
        join = " JOIN project_map p ON p.old=s.id"
    elif table == "conversation":
        overrides = {"id": "c.new", "project": "p.new"}
        join = " JOIN project_map p ON p.old=s.project JOIN conversation_map c ON c.old=s.id"
    elif table == "conversation_turn":
        overrides = {"conversation": "c.new"}
        join = " JOIN conversation_map c ON c.old=s.conversation"
    elif table == "conversation_stream_request":
        overrides = {"conversation": "c.new",
                     "state": "CASE WHEN s.state='running' THEN 'interrupted' ELSE s.state END"}
        join = " JOIN conversation_map c ON c.old=s.conversation"
    elif table == "conversation_failure_diagnostics":
        overrides = {"conversation": "c.new"}
        join = " JOIN conversation_map c ON c.old=s.conversation"
    elif "project" in metadata:
        overrides = {"project": "p.new"}
        join = " JOIN project_map p ON p.old=s.project"
    elif table == "ingestion_job":
        active = "s.state IN (" + ",".join("'" + state + "'" for state in ACTIVE) + ")"
        overrides = {"state": f"CASE WHEN {active} THEN 'paused' ELSE s.state END",
                     "active_since": f"CASE WHEN {active} THEN NULL ELSE s.active_since END",
                     "retry_at": f"CASE WHEN {active} THEN NULL ELSE s.retry_at END"}
        join = ""
    else:
        overrides, join = {}, ""
    fields = [quoted(name) for name in metadata]
    keys = [quoted(name) for name, order in metadata.items() if order]
    if not keys:
        raise ValueError(f"Cannot merge {table} without a primary key.")
    projections = ", ".join(f"{overrides.get(name, 's.' + quoted(name))} AS {quoted(name)}" for name in metadata)
    matching = " AND ".join(f"d.{name} IS a.{name}" for name in keys)
    changed = " OR ".join(f"d.{name} IS NOT a.{name}" for name in fields if name not in keys)
    qualified = quoted(table)
    source = f"(SELECT {projections} FROM {catalog}.{qualified} s{join})"
    if changed and db.execute(f"""SELECT 1 FROM {source} a JOIN main.{qualified} d
                                  ON {matching} WHERE {changed} LIMIT 1""").fetchone():
        raise ValueError(f"Conflicting records in {table}. The destination was left unchanged.")
    return db.execute(f"""INSERT INTO main.{qualified} ({', '.join(fields)})
                          SELECT {', '.join('a.' + field for field in fields)} FROM {source} a
                          WHERE NOT EXISTS (SELECT 1 FROM main.{qualified} d WHERE {matching})""").rowcount


def restore_dirty_flags(db, catalog):
    # Membership and evidence triggers conservatively mark new items dirty.
    # Only clear those synthetic flags when the imported projection was already clean.
    db.execute(f"""DELETE FROM main.knowledge_dirty WHERE source IN (
        SELECT id FROM {catalog}.source EXCEPT SELECT id FROM original_sources)
        AND source IN (SELECT source FROM {catalog}.knowledge_source)
        AND source NOT IN (SELECT source FROM {catalog}.knowledge_dirty)""")
    db.execute(f"""DELETE FROM main.project_knowledge_dirty WHERE project IN (
        SELECT new FROM project_map EXCEPT SELECT id FROM original_projects)
        AND project IN (SELECT new FROM project_map JOIN {catalog}.project_knowledge_summary ON project=old)
        AND project NOT IN (SELECT new FROM project_map JOIN {catalog}.project_knowledge_dirty ON project=old)""")


def merge(db, catalog, label, source):
    receipt = "catalog-import-v1/" + key(label, str(source))
    if db.execute("SELECT 1 FROM dashboard_migration WHERE name=?", (receipt,)).fetchone():
        return {"catalog": label, "state": "already_imported"}
    verify(db, catalog)
    actual = {row[0] for row in db.execute(f"SELECT name FROM {catalog}.sqlite_schema WHERE type='table'")}
    allowed = set(TABLES + OPTIONAL) | OMITTED | {"search", "search_config", "search_content", "search_data",
                                      "search_docsize", "search_idx", "sqlite_sequence"}
    if actual - allowed:
        raise ValueError(f"Unrecognized catalog tables: {', '.join(sorted(actual - allowed))}.")
    for other in ("main", catalog):
        duplicate = db.execute(f"""SELECT a.id,d.id FROM {catalog}.source a JOIN {other}.source d ON
             a.id<>d.id AND (a.fingerprint=d.fingerprint OR a.path=d.path COLLATE NOCASE) LIMIT 1""").fetchone()
        if duplicate:
            raise ValueError(f"A recording fingerprint or path is shared by different source IDs in {label}: "
                             f"{duplicate[0]} and {duplicate[1]}. Resolve the duplicate identities before importing.")
    changes = {"projects": {}, "conversations": {}}
    identity_maps(db, catalog, label, changes)
    db.execute("CREATE TEMP TABLE original_sources AS SELECT id FROM main.source")
    db.execute("CREATE TEMP TABLE original_projects AS SELECT id FROM main.project")
    counts = {table: copy_table(db, catalog, table) for table in TABLES}
    for table in OPTIONAL:
        if table in actual:
            counts[table] = copy_table(db, catalog, table)
    counts["unmanaged_jobs_paused"] = db.execute(f"""INSERT INTO main.ingestion_job (source,state,updated)
        SELECT s.id,'paused',? FROM {catalog}.source s WHERE s.status IN ('queued','indexing')
        AND NOT EXISTS (SELECT 1 FROM original_sources o WHERE o.id=s.id)
        AND NOT EXISTS (SELECT 1 FROM main.ingestion_job j WHERE j.source=s.id)""", (time(),)).rowcount
    counts["search"] = db.execute(f"""INSERT INTO main.search ({FTS}) SELECT {FTS} FROM {catalog}.search
                                    EXCEPT SELECT {FTS} FROM main.search""").rowcount
    restore_dirty_flags(db, catalog)
    for name in ("project_map", "conversation_map", "original_sources", "original_projects"):
        db.execute(f"DROP TABLE temp.{name}")
    db.execute("INSERT INTO main.dashboard_migration VALUES (?)", (receipt,))
    return {"catalog": label, "state": "merged", "inserted": counts, "remapped": changes}


def apply_catalogs(destination, catalogs):
    if not destination.exists():
        Store(destination)
    with closing(sqlite3.connect(destination, timeout=10, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        # Attach all input catalogs before starting one destination transaction.
        for index, (_, source) in enumerate(catalogs):
            db.execute(f"ATTACH DATABASE ? AS raw{index}", (uri(source),))
        with db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM main.workspace_cloud_consent WHERE json_array_length(modalities) > 0").fetchone():
                raise ValueError("Revoke the destination workspace grant before importing recordings.")
            results = [merge(db, f"raw{index}", label, source)
                       for index, (label, source) in enumerate(catalogs)]
            db.execute("INSERT INTO main.search(search) VALUES ('integrity-check')")
            verify(db, "main")
    return results


def consolidate(destination, catalogs, *, apply=False, backup_dir=None):
    destination = destination.resolve()
    catalogs = [(label, path.resolve(strict=True)) for label, path in catalogs]
    paths = [path for _, path in catalogs]
    if any(not path.is_file() for path in paths):
        raise ValueError("Each catalog must be a SQLite file.")
    if any(path == destination or destination.exists() and path.samefile(destination) for path in paths):
        raise ValueError("The destination must be different from the original catalogs.")
    if any(a.samefile(b) for i, a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError("Select distinct original catalogs.")
    if not apply:
        scratch = ROOT / "runtime" / "consolidation"
        scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="catalog-dry-run-", dir=scratch) as temporary:
            trial = Path(temporary) / "library.sqlite3"
            if destination.exists():
                sqlite_backup(destination, trial)
            return {"mode": "dry-run", "catalogs": apply_catalogs(trial, catalogs)}
    with workspace_owner(destination):
        backup = None
        if destination.exists():
            folder = backup_dir or destination.parent.parent / "consolidation"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            backup = folder / f"{destination.stem}-{stamp}.sqlite3"
            sqlite_backup(destination, backup)
        return {"mode": "apply", "backup": str(backup) if backup else None,
                "catalogs": apply_catalogs(destination, catalogs)}


def main():
    workspaces = ROOT / "runtime" / "workspaces"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--series", type=Path, default=workspaces / "series.sqlite3")
    cli.add_argument("--roundtable", type=Path, default=workspaces / "roundtable.sqlite3")
    cli.add_argument("--destination", type=Path, default=workspaces / "library.sqlite3")
    cli.add_argument("--backup-dir", type=Path)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--apply", action="store_true")
    args = cli.parse_args()
    try:
        report = consolidate(args.destination, [("series", args.series), ("roundtable", args.roundtable)],
                             apply=args.apply, backup_dir=args.backup_dir)
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        print(f"Catalog consolidation stopped. {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
