"""Transactional timeline and source-revision-scoped retrieval."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sqlite3

from .media import digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
 id TEXT, revision TEXT, metadata TEXT NOT NULL, PRIMARY KEY(id, revision)
);
CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY, asset TEXT NOT NULL, revision TEXT NOT NULL, configuration TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
 job TEXT, start INTEGER, end INTEGER NOT NULL, PRIMARY KEY(job, start)
);
CREATE TABLE IF NOT EXISTS evidence (
 id TEXT PRIMARY KEY, asset TEXT NOT NULL, revision TEXT NOT NULL, kind TEXT NOT NULL,
 stream INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
 text TEXT NOT NULL, details TEXT NOT NULL, CHECK(start >= 0 AND end > start)
);
CREATE TABLE IF NOT EXISTS membership (
 job TEXT NOT NULL, evidence TEXT NOT NULL, PRIMARY KEY(job, evidence)
);
CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(id UNINDEXED, text);
CREATE TABLE IF NOT EXISTS embeddings (
 evidence TEXT, model TEXT, vector BLOB NOT NULL, PRIMARY KEY(evidence, model)
);
CREATE TABLE IF NOT EXISTS event_revisions (
 id TEXT PRIMARY KEY, lineage TEXT NOT NULL, job TEXT NOT NULL, packet TEXT NOT NULL,
 start INTEGER NOT NULL, end INTEGER NOT NULL, description TEXT NOT NULL, evidence TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bookmarks (
 lineage TEXT PRIMARY KEY, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verification (
 event TEXT, claim TEXT, verdict TEXT NOT NULL, PRIMARY KEY(event, claim)
);
"""

@contextmanager
def connect(path):
    path = Path(path).resolve()
    workspace = Path(os.getenv(
        "VIDEO_DATA_DIR",
        Path(__file__).resolve().parents[3] / "runtime",
    )).resolve()
    if not path.is_relative_to(workspace):
        raise ValueError("Database output must be inside the configured runtime directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        with con:
            yield con
    finally:
        con.close()

def job_for(con, asset, configuration):
    job = digest([asset.id, asset.revision, configuration])
    con.execute("INSERT OR REPLACE INTO assets VALUES (?,?,?)",
                (asset.id, asset.revision, json.dumps(asdict(asset))))
    con.execute("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?)",
                (job, asset.id, asset.revision, json.dumps(configuration)))
    return job

def record(asset, kind, stream, start, end, text="", details=None):
    if not 0 <= start < end <= asset.duration:
        raise ValueError(f"Invalid evidence interval: {start} to {end}")
    body = (asset.id, asset.revision, kind, stream, start, end, text, details or {})
    return (digest(body), *body[:-1], json.dumps(body[-1], sort_keys=True))

def commit_chunk(con, job, start, end, records):
    with con:
        for row in records:
            created = con.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", row)
            if created.rowcount and row[7]:
                con.execute("INSERT INTO lexical VALUES (?,?)", (row[0], row[7]))
            con.execute("INSERT OR IGNORE INTO membership VALUES (?,?)", (job, row[0]))
        con.execute("INSERT OR IGNORE INTO chunks VALUES (?,?,?)", (job, start, end))

def timeline(con, job, start, end, kind=None):
    return con.execute(
        """SELECT e.* FROM evidence e JOIN membership m ON e.id=m.evidence
        WHERE m.job=? AND e.start<? AND e.end>? AND (? IS NULL OR e.kind=?)
        ORDER BY e.start,e.stream,e.id""", (job, end, start, kind, kind)
    )

def lexical(con, job, query, limit=10, exact=False):
    tokens = re.findall(r"[^\W_]+", query, re.UNICODE)
    if not tokens:
        return []
    expression = '"' + " ".join(tokens) + '"' if exact else " OR ".join(f'"{t}"' for t in tokens)
    return con.execute(
        """SELECT e.*, bm25(lexical) AS score FROM lexical
        JOIN membership m ON m.evidence=lexical.id JOIN evidence e ON e.id=lexical.id
        WHERE lexical MATCH ? AND m.job=? ORDER BY score,e.start,e.id LIMIT ?""",
        (expression, job, limit)
    ).fetchall()
