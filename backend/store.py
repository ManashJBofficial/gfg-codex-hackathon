from contextlib import contextmanager
import json
from pathlib import Path
import re
import sqlite3

from .config import encode, key


def overview_checkpoint_key(version):
    """Derived key storing resumable overview progress in the existing table."""
    return f"{version or ''}:overview-checkpoint"


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("BEGIN IMMEDIATE;\n" + Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
            if not any(row["name"] == "display_name" for row in db.execute("PRAGMA table_info(source)")):
                db.execute("ALTER TABLE source ADD COLUMN display_name TEXT")
            if not any(row["name"] == "reasoning" for row in db.execute("PRAGMA table_info(ingestion_job)")):
                db.execute("ALTER TABLE ingestion_job ADD COLUMN reasoning INTEGER CHECK(reasoning IN (0,1))")
            job_columns = {row["name"] for row in db.execute("PRAGMA table_info(ingestion_job)")}
            for name, type_spec in (("started_at", "REAL"), ("active_since", "REAL"),
                                    ("active_seconds", "REAL NOT NULL DEFAULT 0"),
                                    ("enhanced", "INTEGER NOT NULL DEFAULT 0 CHECK(enhanced IN (0,1))")):
                if name not in job_columns:
                    db.execute(f"ALTER TABLE ingestion_job ADD COLUMN {name} {type_spec}")
            if not any(row["name"] == "request_key" for row in db.execute("PRAGMA table_info(conversation_turn)")):
                db.execute("ALTER TABLE conversation_turn ADD COLUMN request_key TEXT")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS conversation_request ON conversation_turn(conversation,request_key)")
            if not any(row["name"] == "explicitly_ordered" for row in db.execute("PRAGMA table_info(project_video)")):
                db.execute("ALTER TABLE project_video ADD COLUMN explicitly_ordered INTEGER NOT NULL DEFAULT 0 "
                           "CHECK(explicitly_ordered IN (0,1))")
            if db.execute("INSERT OR IGNORE INTO dashboard_migration VALUES ('project_library_v1')").rowcount:
                db.execute("INSERT OR IGNORE INTO project(id,name) VALUES ('library','Library')")
                db.execute("""INSERT OR IGNORE INTO project_video(project,source,position)
                              SELECT 'library',id,ROW_NUMBER() OVER (ORDER BY created,id) FROM source""")
            if not any(row["name"] == "is_thumbnail" for row in db.execute("PRAGMA table_info(image)")):
                db.execute("ALTER TABLE image ADD COLUMN is_thumbnail INTEGER NOT NULL DEFAULT 0")
            if not any(row["name"] == "dtype" for row in db.execute("PRAGMA table_info(embedding)")):
                db.execute("ALTER TABLE embedding ADD COLUMN dtype TEXT NOT NULL DEFAULT 'f32'")
            request_columns = {row["name"] for row in db.execute("PRAGMA table_info(provider_request)")}
            for name, type_spec in (("request_bytes", "INTEGER"), ("latency_ms", "REAL")):
                if name not in request_columns:
                    db.execute(f"ALTER TABLE provider_request ADD COLUMN {name} {type_spec}")

            if not any(row["name"] == "context_key" for row in db.execute("PRAGMA table_info(observation)")):
                db.execute("CREATE TEMP TABLE legacy_observation_vectors AS SELECT * FROM observation_embedding")
                db.execute("DROP TABLE observation_embedding")
                db.execute("""CREATE TABLE observation_new (
                    id TEXT PRIMARY KEY, source TEXT REFERENCES source ON DELETE CASCADE,
                    start INTEGER NOT NULL, end INTEGER NOT NULL, body TEXT NOT NULL, model TEXT NOT NULL,
                    context_key TEXT NOT NULL DEFAULT '', UNIQUE (source, context_key, start))""")
                db.execute("""INSERT INTO observation_new
                    SELECT o.*, COALESCE(s.context_version, '') FROM observation o JOIN source s ON s.id=o.source""")
                db.execute("DROP TABLE observation")
                db.execute("ALTER TABLE observation_new RENAME TO observation")
                db.execute("""CREATE TABLE observation_embedding (
                    observation TEXT REFERENCES observation ON DELETE CASCADE, model TEXT NOT NULL,
                    vector BLOB NOT NULL, PRIMARY KEY (observation, model))""")
                db.execute("INSERT INTO observation_embedding SELECT * FROM legacy_observation_vectors")
                db.execute("DROP TABLE legacy_observation_vectors")
            knowledge_triggers(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def source(self, source_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM source WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise KeyError("Video is not registered.")
        return dict(row)

    def sources(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM source ORDER BY created DESC, id")]

    def set_workspace_cloud_consent(self, settings, modalities=None, *, seed=False):
        modalities = settings.cloud_modalities if modalities is None else modalities
        conflict = "IGNORE" if seed else "REPLACE"
        with self.connect() as db:
            db.execute(f"""INSERT OR {conflict} INTO workspace_cloud_consent
                (slot,provider,endpoint,model,version,modalities) VALUES (1,?,?,?,?,?)""",
                       (settings.provider, settings.reasoner_url.rstrip("/"), settings.reasoner_model,
                        settings.reasoner_version, encode(sorted(set(modalities)))))

    def update(self, source_id, **fields):
        with self.connect() as db:
            update_source(db, source_id, **fields)

    def view(self, source_id):
        source = self.source(source_id)
        with self.connect() as db:
            visual = db.execute(
                """SELECT COALESCE(SUM(end-start), 0), COALESCE(SUM(anchors), 0),
                   COALESCE(SUM(changes), 0), COALESCE(SUM(elapsed), 0)
                   FROM chunk WHERE source=?""", (source_id,)
            ).fetchone()
            context = db.execute(
                """SELECT COUNT(*), COALESCE(SUM(end-start), 0) FROM observation
                   WHERE source=? AND context_key=?""", (source_id, source["context_version"] or "")
            ).fetchone()
            root = db.execute(
                "SELECT * FROM summary WHERE source=? AND root=1", (source_id,)
            ).fetchone()
            speech = db.execute("SELECT COUNT(*) FROM transcript WHERE source=?", (source_id,)).fetchone()
            playback = db.execute(
                "SELECT MIN(time) AS first, MAX(time) AS last FROM frame WHERE source=? AND flags>0",
                (source_id,)
            ).fetchone()
            poster = db.execute(
                "SELECT id FROM frame WHERE source=? AND time=? AND flags>0 ORDER BY id LIMIT 1",
                (source_id, playback["first"]),
            ).fetchone() if playback["first"] is not None else None
        source["filename"] = Path(source["path"]).name
        source["streams"] = json.loads(source["streams"])
        source["coverage"] = dict(
            indexed_us=visual[0], anchors=visual[1], changes=visual[2], visual_seconds=visual[3],
            observation_count=context[0], observed_us=context[1], transcript_segments=speech[0],
            first_frame_us=playback["first"], last_frame_us=playback["last"],
            thumbnail_id=poster["id"] if poster else None,
        )
        source["search_ready"] = visual[1] + visual[2] > 0
        source["context_ready"] = source["context_status"] == "complete"
        source["summary"] = unpack_body(root) if root else None
        return source

    def multimodal(self, source_id, version):
        with self.connect() as db:
            row = db.execute("SELECT body FROM multimodal WHERE source=? AND context_key=?",
                             (source_id, version)).fetchone()
        return json.loads(row["body"]) if row else None

    def save_multimodal(self, source, body):
        with self.connect() as db:
            changed = db.execute("""INSERT INTO multimodal VALUES (?,?,?)
                ON CONFLICT(source,context_key) DO UPDATE SET body=excluded.body WHERE body<>excluded.body""",
                                 (source["id"], source["context_version"], encode(body)))
            if changed.rowcount:
                revise(db, source["id"])

    def overview(self, source_id, version):
        with self.connect() as db:
            row = db.execute("SELECT body FROM overview WHERE source=? AND context_key=?",
                             (source_id, version)).fetchone()
        if not row:
            return None
        overview = json.loads(row["body"])
        # This saved artifact is built only from visual observations. Old
        # generated text sometimes inferred recording-wide transcription status.
        untranscribed = re.compile(
            r"\b(?:no transcripts?|no transcription|(?:speech|dialogue|audio)(?: content)?"
            r"\s+(?:(?:is|was|were|has been)\s+)?(?:not|never)\s+(?:been\s+)?transcribed"
            r"|(?:speech|dialogue|audio)(?: content)?\s+(?:was|is)\s+untranscribed)\b", re.I)
        for name in ("overview", "uncertainty"):
            if isinstance(overview.get(name), str):
                overview[name] = " ".join(sentence for sentence in re.split(r"(?<=[.!?])\s+", overview[name])
                                          if not untranscribed.search(sentence))
        if isinstance(overview.get("uncertainties"), list):
            overview["uncertainties"] = [item for item in overview["uncertainties"] if not untranscribed.search(item)]
        return overview | {"basis": "visual"}

    def overview_checkpoint(self, source_id, version):
        with self.connect() as db:
            row = db.execute("SELECT body FROM overview WHERE source=? AND context_key=?",
                             (source_id, overview_checkpoint_key(version))).fetchone()
        return json.loads(row["body"]) if row else None

    def save_overview_checkpoint(self, source_id, version, body):
        checkpoint_key = overview_checkpoint_key(version)
        with self.connect() as db:
            db.execute("""INSERT INTO overview VALUES (?,?,?)
                ON CONFLICT(source,context_key) DO UPDATE SET body=excluded.body WHERE body<>excluded.body""",
                       (source_id, checkpoint_key, encode(body)))
            # A new context version must not accumulate stale partial checkpoints.
            db.execute("DELETE FROM overview WHERE source=? AND context_key LIKE '%:overview-checkpoint' "
                       "AND context_key<>?", (source_id, checkpoint_key))

    def save_overview(self, source_id, version, body, *, summary=None):
        with self.connect() as db:
            changed = db.execute("""INSERT INTO overview VALUES (?,?,?)
                ON CONFLICT(source,context_key) DO UPDATE SET body=excluded.body WHERE body<>excluded.body""",
                                 (source_id, version, encode(body)))
            if changed.rowcount:
                revise(db, source_id)
            if summary is not None and not db.execute(
                "SELECT 1 FROM summary WHERE source=? AND root=1", (source_id,)
            ).fetchone():
                end = body["chapters"][-1]["end"]
                db.execute("""INSERT INTO summary VALUES (?,?,?,?,?,?,?,?)
                              ON CONFLICT(id) DO UPDATE SET body=excluded.body,root=1""",
                           (key(source_id, version, "structured-overview"), source_id, 1, 0, end,
                            encode(summary), 1, end))
            db.execute("DELETE FROM overview WHERE source=? AND context_key=?",
                       (source_id, overview_checkpoint_key(version)))

    def semantic_usage(self, source_id, version):
        with self.connect() as db:
            row = db.execute("""WITH records AS (
                SELECT body FROM observation WHERE source=? AND context_key=?
                UNION ALL SELECT body FROM summary WHERE source=?
                  AND json_extract(body, '$.context_key')=?
            )
            SELECT COUNT(c.value) AS calls,
              COALESCE(SUM(json_extract(c.value, '$.usage.prompt_tokens')), 0) AS input_tokens,
              COALESCE(SUM(json_extract(c.value, '$.usage.completion_tokens')), 0) AS output_tokens
            FROM records JOIN json_each(records.body, '$.processing.model_calls') AS c""",
                             (source_id, version, source_id, version)).fetchone()
        return dict(row)

    def observations(self, source_id, *, limit=-1, offset=0):
        with self.connect() as db:
            return [unpack_body(row) for row in db.execute(
                """SELECT o.* FROM observation o JOIN source s ON s.id=o.source
                   WHERE o.source=? AND o.context_key=COALESCE(s.context_version, '') ORDER BY o.start,o.id
                   LIMIT ? OFFSET ?""", (source_id, limit, offset)
            )]

    def summaries(self, source_id):
        with self.connect() as db:
            return [unpack_body(row) for row in db.execute(
                "SELECT * FROM summary WHERE source=? ORDER BY level, start", (source_id,)
            )]


def update_source(db, source_id, **fields):
    columns = ", ".join(f"{name}=?" for name in fields)
    db.execute(f"UPDATE source SET {columns} WHERE id=?", (*fields.values(), source_id))


def knowledge_triggers(db):
    # Queue invalidation in the same transaction as the producing stage.
    upgrade = db.execute("INSERT OR IGNORE INTO dashboard_migration VALUES ('knowledge_trigger_guard_v2')").rowcount
    for table in ("observation", "transcript", "event", "multimodal", "overview", "summary", "frame"):
        for event, record in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
            if table == "frame" and event != "DELETE":
                continue
            name = f"knowledge_{table}_{event.lower()}"
            if upgrade:
                db.execute(f"DROP TRIGGER IF EXISTS {name}")
            # SQLite can apply a caller's conflict policy to trigger inserts.
            # A guarded insert also works inside an outer UPSERT.
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS {name}
                           AFTER {event} ON {table} WHEN EXISTS (SELECT 1 FROM source WHERE id={record}.source)
                           BEGIN INSERT INTO knowledge_dirty SELECT {record}.source
                             WHERE NOT EXISTS(SELECT 1 FROM knowledge_dirty WHERE source={record}.source); END""")
    if upgrade:
        db.execute("DROP TRIGGER IF EXISTS knowledge_active_context")
        db.execute("DROP TRIGGER IF EXISTS knowledge_recording_order")
    db.execute("""CREATE TRIGGER IF NOT EXISTS knowledge_active_context AFTER UPDATE OF context_version ON source
                  WHEN OLD.context_version IS NOT NEW.context_version
                  BEGIN INSERT INTO knowledge_dirty SELECT NEW.id
                    WHERE NOT EXISTS(SELECT 1 FROM knowledge_dirty WHERE source=NEW.id); END""")
    for event, record in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
        name = f"knowledge_members_{event.lower()}"
        if upgrade:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS {name}
                       AFTER {event} ON project_video
                       WHEN EXISTS (SELECT 1 FROM project WHERE id={record}.project)
                       BEGIN INSERT INTO project_knowledge_dirty SELECT {record}.project
                         WHERE NOT EXISTS(SELECT 1 FROM project_knowledge_dirty WHERE project={record}.project); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS knowledge_recording_order
                  AFTER UPDATE OF position,recorded_on,explicitly_ordered ON project_video
                  WHEN OLD.position<>NEW.position OR OLD.recorded_on IS NOT NEW.recorded_on
                       OR OLD.explicitly_ordered<>NEW.explicitly_ordered
                  BEGIN INSERT INTO project_order_dirty SELECT NEW.project,NEW.source
                    WHERE NOT EXISTS(SELECT 1 FROM project_order_dirty WHERE project=NEW.project AND source=NEW.source); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS knowledge_order_cursor_reset
                  AFTER UPDATE OF position,recorded_on,explicitly_ordered ON project_video
                  WHEN OLD.position<>NEW.position OR OLD.recorded_on IS NOT NEW.recorded_on
                       OR OLD.explicitly_ordered<>NEW.explicitly_ordered
                  BEGIN DELETE FROM project_order_cursor WHERE project=NEW.project; END""")


def revise(db, source_id):
    db.execute("UPDATE source SET revision=revision+1 WHERE id=?", (source_id,))


def add_text(db, kind, source, ref, start, end, text):
    db.execute("INSERT INTO search VALUES (?,?,?,?,?,?)", (text, kind, source, ref, start, end))


def summary_text(value):
    text = value.strip()
    if len(value) >= 435 and not text.endswith((".", "!", "?", "。", "！", "？")):
        sentences = list(re.finditer(r"[.!?。！？](?=\s|$)", text))
        text = text[:sentences[-1].end()] if sentences else text.rsplit(" ", 1)[0] + "…"
    return text


def unpack_body(row):
    data = dict(row)
    body = json.loads(data["body"])
    if "summary" in body:
        body["summary"] = summary_text(body["summary"])
    data["body"] = body
    return data


def save_frames(db, source, frames, vectors=None, thumbnails=None):
    from .media import thumbnail

    vectors = vectors or {}
    thumbnails = thumbnails or {}
    for frame in frames:
        if not db.execute("SELECT 1 FROM image WHERE hash=?", (frame.image,)).fetchone():
            db.execute("INSERT OR IGNORE INTO image (hash,jpeg,is_thumbnail) VALUES (?,?,1)",
                       (frame.image, thumbnails.get(frame.image) or thumbnail(frame.jpeg)))
        if frame.image in vectors:
            db.execute("INSERT OR IGNORE INTO embedding (image,model,vector,dtype) VALUES (?,?,?,'f16')",
                       (frame.image, source["encoder"], vectors[frame.image]))
        db.execute(
            """INSERT INTO frame VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET flags=frame.flags | excluded.flags""",
            (frame.id, source["id"], frame.at, frame.pts, frame.time_base, frame.image, frame.flags),
        )


def cache_semantic_evidence(db, records):
    rows = [(frame.id, frame.jpeg) for frame in records if len(frame.jpeg) <= 196_608]
    if not rows:
        return
    db.executemany("INSERT OR IGNORE INTO semantic_evidence (frame,jpeg) VALUES (?,?)", rows)
    db.execute("""DELETE FROM semantic_evidence WHERE rowid <
               COALESCE((SELECT rowid FROM semantic_evidence ORDER BY rowid DESC LIMIT 1 OFFSET 1023), 0)""")


def db_asset(source):
    from src.media import Asset

    return Asset(source["id"], source["fingerprint"], source["path"], source["origin"],
                 source["duration"], json.loads(source["streams"]))


def invalidate_speech_context(db, source_id, start, end):
    """Retain episode checkpoints whose source intervals were not changed."""
    for row in db.execute("SELECT context_key, body FROM multimodal WHERE source=?", (source_id,)).fetchall():
        body = json.loads(row["body"])
        episodes = body.get("episodes", [])
        current = [item for item in episodes if item["end"] <= start or item["start"] >= end]
        if len(episodes) == len(current):
            continue
        body.pop("overview", None)
        body.pop("uncertainty", None)
        body.pop("questions", None)
        body.update(episodes=current, complete=False,
                    pending=max(0, body.get("total", len(episodes)) - len(current) - len(body.get("failures", []))))
        db.execute("UPDATE multimodal SET body=? WHERE source=? AND context_key=?",
                   (encode(body), source_id, row["context_key"]))
