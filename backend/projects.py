"""Project membership over shared, independently indexed recordings."""
from uuid import uuid4


LIBRARY = "library"


def project_row(db, project):
    row = db.execute("SELECT * FROM project WHERE id=?", (project,)).fetchone()
    if not row:
        raise KeyError("Project does not exist.")
    return dict(row) | {"auto_ingest": bool(row["auto_ingest"]),
                        "automatic_reasoning": bool(row["automatic_reasoning"])}


def membership(db, project, source):
    row = db.execute("SELECT * FROM project_video WHERE project=? AND source=?",
                     (project, source)).fetchone()
    if row is None:
        raise KeyError("Video is not a member of this project.")
    return dict(row)


def attach(db, project, source):
    db.execute("""INSERT OR IGNORE INTO project_video(project,source,position)
                  SELECT ?, ?, COALESCE(MAX(position),0)+1 FROM project_video WHERE project=?""",
               (project, source, project))
    return membership(db, project, source)


class Projects:
    def __init__(self, store):
        self.store = store

    def members(self, project, selected=None):
        with self.store.connect() as db:
            project_row(db, project)
            # Scope is enforced by the join, including when clients supply IDs.
            params = [project]
            selected_filter = ""
            if selected is not None:
                selected_filter = " AND m.source IN (" + ",".join("?" for _ in selected) + ")"
                params.extend(selected)
            rows = [dict(row) for row in db.execute(
                """SELECT m.*, s.fingerprint, s.duration, s.status, s.audio_status, s.context_status,
                          EXISTS(SELECT 1 FROM transcript t WHERE t.source=s.id) AS speech_ready,
                          EXISTS(SELECT 1 FROM overview o WHERE o.source=s.id
                                 AND o.context_key=s.context_version) AS overview_ready,
                          EXISTS(SELECT 1 FROM multimodal u WHERE u.source=s.id
                                 AND u.context_key=s.context_version
                                 AND json_extract(u.body,'$.complete')=1) AS fusion_ready,
                          j.state AS ingestion_state
                   FROM project_video m JOIN source s ON s.id=m.source
                   LEFT JOIN ingestion_job j ON j.source=s.id WHERE m.project=?""" +
                selected_filter + " ORDER BY m.position,m.source", params)]
        if selected is not None and {row["source"] for row in rows} != set(selected):
            raise KeyError("One or more videos are not members of this project.")
        return rows

    def list(self):
        with self.store.connect() as db:
            ids = [row["id"] for row in db.execute("SELECT id FROM project ORDER BY created,id")]
        return [self.detail(project) for project in ids]

    def detail(self, project):
        with self.store.connect() as db:
            result = project_row(db, project)
            conversations = db.execute("SELECT COUNT(*) FROM conversation WHERE project=?", (project,)).fetchone()[0]
        rows = self.members(project)
        states = [row["ingestion_state"] or row["status"] for row in rows]
        complete = sum(row["status"] == "complete" for row in rows)
        semantic = sum(row["context_status"] == "complete" for row in rows)
        if not rows:
            state = "empty"
        elif set(states) & {"queued", "running", "indexing", "rate_limited", "retry_pending", "pausing", "canceling"}:
            state = "processing"
        elif set(states) & {"error", "paused", "cancelled", "waiting_authorization", "partial"}:
            state = "attention"
        else:
            state = "ready" if complete == len(rows) else "partial"
        return result | dict(status=state, video_count=len(rows), conversation_count=conversations, visual_complete=complete,
                             semantic_complete=semantic, speech_searchable=sum(row["speech_ready"] for row in rows),
                             overviews_ready=sum(row["overview_ready"] for row in rows),
                             multimodal_complete=sum(row["fusion_ready"] for row in rows))

    def create(self, fields):
        project = uuid4().hex
        with self.store.connect() as db:
            db.execute("""INSERT INTO project(id,name,description,auto_ingest,automatic_reasoning)
                          VALUES (?,?,?,?,?)""",
                       (project, fields["name"], fields["description"],
                        fields["auto_ingest"], fields["automatic_reasoning"]))
        return self.detail(project)

    def update(self, project, fields):
        with self.store.connect() as db:
            values = project_row(db, project) | fields
            db.execute("""UPDATE project SET name=?,description=?,auto_ingest=?,automatic_reasoning=?
                          WHERE id=?""",
                       (values["name"], values["description"], values["auto_ingest"],
                        values["automatic_reasoning"], project))
        return self.detail(project)

    def delete(self, project):
        if project == LIBRARY:
            raise ValueError("The built-in Library project cannot be deleted.")
        with self.store.connect() as db:
            if not db.execute("DELETE FROM project WHERE id=?", (project,)).rowcount:
                raise KeyError("Project does not exist.")

    def add(self, project, source):
        with self.store.connect() as db:
            project_row(db, project)
            if not db.execute("SELECT 1 FROM source WHERE id=?", (source,)).fetchone():
                raise KeyError("Video is not registered.")
            return attach(db, project, source)

    def remove(self, project, source):
        with self.store.connect() as db:
            if not db.execute("DELETE FROM project_video WHERE project=? AND source=?",
                              (project, source)).rowcount:
                raise KeyError("Video is not a member of this project.")

    def set_date(self, project, source, recorded_on):
        with self.store.connect() as db:
            if not db.execute("UPDATE project_video SET recorded_on=? WHERE project=? AND source=?",
                              (recorded_on, project, source)).rowcount:
                raise KeyError("Video is not a member of this project.")
            return membership(db, project, source)

    def order(self, project, sources):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            project_row(db, project)
            current = {row[0] for row in db.execute("SELECT source FROM project_video WHERE project=?", (project,))}
            if len(sources) != len(current) or set(sources) != current:
                raise ValueError("Recording order must contain every project member exactly once.")
            db.executemany("UPDATE project_video SET position=?,explicitly_ordered=1 WHERE project=? AND source=?",
                           ((i, project, source) for i, source in enumerate(sources, 1)))
