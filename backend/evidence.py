"""Resolve a persisted evidence ID against its originating source."""
def evidence_record(db, source, evidence_id, *, kind=None):
    if kind not in {"speech", "transcript"}:
        frame = db.execute("""SELECT f.id,f.time,f.pts,f.time_base FROM frame f JOIN source s ON s.id=f.source
                              WHERE f.source=? AND f.id=? AND f.time BETWEEN 0 AND s.duration""",
                           (source, evidence_id)).fetchone()
        if frame:
            return dict(frame) | {"kind": "frame", "image_url": f"/api/evidence/{evidence_id}"}
    if kind != "frame":
        speech = db.execute("""SELECT t.id,t.start,t.end,t.track,t.text FROM transcript t JOIN source s ON s.id=t.source
                               WHERE t.source=? AND t.id=? AND t.start>=0 AND t.start<t.end AND t.end<=s.duration""",
                            (source, evidence_id)).fetchone()
        if speech:
            return dict(speech) | {"kind": "transcript"}
    return None
