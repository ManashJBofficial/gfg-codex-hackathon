"""Incremental SQLite projections of project facts, links and evidence summaries."""
import json
import re
from threading import Lock
from time import perf_counter

from .config import encode
from .project_facts import extract, terms, words
from .project_relations import evaluate
from .projects import project_row


PAIR_LIMIT = 12
SOURCE_BATCH = 3
ITEM_BATCH = 240
ORDER_BATCH = 16
ITEM_COLUMNS = "i.id,i.source,i.kind,i.start,i.end,i.text,i.body,i.speech"
QUERY_WORDS = set("across accomplish accomplished accomplishment activity activities after all before change changed "
                  "completed completion discoveries discussed discussion discussions earlier event evidence find fulfilled "
                  "happened how important later list moment moments most objective objectives overall overview plan plans "
                  "previous previously project recordings related remain remaining summary throughout unresolved useful "
                  "videos what which".split())


def read_item(row):
    return dict(row) | {"body": json.loads(row["body"]), "speech": bool(row["speech"])}


def public_item(item):
    return dict(id=item["id"], video_id=item["source"], kind=item["kind"], start=item["start"], end=item["end"],
                text=item["text"], evidence=item["body"]["evidence"], origin=item["body"]["origin"],
                uncertainty=item["body"]["uncertainty"])


def timeline_for(db, project):
    return {row["source"]: dict(row) for row in db.execute(
        "SELECT * FROM project_video WHERE project=?", (project,))}


def pair(db, project, left, right, timeline):
    for first, second, kind, state, body in evaluate(left, right, timeline):
        db.execute("""INSERT INTO project_relation VALUES (?,?,?,?,?,?)
                      ON CONFLICT(project,left_item,right_item,kind) DO UPDATE SET
                      state=excluded.state,body=excluded.body
                      WHERE state<>excluded.state OR body<>excluded.body""",
                   (project, first, second, kind, state, encode(body)))


def pending_sources(db, project):
    return db.execute("""SELECT s.* FROM project_video m JOIN source s ON s.id=m.source
                         LEFT JOIN knowledge_source k ON k.source=s.id
                         LEFT JOIN knowledge_dirty d ON d.source=s.id
                         WHERE m.project=? AND (k.source IS NULL OR d.source IS NOT NULL)
                         ORDER BY m.position,m.source LIMIT ?""", (project, SOURCE_BATCH))


def pending_items(db, project):
    return db.execute(f"""SELECT {ITEM_COLUMNS} FROM project_video m
                          JOIN knowledge_item i ON i.source=m.source
                          LEFT JOIN project_knowledge_seen k ON k.project=m.project AND k.item=i.id
                          WHERE m.project=? AND k.item IS NULL
                            AND NOT EXISTS (SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
                          ORDER BY CASE i.kind WHEN 'objective' THEN 0 WHEN 'requirement' THEN 1
                            WHEN 'outcome' THEN 2 WHEN 'reference' THEN 3 ELSE 4 END,m.position,i.start,i.id
                          LIMIT ?""", (project, ITEM_BATCH))


def update_source(db, source, stats):
    source_id = source["id"]
    previous = {row["id"] for row in db.execute("SELECT id FROM knowledge_item WHERE source=?", (source_id,))}
    current = extract(db, source)
    added, removed = current.keys() - previous, previous - current.keys()
    db.executemany("DELETE FROM knowledge_item WHERE id=?", ((item,) for item in removed))
    for item_id in sorted(added):
        item = current[item_id]
        db.execute("INSERT INTO knowledge_item VALUES (?,?,?,?,?,?,?,?)",
                   (item_id, source_id, item["kind"], item["start"], item["end"], item["text"],
                    encode(item["body"]), item["speech"]))
        db.executemany("INSERT INTO knowledge_term VALUES (?,?)", ((term, item_id) for term in terms(item)))
    db.execute("INSERT OR IGNORE INTO knowledge_source VALUES (?)", (source_id,))
    db.execute("DELETE FROM knowledge_dirty WHERE source=?", (source_id,))
    if added or removed:
        db.execute("""INSERT OR IGNORE INTO project_knowledge_dirty
                      SELECT project FROM project_video WHERE source=?""", (source_id,))
    stats["sources_scanned"] += 1
    stats["items_added"] += len(added)
    stats["items_removed"] += len(removed)


def relationships(db, project, *, include_speech=True, limit=36, kinds=(), requested=(), focus=None,
                  videos=None, speech_videos=None):
    rows = db.execute("""SELECT r.* FROM project_relation r
                         JOIN knowledge_item a ON a.id=r.left_item JOIN knowledge_item b ON b.id=r.right_item
                         WHERE r.project=? AND (? OR (a.speech=0 AND b.speech=0))
                         AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source IN(a.source,b.source))
                         AND NOT EXISTS(SELECT 1 FROM project_order_dirty d WHERE d.project=r.project
                                        AND d.source IN(a.source,b.source))
                         AND (? OR (a.source IN (SELECT value FROM json_each(?))
                                 AND b.source IN (SELECT value FROM json_each(?))))
                         AND (? OR ((a.speech=0 OR a.source IN (SELECT value FROM json_each(?)))
                                 AND (b.speech=0 OR b.source IN (SELECT value FROM json_each(?)))))
                         AND (? OR r.kind IN (SELECT value FROM json_each(?)))
                         AND (? OR EXISTS(SELECT 1 FROM knowledge_term t WHERE t.item IN(a.id,b.id)
                                          AND t.term IN (SELECT value FROM json_each(?))))
                         AND (? IS NULL OR (a.source=? AND a.start<? AND a.end>?)
                                        OR (b.source=? AND b.start<? AND b.end>?))
                         ORDER BY CASE r.kind WHEN 'fulfillment' THEN 0 WHEN 'conflicting_evidence' THEN 1
                           WHEN 'earlier_reference' THEN 2 WHEN 'continuation' THEN 3 ELSE 4 END,
                           CASE r.state WHEN 'supported' THEN 0 WHEN 'contradicted' THEN 1 ELSE 2 END,
                           a.start,r.left_item,r.right_item LIMIT ?""",
                      (project, include_speech, videos is None, encode(videos), encode(videos),
                       speech_videos is None, encode(speech_videos), encode(speech_videos),
                       not kinds, encode(kinds), not requested, encode(requested),
                       focus["video_id"] if focus else None,
                       *((focus["video_id"], focus["end"], focus["start"]) * 2 if focus else (None,) * 6),
                       limit)).fetchall()
    ids = {row[name] for row in rows for name in ("left_item", "right_item")}
    records = {row["id"]: public_item(read_item(row)) for row in db.execute(
        "SELECT * FROM knowledge_item WHERE id IN (SELECT value FROM json_each(?))", (encode(sorted(ids)),))}
    return [dict(kind=row["kind"], state=row["state"], **json.loads(row["body"]),
                 left=records[row["left_item"]], right=records[row["right_item"]]) for row in rows]


def section(db, project, kinds, include_speech, *, unresolved=False, limit=8, requested=(), speech_only=False,
            videos=None):
    rows = db.execute(f"""WITH ranked AS (
                          SELECT {ITEM_COLUMNS},m.position,ROW_NUMBER() OVER(PARTITION BY i.source ORDER BY
                            CASE json_extract(i.body,'$.origin') WHEN 'verified_event' THEN 0
                            WHEN 'episode_visual' THEN 1 WHEN 'saved_overview' THEN 2 ELSE 3 END,
                            i.start,i.id) AS source_rank FROM project_video m
                          JOIN knowledge_item i ON i.source=m.source
                          WHERE m.project=? AND i.kind IN (SELECT value FROM json_each(?))
                            AND (? OR i.speech=0)
                            AND (NOT ? OR i.speech=1)
                            AND (? OR i.source IN (SELECT value FROM json_each(?)))
                            AND NOT EXISTS (SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
                            AND (? OR EXISTS (SELECT 1 FROM knowledge_term t WHERE t.item=i.id
                                              AND t.term IN (SELECT value FROM json_each(?))))
                            AND (NOT ? OR NOT EXISTS(SELECT 1 FROM project_relation r
                                 JOIN knowledge_item b ON b.id=r.right_item
                                 WHERE r.project=m.project AND r.left_item=i.id
                                   AND r.kind='fulfillment' AND r.state='supported'
                                   AND NOT EXISTS(SELECT 1 FROM project_order_dirty d WHERE d.project=r.project
                                                  AND d.source IN(i.source,b.source))
                                   AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=b.source))))
                          SELECT * FROM ranked ORDER BY source_rank,position,start,id LIMIT ?""",
                      (project, encode(kinds), include_speech, speech_only, videos is None, encode(videos),
                       not requested, encode(requested), unresolved, limit*4))
    result = {}
    for row in rows:
        item = public_item(read_item(row))
        identity = (item["video_id"], item["kind"], item["text"].casefold())
        result.setdefault(identity, item)
        if len(result) == limit:
            break
    return list(result.values())


def summaries(db, project, include_speech, partial):
    video_count = db.execute("SELECT COUNT(*) FROM project_video WHERE project=?", (project,)).fetchone()[0]
    known = db.execute("""SELECT COUNT(DISTINCT i.source) FROM knowledge_item i
                          JOIN project_video m ON m.source=i.source
                          WHERE m.project=? AND (? OR i.speech=0)
                          AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)""",
                       (project, include_speech)).fetchone()[0]
    recurring = [dict(kind=row["kind"], label=row["text"], videos=row["sources"]) for row in db.execute(
        """SELECT i.kind,i.text,COUNT(DISTINCT i.source) AS sources FROM knowledge_item i
           JOIN project_video m ON m.source=i.source WHERE m.project=? AND (? OR i.speech=0)
           AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
           AND i.kind IN ('entity','location','topic')
           GROUP BY i.kind,lower(i.text) HAVING sources>1 ORDER BY sources DESC,lower(i.text) LIMIT 8""",
        (project, include_speech))]
    for entry in recurring:
        entry["evidence"] = [public_item(read_item(row)) for row in db.execute(
            """SELECT * FROM knowledge_item WHERE id IN (
                 SELECT MIN(i.id) FROM knowledge_item i JOIN project_video m ON m.source=i.source
                 WHERE m.project=? AND (? OR i.speech=0) AND i.kind=? AND lower(i.text)=lower(?)
                 AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
                 GROUP BY i.source
               ) ORDER BY start,id LIMIT 4""",
            (project, include_speech, entry["kind"], entry["label"]))]
    sections = dict(
        activities=section(db, project, ["activity"], include_speech),
        discoveries=section(db, project, ["discovery"], include_speech),
        objectives=section(db, project, ["objective", "requirement"], include_speech),
        accomplishments=section(db, project, ["outcome"], include_speech),
        unresolved=section(db, project, ["objective", "requirement"], include_speech, unresolved=True),
        noteworthy=section(db, project, ["highlight", "discovery", "outcome", "event"], include_speech),
        recurring=recurring,
        relationships=relationships(db, project, include_speech=include_speech),
    )
    labels = list(dict.fromkeys(item["text"].rstrip(".") for item in sections["activities"][:3]))
    overview = f"Indexed evidence is available for {known} of {video_count} recordings."
    if labels:
        overview += " Recorded activities include " + ", ".join(labels) + "."
    if sections["accomplishments"]:
        example = sections["accomplishments"][0]["text"].rstrip(".")
        overview += " " + example + "."
    unresolved_note = "An unresolved objective has no supported completion link in the indexed coverage."
    progression = [relation for relation in sections["relationships"] if
                   relation["chronology"]["order"] in {"before", "after"} and
                   relation["kind"] in {"precedes", "continuation", "fulfillment"}]
    return dict(overview=overview, partial=partial, videos_with_knowledge=known, videos=video_count,
                uncertainties=[unresolved_note] if sections["unresolved"] else [],
                progression=progression[:6], **sections)


class ProjectKnowledge:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()

    def read_scope(self, project, videos, speech_videos, limit, focus=None):
        """Read a narrower cached projection for agents without refreshing it."""
        with self.store.connect() as db:
            links = relationships(db, project, videos=videos, speech_videos=speech_videos, limit=limit, focus=focus)
            rows = db.execute("""SELECT i.* FROM knowledge_item i
                JOIN project_video m ON m.source=i.source WHERE m.project=?
                AND i.source IN (SELECT value FROM json_each(?))
                AND (i.speech=0 OR i.source IN (SELECT value FROM json_each(?)))
                AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
                AND i.kind IN ('activity','event','highlight','outcome','discovery','objective','requirement')
                ORDER BY CASE i.kind WHEN 'outcome' THEN 0 WHEN 'highlight' THEN 1
                  WHEN 'objective' THEN 2 ELSE 3 END,m.position,i.start,i.id LIMIT ?""",
                              (project, encode(videos), encode(speech_videos), limit)).fetchall()
            pending = db.execute("""SELECT 1 FROM project_video m LEFT JOIN knowledge_source k ON k.source=m.source
                LEFT JOIN knowledge_dirty d ON d.source=m.source WHERE m.project=?
                AND m.source IN (SELECT value FROM json_each(?)) AND (k.source IS NULL OR d.source IS NOT NULL
                  OR EXISTS(SELECT 1 FROM project_order_dirty o WHERE o.project=m.project AND o.source=m.source)
                  OR EXISTS(SELECT 1 FROM knowledge_item i WHERE i.source=m.source AND NOT EXISTS(
                    SELECT 1 FROM project_knowledge_seen z WHERE z.project=m.project AND z.item=i.id))) LIMIT 1""",
                                 (project, encode(videos))).fetchone()
        return dict(records=[public_item(read_item(row)) for row in rows], relationships=links, partial=bool(pending))

    def refresh_order(self, project, deadline, stats):
        """Re-evaluate a bounded batch under the current ordering, retaining dirty markers until completion."""
        with self.lock, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            timeline = timeline_for(db, project)
            cursor = db.execute("SELECT left_item,right_item FROM project_order_cursor WHERE project=?",
                                (project,)).fetchone()
            after = tuple(cursor) if cursor else ("", "")
            affected = db.execute("""WITH ordered_pairs(a,b) AS (
                SELECT min(r.left_item,r.right_item),max(r.left_item,r.right_item)
                FROM project_relation r JOIN project_knowledge_seen a ON a.project=r.project AND a.item=r.left_item
                JOIN project_knowledge_seen b ON b.project=r.project AND b.item=r.right_item
                WHERE r.project=? AND EXISTS(SELECT 1 FROM project_order_dirty d
                    WHERE d.project=r.project AND d.source IN(a.source,b.source)))
                SELECT DISTINCT a,b FROM ordered_pairs WHERE (a,b)>(?,?) ORDER BY a,b LIMIT ?""",
                (project, *after, ORDER_BATCH + 1)).fetchall()
            count = 0
            for a, b in affected[:ORDER_BATCH]:
                if count and perf_counter() >= deadline:
                    break
                old = db.execute("SELECT * FROM knowledge_item WHERE id IN(?,?)", (a, b)).fetchall()
                db.execute("""DELETE FROM project_relation WHERE project=? AND
                              ((left_item=? AND right_item=?) OR (left_item=? AND right_item=?))""",
                           (project, a, b, b, a))
                pair(db, project, *(read_item(row) for row in old), timeline)
                after = (a, b)
                count += 1
            stats["pairs_evaluated"] += count
            if count < len(affected):
                db.execute("INSERT OR REPLACE INTO project_order_cursor VALUES (?,?,?)", (project, *after))
                return True
            db.execute("DELETE FROM project_order_cursor WHERE project=?", (project,))
            db.execute("DELETE FROM project_order_dirty WHERE project=?", (project,))
            return False

    def refresh(self, project, *, include_speech=True, seconds=2.5):
        deadline = perf_counter() + seconds
        stats = dict(sources_scanned=0, items_added=0, items_removed=0, pairs_evaluated=0)
        with self.store.connect() as db:
            changed_order = db.execute("SELECT 1 FROM project_order_dirty WHERE project=? LIMIT 1", (project,)).fetchone()
        if changed_order and self.refresh_order(project, deadline, stats):
            with self.store.connect() as db:
                latest = db.execute("SELECT MAX(version) FROM project_knowledge_summary WHERE project=?", (project,))
                version = latest.fetchone()[0] or 0
                return summaries(db, project, include_speech, True) | dict(
                    version=version, refresh=stats | {"items_integrated": 0})
        with self.lock, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            project_row(db, project)
            timeline = timeline_for(db, project)
            for source in pending_sources(db, project).fetchall():
                if perf_counter() >= deadline:
                    break
                update_source(db, source, stats)
            integrated = 0
            for row in pending_items(db, project).fetchall():
                if perf_counter() >= deadline:
                    break
                item = read_item(row)
                values = terms(item)
                candidates = db.execute(f"""SELECT {ITEM_COLUMNS}
                    FROM knowledge_term t JOIN knowledge_item i ON i.id=t.item
                    JOIN project_knowledge_seen k ON k.item=i.id AND k.project=?
                    WHERE t.term IN (SELECT value FROM json_each(?))
                      AND NOT EXISTS(SELECT 1 FROM knowledge_dirty d WHERE d.source=i.source)
                      AND (i.source<>? OR (i.start<? AND ?<i.end AND i.speech<>?))
                    GROUP BY i.id ORDER BY SUM(CASE WHEN t.term LIKE 'claim:%' THEN 12
                      WHEN t.term LIKE 'id:%' THEN 6 ELSE 1 END) DESC,i.id LIMIT ?""",
                    (project, encode(values), item["source"], item["end"], item["start"],
                     item["speech"], PAIR_LIMIT)).fetchall()
                db.execute("INSERT INTO project_knowledge_seen VALUES (?,?,?)",
                           (project, item["source"], item["id"]))
                for candidate in candidates:
                    pair(db, project, item, read_item(candidate), timeline)
                    stats["pairs_evaluated"] += 1
                integrated += 1
            partial = bool(pending_sources(db, project).fetchone() or pending_items(db, project).fetchone()
                           or db.execute("SELECT 1 FROM project_order_dirty WHERE project=?", (project,)).fetchone())
            latest = db.execute("""SELECT version,body FROM project_knowledge_summary WHERE project=?
                                  ORDER BY version DESC LIMIT 1""", (project,)).fetchone()
            dirty = db.execute("SELECT 1 FROM project_knowledge_dirty WHERE project=?", (project,)).fetchone()
            if not latest or integrated or changed_order or dirty or partial:
                body = encode(summaries(db, project, True, partial))
                version = latest["version"] if latest else 0
                if not latest or body != latest["body"]:
                    version += 1
                    db.execute("INSERT INTO project_knowledge_summary VALUES (?,?,?)", (project, version, body))
            else:
                version, body = latest["version"], latest["body"]
            if partial:
                db.execute("INSERT OR IGNORE INTO project_knowledge_dirty VALUES (?)", (project,))
            else:
                db.execute("DELETE FROM project_knowledge_dirty WHERE project=?", (project,))
            projection = json.loads(body) if include_speech else summaries(db, project, False, partial)
            return projection | dict(version=version, refresh=stats | {"items_integrated": integrated})

    def prepare_source(self, source_id):
        """Publish the completed source projection before dispatching another recording."""
        with self.lock, self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            source = db.execute("""SELECT s.* FROM source s LEFT JOIN knowledge_source k ON k.source=s.id
                LEFT JOIN knowledge_dirty d ON d.source=s.id WHERE s.id=? AND (k.source IS NULL OR d.source IS NOT NULL)
                """, (source_id,)).fetchone()
            if source:
                update_source(db, source, dict(sources_scanned=0, items_added=0, items_removed=0))

    def refresh_pending(self):
        with self.store.connect() as db:
            row = db.execute("""SELECT p.id FROM project p
                WHERE EXISTS(SELECT 1 FROM project_knowledge_dirty d WHERE d.project=p.id)
                   OR EXISTS(SELECT 1 FROM project_order_dirty o WHERE o.project=p.id)
                   OR EXISTS(SELECT 1 FROM project_video m JOIN source s ON s.id=m.source
                      LEFT JOIN knowledge_source k ON m.source=k.source
                      LEFT JOIN knowledge_dirty d ON d.source=m.source
                      WHERE m.project=p.id AND s.status='complete' AND (k.source IS NULL OR d.source IS NOT NULL))
                ORDER BY p.id LIMIT 1""").fetchone()
        if row:
            self.refresh(row[0], seconds=.45)

    def answer(self, project, query, include_speech, *, focus=None, seconds=1.5):
        text = query.casefold()
        intent = (
            "unresolved" if re.search(r"\b(unresolved|outstanding|still pending|remain open)\b", text) else
            "fulfilled" if re.search(r"\b(plan|plans|objective|objectives)\b", text)
                           and re.search(r"\b(completed|fulfilled|finished|accomplished)\b", text) else
            "outcomes" if re.search(r"\b(accomplished|accomplishments|achieved|achievements)\b", text) else
            "discussion" if re.search(r"\b(earlier|previous|prior)\b", text)
                             and re.search(r"\b(discussion|discussions|discussed|said)\b", text) else
            "progression" if re.search(r"\b(changed|evolved|progression)\b", text)
                              and re.search(r"\b(across|recordings|project)\b", text) else
            "moments" if re.search(r"\b(useful|noteworthy|significant|important|key)\s+moments\b", text) else
            "overview" if re.search(r"\b(overview|summari[sz]e|summary)\b.*\b(project|collection)\b", text) else None
        )
        with self.store.connect() as db:
            if focus:
                member = db.execute("""SELECT s.duration FROM project_video m JOIN source s ON s.id=m.source
                                        WHERE m.project=? AND m.source=?""",
                                     (project, focus["video_id"])).fetchone()
                if member is None:
                    raise KeyError("Focus video is outside this project.")
                if not 0 <= focus["start"] < focus["end"] <= member["duration"]:
                    raise ValueError("Choose a source interval within the focus recording.")
        if not intent:
            return None
        projection = self.refresh(project, include_speech=include_speech, seconds=seconds)
        requested = ["word:" + value for value in sorted(words(query) - QUERY_WORDS)[:12]]
        if focus:
            requested = []
        matches, found = [], []
        with self.store.connect() as db:
            if intent in {"fulfilled", "discussion", "progression"}:
                kinds = {"fulfilled": ["fulfillment"],
                         "discussion": ["fulfillment", "preparation", "earlier_reference"],
                         "progression": ["related_activity", "continuation", "precedes", "fulfillment", "conflicting_evidence"]}[intent]
                matches = relationships(db, project, include_speech=include_speech, limit=8, kinds=kinds,
                                        requested=requested, focus=focus)
                for match in matches:
                    found.extend((match["left"], match["right"]))
            elif intent == "overview":
                found = (projection["noteworthy"] + projection["activities"])[:8]
            else:
                kinds = {"unresolved": ["objective", "requirement"], "outcomes": ["outcome"],
                         "moments": ["highlight", "discovery", "outcome", "event"]}[intent]
                found = section(db, project, kinds, include_speech, unresolved=intent == "unresolved",
                                requested=requested, limit=8)
        message = {
            "unresolved": "These stated objectives have no supported completion link in the indexed coverage.",
            "fulfilled": "Completion is supported only where an ordered visual outcome matches the stated plan.",
            "outcomes": "These outcomes are grounded in indexed visual evidence.",
            "discussion": "The linked records show the discussion, its evidence and any established chronology.",
            "progression": "Recorded changes and related activities are linked below with their temporal basis.",
            "moments": "These moments come from saved highlights, discoveries and observed changes.",
            "overview": projection["overview"],
        }[intent]
        if not found and intent != "overview":
            message = "The available project index has no matching evidence for this question."
        return dict(intent=intent, answer=message, records=list({item["id"]: item for item in found}.values()),
                    relationships=matches, partial=projection["partial"], version=projection["version"])
