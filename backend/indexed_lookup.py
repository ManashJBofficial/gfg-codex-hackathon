"""Return relevant indexed records at their original source intervals."""
import json

import numpy as np

from .retrieval import ACTION_WORDS, STOP_WORDS, reformulate, tokens
from .semantic import encoder as semantic_encoder
from .telemetry import stage

QUESTION_VERBS = set("view views viewed viewing look looks looked looking watch watched watching "
                     "check checked checking my our your".split())


CONCEPTS = (
    ("enclosed or underground space", "underground subterranean chamber cave cavern grotto dungeon tunnel",
     "underground cave chamber"),
    ("glowing or reflective appearance", "glow glowing shine shiny luminous luminousness luminescent sparkling shimmering glittering reflective",
     "glowing luminous sparkling"),
    ("physical substances", "material materials substance substances mineral minerals crystal crystals gem gems ore ores",
     "minerals crystals ore"),
)
QUERY_FILLER = {"object", "objects", "thing", "things", "find", "show"}


def allows_visual_suggestions(query):
    return len(set(tokens(query)) - STOP_WORDS - ACTION_WORDS - QUESTION_VERBS - QUERY_FILLER) >= 2


def indexed_findings(db, source, query, transcripts, limit=4):
    phrases = reformulate(query)
    words = list(dict.fromkeys(word for phrase in phrases for word in tokens(phrase)
                               if word not in STOP_WORDS))[:24]
    if not words:
        return []
    subjects = set(words) - ACTION_WORDS - QUESTION_VERBS - QUERY_FILLER
    concepts = [(label, set(aliases.split()), alternative) for label, aliases, alternative in CONCEPTS
                if subjects.intersection(aliases.split())]
    appearance = CONCEPTS[1][0]
    object_search = bool(set(tokens(query)) & {"object", "objects", "thing", "things"})
    material_words = set(CONCEPTS[2][1].split())
    if concepts:
        phrases = list(dict.fromkeys([*phrases, " ".join(alternative for _, _, alternative in concepts)]))
    source_id = source["id"]
    with stage("indexed_keyword_search"):
        expression = " OR ".join(f'"{word}"' for word in words)
        lexical = db.execute("""SELECT ref FROM search WHERE search MATCH ? AND source=?
            AND (kind='event' OR (kind='observation' AND ref IN
              (SELECT id FROM observation WHERE source=? AND context_key=?)))
            ORDER BY bm25(search), start, ref""",
            (expression, source_id, source_id, source["context_version"])).fetchall()
        lexical_rank = {row["ref"]: rank for rank, row in enumerate(lexical, 1)}
    with stage("indexed_record_read"):
        documents = []
        observation_rows = db.execute("""SELECT o.*, s.text AS indexed_text FROM observation o
            JOIN search s ON s.ref=o.id AND s.source=o.source AND s.kind='observation'
            WHERE o.source=? AND o.context_key=?""", (source_id, source["context_version"]))
        for row in observation_rows:
            body = json.loads(row["body"])
            if body.get("evidence") and (transcripts or not body.get("used_transcript")):
                documents.append((row, body, "ai_observation", row["indexed_text"]))
        event_rows = db.execute("""SELECT e.*,s.text AS indexed_text FROM event e
            JOIN search s ON s.ref=e.id AND s.source=e.source AND s.kind='event'
            WHERE e.source=?""", (source_id,))
        for row in event_rows:
            body = json.loads(row["body"])
            if (body.get("verdict") == "supported" and body.get("evidence")
                    and (transcripts or (body.get("basis") != "speech"
                         and all(ref.get("kind") != "transcript" for ref in body["evidence"])))):
                documents.append((row, body, "verified_event", row["indexed_text"]))
    if not documents:
        return []
    scores = {}
    with stage("indexed_semantic_search"):
        dense = semantic_encoder()
        if dense:
            vectors = {row["observation"]: np.frombuffer(row["vector"], dtype="<f4")
                       for row in db.execute("""SELECT b.observation,b.vector FROM observation_embedding b
                       JOIN observation o ON o.id=b.observation
                       WHERE o.source=? AND o.context_key=? AND b.model=?""",
                                            (source_id, source["context_version"], dense.id))}
            queries = dense.encode(phrases, query=True)
            for row, _, kind, _ in documents:
                if kind == "ai_observation" and row["id"] in vectors:
                    scores[row["id"]] = float((vectors[row["id"]] @ queries.T).max())
            events = [(row["id"], value) for row, _, kind, value in documents if kind == "verified_event"]
            for offset in range(0, len(events), 32):
                group = events[offset:offset + 32]
                matrix = dense.encode([value for _, value in group])
                for (ref, _), score in zip(group, (matrix @ queries.T).max(axis=1), strict=True):
                    scores[ref] = float(score)
    semantic_rank = {ref: rank for rank, ref in enumerate(sorted(scores, key=lambda ref: (-scores[ref], ref)), 1)}
    ranked = []
    for row, body, kind, value in documents:
        ref = row["id"]
        text_words = set(tokens(value))
        subject_match = bool(subjects) and subjects <= text_words
        rank = lexical_rank.get(ref)
        score = scores.get(ref, 0.0)
        related = [(name, sorted(text_words & aliases)) for name, aliases, _ in concepts if text_words & aliases]
        direct = bool(rank and subject_match)
        dense_match = score >= 0.55 and semantic_rank.get(ref, 99) <= 3
        wants_appearance = any(name == appearance for name, _, _ in concepts)
        has_appearance = any(name == appearance for name, _ in related)
        conceptual_match = len(related) >= 2 and score >= 0.30 and (not wants_appearance or has_appearance)
        backdrop = (kind == "ai_observation" and "static" in tokens(body.get("progression", ""))
                    and bool({"background", "backdrop", "behind"} & set(tokens(body.get("environment", "")))))
        if not (direct or (not backdrop and (dense_match or conceptual_match))):
            continue
        if kind == "verified_event":
            description = body.get("answer") or row["claim"]
        else:
            details = [*body.get("activities", []), *body.get("events", []),
                       *body.get("state_changes", []), body.get("progression", "")]
            description = max(details, key=lambda item: len(set(tokens(item)) & subjects)).strip()
            description = description or body.get("environment", "")
            if not direct:
                description = ". ".join(part.rstrip(".") for part in
                                        (body.get("environment", ""), body.get("progression", "")) if part) or description
        evidence = [item for item in body["evidence"] if transcripts or item.get("kind") != "transcript"]
        if not description or not evidence:
            continue
        object_evidence = object_search and bool(material_words & text_words)
        order = (not direct, -len(related), not object_evidence, -score,
                 (rank or 50) + semantic_rank.get(ref, 50), row["start"])
        if direct:
            relationship = ""
        elif related:
            relationship = "Related concepts: " + "; ".join(
                f"{name} ({', '.join(matched[:3])})" for name, matched in related) + "."
        else:
            relationship = "The indexed description is semantically similar. The requested details remain unconfirmed."
        finding = dict(id=ref, kind=kind, model=row["model"], start=row["start"], end=row["end"],
                       answer=description, evidence=evidence, uncertainty=body.get("uncertainty", ""),
                       match="direct" if direct else "related", relationship=relationship,
                       ranks=dict(keyword=rank, semantic=semantic_rank.get(ref)),
                       verdict="supported" if kind == "verified_event" else "indexed")
        ranked.append((order, finding))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:limit]]
