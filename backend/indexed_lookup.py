"""Return relevant indexed records at their original source intervals."""
from collections import Counter
from functools import cache
import json
from math import log

import numpy as np

from .audio_index import word_variants
from .retrieval import ACTION_WORDS, STOP_WORDS, reformulate, token_variants, tokens
from .semantic import encoder as semantic_encoder
from .telemetry import stage

QUESTION_VERBS = set("view views viewed viewing look looks looked looking watch watched watching "
                     "check checked checking my our your".split())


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
    @cache
    def base(word):
        return min(word_variants(word), key=lambda form: (len(form), form))

    families = {base(word) for word in subjects}
    expanded = sorted(families - set(words))[:12]
    query_variants = sorted(token_variants(words) - set(words))
    source_id = source["id"]
    with stage("indexed_keyword_search"):
        expression = " OR ".join(f'"{word}"' for word in words + expanded + query_variants)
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
    lexical_terms = {}
    lexical_hits = {}
    frequency = Counter()
    for row, _, kind, value in documents:
        ref = row["id"]
        lexical_terms[ref] = token_variants(tokens(value))
        if kind == "ai_observation" and families:
            hits = {base(word) for word in lexical_terms[ref]} & families
            lexical_hits[ref] = hits
            frequency.update(hits)
    weights = {term: 1 + log((len(lexical_hits) + 1) / (frequency[term] + 1)) for term in sorted(families)}
    total_weight = sum(weights.values())

    ranked = []
    for row, body, kind, value in documents:
        ref = row["id"]
        text_words = lexical_terms[ref]
        hits = lexical_hits.get(ref, set())
        coverage = sum(weights[term] for term in sorted(hits)) / total_weight if total_weight else 0
        subject_match = bool(subjects) and subjects <= text_words
        rank = lexical_rank.get(ref)
        score = scores.get(ref, 0.0)
        direct = bool(rank and subject_match)
        dense_match = score >= 0.55 and semantic_rank.get(ref, 99) <= 3
        backdrop = (kind == "ai_observation" and "static" in tokens(body.get("progression", ""))
                    and bool({"background", "backdrop", "behind"} & set(tokens(body.get("environment", "")))))
        lexical_related = bool(hits) and (hits == families or len(hits) >= 2 and coverage >= .6)
        if not (direct or (not backdrop and (dense_match or lexical_related))):
            continue
        if kind == "verified_event":
            description = body.get("answer") or row["claim"]
        else:
            details = [*body.get("activities", []), *body.get("events", []),
                       *body.get("state_changes", []), body.get("progression", "")]
            description = max(details, key=lambda item: (len(set(tokens(item)) & subjects),
                len({base(word) for word in tokens(item)} & families) if lexical_related and not direct else 0)).strip()
            description = description or body.get("environment", "")
            if not direct:
                context = (body.get("environment", ""), description if lexical_related else body.get("progression", ""))
                description = ". ".join(dict.fromkeys(part.rstrip(".") for part in context if part)) or description
        evidence = [item for item in body["evidence"] if transcripts or item.get("kind") != "transcript"]
        if not description or not evidence:
            continue
        order = (not direct, -score, -coverage if not direct else 0,
                 (rank or 50) + semantic_rank.get(ref, 50), row["start"])
        if direct:
            relationship = ""
        elif lexical_related:
            relationship = "The indexed description has overlapping terms or word forms. The requested details remain unconfirmed."
        else:
            relationship = "The indexed description is semantically similar. The requested details remain unconfirmed."
        finding = dict(id=ref, kind=kind, model=row["model"], start=row["start"], end=row["end"],
                       answer=description, evidence=evidence, uncertainty=body.get("uncertainty", ""),
                       match="direct" if direct else "related", relationship=relationship,
                       ranks=dict(keyword=rank, semantic=semantic_rank.get(ref)),
                       verdict="supported" if kind == "verified_event" else "indexed")
        if lexical_related and not direct:
            finding["lexical_candidate"] = True
        ranked.append((order, finding))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0])[:limit]]
