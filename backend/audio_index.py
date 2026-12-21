"""Resumable, local-only transcription and its independent search channel."""
from collections import Counter
from difflib import SequenceMatcher
import json
from math import log
import re
from time import perf_counter

import numpy as np

from .audio_processing import RATE, SpeechProcessor, track_candidates, window_signals
from .config import US, encode
from .media import assert_original
from .retrieval import STOP_WORDS, reformulate, token_variants, tokens
from .semantic import encoder
from .speech_models import speech_label, transcriber
from .store import add_text, db_asset, invalidate_speech_context, revise
from .telemetry import progress
from .vulkan_speech import SpeechStopped

WINDOW = 30 * US
SPEECH_STOP_WORDS = set(
    "said say spoken talked talk discuss discussed speaker speech conversation transcript transcripts "
    "mentions mention about their they them she he his her its our we us you your "
    "either someone somebody anyone anybody everyone repeatedly moment moments "
    "explain explains explained explaining after before during".split())
SPEECH_QUERY_META = set(
    "only solely use used using visual visually evidence frame frames video videos recording recordings".split())


# Common English spelling changes without speculative silent-e variants.
INFLECTION_BASE = {
    "changed": "change", "changing": "change", "closed": "close", "closing": "close",
    "liked": "like", "liking": "like", "lived": "live", "living": "live",
    "making": "make", "moved": "move", "moving": "move", "prepared": "prepare", "preparing": "prepare",
    "running": "run", "saved": "save", "saving": "save", "stopped": "stop", "stopping": "stop",
    "used": "use", "uses": "use", "using": "use", "writing": "write",
}
UNINFLECTED_ENDINGS = frozenset(
    "analysis atlas awning bias business chaos gas headquarters hundred iris means news "
    "nothing physics series species spring string tennis thing things during evening morning "
    "something wedding wing".split())


def word_variants(word):
    """Keep the original term and add conservative inflection/plural lookup forms."""
    if len(word) < 4 or word in UNINFLECTED_ENDINGS or not word.isascii() or not word.isalpha():
        return {word}
    variants = {word}
    if word in INFLECTION_BASE:
        base = INFLECTION_BASE[word]
    elif word.endswith(("ies", "ied")) and len(word) > 4:
        base = word[:-3] + "y"
    elif word.endswith("es") and len(word) >= 5 and (
            word[-3] in "sxz" or word.endswith(("ches", "shes"))):
        base = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        base = word[:-1]
    elif word.endswith("ed"):
        base = word[:-2]
    elif word.endswith("ing"):
        base = word[:-3]
    else:
        variants.add(word + "s")
        return variants
    if len(base) >= 3 and base not in STOP_WORDS | SPEECH_STOP_WORDS:
        variants.add(base)
        if word not in INFLECTION_BASE and word.endswith(("ed", "ing")) and not base.endswith("e"):
            restored = base + "e"
            if restored not in STOP_WORDS | SPEECH_STOP_WORDS:
                variants.add(restored)
    return variants


def tracks(source):
    return [row for row in json.loads(source["streams"]) if row.get("codec_type") == "audio"]


def matching_tracks(source, requested):
    metadata = tracks(source)
    available = {row["index"] for row in metadata}
    if requested is not None:
        if not requested or not set(requested) <= available:
            raise ValueError("Choose one or more original audio track IDs.")
        return list(dict.fromkeys(requested))
    isolated = isolated_tracks(metadata)
    return isolated + sorted(available - set(isolated))


def isolated_tracks(metadata):
    # Numbered or generic track labels do not establish a microphone role.
    return [row["index"] for row in metadata if any(word in
            (row.get("tags", {}).get("title", "") + " " + row.get("tags", {}).get("handler_name", "")).lower()
            for word in ("isolated", "microphone", "voice chat"))]


def exact_mix(signal, mask, pieces, tracks):
    if len(tracks) < 2:
        return False
    combined = np.zeros_like(signal)
    coverage = np.zeros_like(mask)
    for track in tracks:
        pcm, valid = pieces[track]
        combined += pcm
        coverage |= valid
    return np.array_equal(mask, coverage) and (np.array_equal(signal, combined) or
                                              np.array_equal(signal, combined / len(tracks)))


def transcribe(store, source, settings, stopped, requested=None, limit=None, progress=None):
    from src.clock_audio import audio_windows

    source_id = source["id"]
    selected = matching_tracks(source, requested)
    isolated = isolated_tracks(tracks(source))
    full_selection = set(selected) == {row["index"] for row in tracks(source)}
    if not selected:
        store.update(source_id, audio_status="silent", audio_error=None)
        return
    asset = db_asset(source)
    end_at = min(asset.duration, limit * US) if limit else asset.duration
    with store.connect() as db:
        known = {(r["track"], r["start"]): (r["end"], r["status"], json.loads(r["details"]))
                 for r in db.execute("SELECT * FROM speech_checkpoint WHERE source=?", (source_id,))}
    pending = {}
    for start in range(0, end_at, WINDOW):
        end = min(start + WINDOW, end_at)
        missing = set()
        for track in selected:
            previous_end, status, details = known.get((track, start), (0, None, {}))
            override = (requested is not None and status in {"duplicate", "covered_mix", "no_speech"}
                        and details.get("track_decision") != "explicit")
            if previous_end < end or override:
                missing.add(track)
        if missing:
            pending[start] = (end, missing)
    if not pending:
        if full_selection and end_at == asset.duration and source["audio_status"] != "complete":
            store.update(source_id, audio_status="complete", audio_error=None)
        return
    speech_model = transcriber(settings)

    store.update(source_id, audio_status="working", audio_error=None)
    processor = SpeechProcessor(speech_model["path"], batch=settings.audio_batch, device=settings.audio_device,
                                model_name=speech_model["name"], fallback_model=speech_model.get("fallback_model"),
                                fallback_reason=speech_model.get("fallback_reason") or settings.speech_admission_reason,
                                stopped=stopped)
    try:
        dense = None
        started = perf_counter()
        total = sum(len(missing) for _, missing in pending.values())
        completed = 0
        aggregate = {}
        for block in range(0, end_at, 2 * WINDOW):
            starts = [start for start in (block, block + WINDOW) if start in pending]
            if not starts:
                continue
            if stopped():
                store.update(source_id, audio_status="partial")
                return
            assert_original(source)
            decode_started = perf_counter()
            signals = audio_windows(asset, starts[0], pending[starts[-1]][0], selected)
            decode_seconds = perf_counter() - decode_started
            decoded_audio_seconds = sum(int(mask.sum()) for _, mask in signals.values()) / RATE
            for start in starts:
                end, missing = pending[start]
                representatives = {track for track in selected if (track, start) in known
                                   and known[(track, start)][0] >= end
                                   and known[(track, start)][2].get("segments", 0) > 0}
                pieces = window_signals(signals, start - starts[0], end - start)
                candidates = track_candidates(pieces, selected, deduplicate=requested is None)
                for track, spans, duplicate, overlaps, vad_seconds in candidates:
                    if stopped():
                        store.update(source_id, audio_status="partial")
                        return
                    if track not in missing:
                        aggregate["vad_seconds"] = aggregate.get("vad_seconds", 0) + vad_seconds
                        continue
                    signal, mask = pieces[track]
                    covered = int(mask.sum()) / RATE
                    detected = sum(part["end"] - part["start"] for part in spans) / RATE
                    voiced_samples = sum(int(mask[part["start"]:part["end"]].sum()) for part in spans)
                    force = requested is not None and not spans and bool(signal.any())
                    # An earlier checkpoint is only a useful representative if it
                    # actually contains speech. Failed recognition cannot hide an alternate.
                    if duplicate not in representatives:
                        duplicate = None
                    mixed_from = [item for item in isolated if item in representatives]
                    covered_mix = (requested is None and spans and track not in isolated and duplicate is None
                                   and exact_mix(signal, mask, pieces, mixed_from))
                    status = ("covered_mix" if covered_mix else "duplicate" if duplicate is not None else
                              "transcribed" if spans or force else "silent" if not signal.any() else "no_speech")
                    rows = []
                    metrics = dict(pipeline="speech-first-v1", duplicate_of=duplicate, probable_overlap=overlaps,
                                   covered_by_tracks=mixed_from if covered_mix else [],
                                   track_decision="explicit" if requested is not None else status,
                                   covered_audio_seconds=covered, detected_padded_speech_seconds=detected,
                                   nonspeech_skipped_seconds=0 if force else covered - voiced_samples / RATE,
                                   duplicate_skipped_seconds=detected if duplicate is not None or covered_mix else 0,
                                   submitted_seconds=0, model_seconds=0, inference_seconds=0, device=None,
                                   vad_seconds=vad_seconds, decode_seconds=decode_seconds,
                                   decoded_audio_seconds=decoded_audio_seconds,
                                   speech_model=speech_model["name"])
                    decode_seconds = decoded_audio_seconds = 0
                    if status == "transcribed":
                        clips = [dict(start=0, end=len(signal))] if force else spans
                        rows, timings = processor.recognize(asset, track, signal, clips, start, end)
                        metrics.update(timings)
                        if force:
                            metrics["manual_unfiltered"] = True
                        if rows:
                            representatives.add(track)

                    embedding_started = perf_counter()
                    if rows and dense is None:
                        dense = encoder()
                        if dense is None:
                            raise ValueError("The existing local MiniLM snapshot is required.")
                    vectors = dense.encode([row[7] for row in rows]) if rows else []
                    metrics["embedding_seconds"] = perf_counter() - embedding_started
                    assert_original(source)
                    persisted = perf_counter()
                    with store.connect() as db:
                        removed = 0
                        if (track, start) in known:
                            old = (source_id, track, start, known[(track, start)][0])
                            db.execute("""DELETE FROM search WHERE kind='transcript' AND ref IN
                                          (SELECT id FROM transcript WHERE source=? AND track=? AND start>=? AND start<?)""", old)
                            removed = db.execute("DELETE FROM transcript WHERE source=? AND track=? AND start>=? AND start<?", old).rowcount
                        for row, vector in zip(rows, vectors, strict=True):
                            ref, _, _, _, _, left, right, text, details = row
                            if db.execute("INSERT OR IGNORE INTO transcript VALUES (?,?,?,?,?,?,?)",
                                          (ref, source_id, track, left, right, text, details)).rowcount:
                                add_text(db, "transcript", source_id, ref, left, right, text)
                            db.execute("INSERT OR REPLACE INTO transcript_embedding VALUES (?,?,?)",
                                       (ref, dense.id, vector.tobytes()))
                        if rows or removed:
                            invalidate_speech_context(db, source_id, start, end)
                        revise(db, source_id)
                        metrics.update(segments=len(rows), sqlite_before_commit_seconds=perf_counter()-persisted)
                        db.execute("INSERT OR REPLACE INTO speech_checkpoint VALUES (?,?,?,?,?,?)",
                                   (source_id, track, start, end, status, encode(metrics)))
                    metrics["sqlite_seconds"] = perf_counter() - persisted
                    completed += 1
                    for name, value in metrics.items():
                        if name.endswith("_seconds"):
                            aggregate[name] = aggregate.get(name, 0) + value
                    if progress:
                        elapsed = perf_counter() - started
                        progress(dict(completed=completed, total=total, elapsed_seconds=elapsed, device=processor.recognizer.device if processor.recognizer else None,
                                      windows_per_minute=60 * completed / elapsed, metrics=aggregate.copy(),
                                      eta_seconds=elapsed * (total - completed) / completed if completed >= 2 else None))
        store.update(source_id, audio_status="complete" if full_selection and end_at == asset.duration else "partial")

    except SpeechStopped:
        store.update(source_id, audio_status="partial")
    finally:
        processor.close()


def audio_state(store, source):
    with store.connect() as db:
        checkpoints = [dict(row) | {"details": json.loads(row["details"])} for row in db.execute(
            "SELECT * FROM speech_checkpoint WHERE source=? ORDER BY start,track", (source["id"],))]
        count = db.execute("SELECT COUNT(*) FROM transcript WHERE source=?", (source["id"],)).fetchone()[0]
    metrics = Counter()
    decisions = Counter()
    for row in checkpoints:
        details = row["details"]
        if details.get("pipeline") == "speech-first-v1":
            metrics.update({name: value for name, value in details.items() if name.endswith("_seconds")})
            decisions[row["status"]] += 1
    return dict(tracks=tracks(source), suggested_tracks=matching_tracks(source, None), status=source["audio_status"],
                processing_metrics=dict(metrics), track_decisions=dict(decisions),
                error=source["audio_error"], transcript_segments=count, duration=source["duration"],
                checkpoints=checkpoints)


def speech_windows(db, source):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='speech_checkpoint'").fetchone() is None:
        return []
    return [(row[0], row[1], row[2], row[3]) for row in db.execute(
        """SELECT track,start,end,json_extract(details,'$.speech_model') FROM speech_checkpoint
           WHERE source=? AND status='transcribed'""", (source,))]


def speech_findings(db, source, query, limit=6, *, bounds=None, observe_channels=None, semantic_quota=0,
                    lexical_only=False, overlap=False):
    cleaned = re.sub(
        r"^\s*(?:find|show(?: me)?|locate|list|give(?: me)?|identify|pick)\s+(?:the\s+)?"
        r"(?:moment|moments|part|parts|place|places|passage|passages|excerpt|excerpts|clip|clips|"
        r"scene|scenes|point|points|instance|instances)\s+(?:where|when|in which)\b\s*",
        "", query, flags=re.I,
    )
    query = cleaned or query
    raw_tokens = tokens(query)
    originals = list(dict.fromkeys(word for word in raw_tokens
                                  if word not in STOP_WORDS and word not in SPEECH_STOP_WORDS
                                  and word not in SPEECH_QUERY_META))
    originals = list(dict.fromkeys(originals + [word for word in sorted(token_variants(raw_tokens))
                                               if word not in STOP_WORDS and word not in SPEECH_STOP_WORDS
                                               and word not in SPEECH_QUERY_META]))
    if not originals:
        return []
    progress("speech")
    families = {}
    for word in originals:
        variants = word_variants(word)
        base = next(iter(variants - {word}), word)
        families.setdefault(base, set()).update(variants)
    expansions = sorted({variant for variants in families.values() for variant in variants}
                        - set(originals))[:max(0, 24-len(originals))]
    fts = " OR ".join(f'"{word}"' for word in originals + expansions)
    start,end = bounds or (0, 2**63-1)
    region = "start < ? AND end > ?" if overlap else "start >= ? AND end <= ?"
    bounds_order = (end, start) if overlap else (start, end)
    lexical = {row[0]: rank for rank, row in enumerate(db.execute(
        f"""SELECT ref FROM search WHERE search MATCH ? AND source=? AND kind='transcript'
        AND {region} ORDER BY bm25(search),start,ref LIMIT 100""",
        (fts, source, *bounds_order)), 1)}
    if lexical_only:
        if not lexical:
            return []
        placeholders = ",".join("?" for _ in lexical)
        rows = db.execute(f"""SELECT id,track,start,end,text FROM transcript WHERE source=?
                              AND id IN ({placeholders}) ORDER BY start,id""", (source, *lexical)).fetchall()
        model = None
    else:
        span = "t.start < ? AND t.end > ?" if overlap else "t.start >= ? AND t.end <= ?"
        rows = db.execute(f"""SELECT t.id,t.track,t.start,t.end,t.text,b.model,b.vector FROM transcript t
                             LEFT JOIN transcript_embedding b ON t.id=b.transcript WHERE t.source=?
                             AND {span} ORDER BY t.start,t.id""", (source, *bounds_order)).fetchall()
        model = encoder() if any(row["vector"] is not None for row in rows) else None
    queries = model.encode(reformulate(query), query=True) if model else None
    # Estimate rarity over the same bounded lexical pool for both search paths.
    # Repeated tokens in one segment contribute only once to document frequency.
    matched = {}
    for row in rows:
        if row["id"] in lexical:
            terms = token_variants(tokens(row["text"]))
            matched[row["id"]] = {base for base, variants in families.items() if variants & terms}
    frequency = Counter(base for hits in matched.values() for base in hits)
    weight = {base: 1 + log((len(matched) + 1) / (count + 1)) for base, count in frequency.items()}
    results = []
    dense = []
    windows = speech_windows(db, source)
    for row in rows:
        hits = matched.get(row["id"], set())
        score = (float((np.frombuffer(row["vector"], dtype="<f4") @ queries.T).max())
                 if model and row["model"] == model.id else 0)
        if score:
            dense.append((score,row["id"]))
        if not hits:
            if score < 0.49 or len(tokens(row["text"])) < 3:
                continue
            terms = token_variants(tokens(row["text"]))
            hits = {base for base, variants in families.items() if variants & terms}
        strength = sum(weight.get(base, 1) for base in sorted(hits))
        evidence = {name: row[name] for name in ("id", "track", "start", "end", "text")}
        results.append(((-len(hits), -score, -strength, lexical.get(row["id"], 101)),
                        evidence | dict(kind="transcript", verdict="indexed", match="direct" if hits else "related",
                                        model=speech_label(windows, row["track"], row["start"]), answer=row["text"],
                                        search_hits=len(hits), search_strength=round(strength, 4),
                                        search_dense=round(score, 4),
                                        evidence=[evidence | {"kind": "transcript"}])))
    if observe_channels is not None:
        observe_channels(rows, lexical, {ref:rank for rank,(_,ref) in
                          enumerate(sorted(dense,key=lambda item:-item[0]),1)})
    ranked = sorted(results, key=lambda pair: pair[0])
    semantic = [candidate for rank, candidate in ranked if rank[0] == 0]
    selected = []
    quota = min(semantic_quota, max(0, limit - 1))
    for candidate in semantic:
        if len(selected) >= quota:
            break
        if (len(tokens(candidate["text"])) >= 3
                and all(abs(candidate["start"] - row["start"]) >= 12_000_000 for row in selected)):
            selected.append(candidate)
    reserved = {row["id"] for row in selected}
    for _, candidate in ranked:
        if candidate["id"] in reserved:
            continue
        normalized = " ".join(tokens(candidate["text"]))
        duplicate = next((item for item in selected if item["track"] != candidate["track"]
                          and min(item["end"], candidate["end"]) > max(item["start"], candidate["start"])
                          and SequenceMatcher(None, " ".join(tokens(item["text"])), normalized).ratio() >= .86), None)
        if duplicate:
            duplicate["evidence"].extend(candidate["evidence"])
        elif len(selected) < limit:
            selected.append(candidate)
    return sorted(selected, key=lambda row: row["id"] in reserved)
