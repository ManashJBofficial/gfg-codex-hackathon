"""Locally recognized visible text with native frame provenance."""
import re
import unicodedata


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def near_phrase(term, words):
    """Allow one OCR character substitution in a multiword phrase with an exact word anchor."""
    parts = term.split()
    if len(parts) < 2 or sum(map(len, parts)) < 8:
        return False
    for offset in range(len(words) - len(parts) + 1):
        pairs = list(zip(parts, words[offset:offset + len(parts)]))
        differences = [(a, b) for a, b in pairs if a != b]
        if len(differences) != 1 or not any(a == b and len(a) >= 4 for a, b in pairs):
            continue
        a, b = differences[0]
        if len(a) == len(b) >= 4 and sum(x != y for x, y in zip(a, b)) == 1:
            return " ".join(words[offset:offset + len(parts)])
    return False


def screen_matches(store, sid, query, limit=4):
    with store.connect() as db:
        return screen_matches_db(db, sid, query, limit)


def screen_matches_db(db, sid, query, limit=4):
    query = " " + normalize(query) + " "
    if len(query)<6:
        return []
    candidates = db.execute("""SELECT st.text,st.normalized,st.samples,f.id,f.time,s.duration
            FROM screen_text st JOIN frame f ON f.id=st.frame
            JOIN source s ON s.id=f.source WHERE f.source=? AND st.fingerprint=s.fingerprint
            ORDER BY instr(?, ' ' || st.normalized || ' ') DESC,st.samples DESC,length(st.normalized) DESC,f.time""",(sid,query)).fetchall()
    words = query.split()
    seen, findings = set(), []
    for row in candidates:
        term = row["normalized"]
        if term in seen or not (len(term.split())>=2 or len(term)>=5 and row["samples"]>=2):
            continue
        exact = f" {term} " in query
        requested = term if exact else near_phrase(term, words)
        if not requested:
            continue
        seen.add(term)
        t,fid = row["time"],row["id"]
        findings.append(dict(id=fid,video_id=sid,kind="screen_text",match="direct" if exact else "related",start=max(0,t-500_000),
            end=min(row["duration"],t+600_000), requested_text=requested,
            answer=f"OCR candidate: “{row['text']}”.",
            uncertainty=("Local OCR reading of a sampled frame." if exact else
                         "Approximate OCR text match. Verify the spelling against the original frame."), evidence=[dict(kind="frame",id=fid,time=t,
                image_url=f"/api/evidence/{fid}")]))
        if len(findings)==limit:
            break
    return findings
