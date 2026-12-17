"""Relevance and scope checks for conversational evidence."""
import json
import re

from .grounded_evidence import episode_rows, salient_words
from .project_discovery import saved_event_rows
from .project_facts import ACTIONS, PAST
from .retrieval import ACTION_WORDS, STOP_WORDS


STORIES = re.compile(r"\b(?:stor(?:y|ies)|anecdotes?|personal experiences?)\b", re.I)
STORY_SELECTION = re.compile(r"\b(?:most|interesting|notable|best|memorable|select|highlight|several|[2-8]|two|three|four|five|six|seven|eight)\b", re.I)
STORY_SIGNAL = re.compile(r"\b(?:recall\w*|remember\w*|anecdot\w*|recount\w*|shared how|describ\w* (?:how|when|her|his|their)|experience\w*|stor(?:y|ies)|growing up|used to|when (?:i|we|she|he|they))\b", re.I)
LAUGHTER = r"laugh\w*|chuckl\w*|giggl\w*"
REACTION_TERMS = LAUGHTER + r"|gasp\w*|applaud\w*|applaus\w*|cheer\w*|clapp\w*|startl\w*|flinch\w*|tearful|wip\w* (?:away )?tears|jump\w* back"
REACTIONS = re.compile(r"\b(?:" + REACTION_TERMS + r"|reactions?|react(?:s|ed|ing)?)\b", re.I)
AUDIO_ONLY = re.compile(r"\b(?:hear|audible|sound of|audio of|off.scr(?:een|een))\b", re.I)
FILLER = salient_words("they them their these those find found show shown locate point where when what which who why how did does do can could would footage video clip recording thing things item items moment moments someone anybody anyone people person speakers participants participant talk talks talked talking say says said discuss discussion discussed mention mentions shared happens happening happened about during look looking similar relate related support evidence")
REQUEST_META = {
    "only", "solely", "use", "transcript", "transcripts", "visual", "visually",
    "evidence", "frame", "frames", "fram", "recording", "recordings", "video",
    "videos", "speaker", "speakers", "either", "both",
}
VISUAL_CONCEPTS = [salient_words(group + " " + " ".join(word + "s" for word in group.split())) for group in (
    "route road path pathway trail passage bridge footbridge corridor",
    "room chamber hall interior enclosure",
)]
QUERY_ACTIONS = salient_words(" ".join(set(ACTION_WORDS) | ACTIONS | set(PAST)
                                      | {"use", "used", "get", "got", "have", "had"}))
TIME_SCOPE = salient_words("at around near before after first last final beginning starting opening "
                           "ending end start middle halfway part portion interval seconds minutes hours "
                           "tell give few couple toward towards about description describe occur")
TEMPORAL_SUMMARY_COMMAND = re.compile(
    r"^\s*(?:please\s+)?(?:analy[sz]e|summari[sz]e|recap|break down|"
    r"(?:give|provide)(?: me| us)?\s+(?:an?|the)\s+(?:(?:brief|short|quick|detailed)\s+)?"
    r"(?:summary|overview|recap|analysis)(?: of)?)\b"
    r"(?:\s+(?:only|just)\b)?", re.I)
COUNT_WORDS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8,
                   nine=9, ten=10, eleven=11, twelve=12, fifteen=15, twenty=20)


def requested_count(query):
    words = "|".join(COUNT_WORDS)
    found = re.search(r"\b(1[0-9]|20|[1-9]|" + words + r")\b", query, re.I)
    if not found:
        return 5
    value = found[1].casefold()
    return int(value) if value.isdigit() else COUNT_WORDS[value]


def global_stories(query):
    return bool(STORIES.search(query) and STORY_SELECTION.search(query)
                and not re.search(r"\b(?:before|after)\s+\S", query, re.I))


COUNT_SCOPE = salient_words("one two three four five six seven eight nine ten eleven twelve fifteen twenty "
                            "thirty forty fifty sixty few couple several half minute minutes second seconds "
                            "hour hours")
REQUEST_VERBS = salient_words("explain explains explained explaining describe describes described describing "
                              "tell tells told telling try tries tried trying attempt attempts attempted attempting")
MODALITY_SCAFFOLD = salient_words("be been being seen see visible shown place setting surroundings screen happening")
FORMAT_SCAFFOLD = salient_words("separate separately result results timestamp timestamps include including provide "
                                "relevant evidence supporting group grouped across both each eventually later afterwards "
                                "subsequently ultimately finally")


def topics(query):
    # An explicit subject takes precedence over who was speaking or what tool was requested.
    subject = re.search(r"\b(?:about|regarding|concerning)\s+(.+)", query, re.I)
    return salient_words(subject[1] if subject else query) - FILLER - STOP_WORDS - REQUEST_META


def question_topics(query, *, prefer_subjects=False):
    terms = {word for word in topics(query) - TIME_SCOPE - COUNT_SCOPE - REQUEST_VERBS - MODALITY_SCAFFOLD - FORMAT_SCAFFOLD if not word.isdecimal()}
    return (terms - QUERY_ACTIONS or terms) if prefer_subjects else terms


TEMPORAL_META = salient_words("compare contrast both day days recording recordings video videos session sessions "
                              "clip clips part parts roundtable lesson series episode chapter footage discussion "
                              "conversation begin begins start starts opening ending end")
TEMPORAL_GENERIC = salient_words("very really just actually roughly approximately exactly around right show shown "
                                 "see seen visible visually ask asked asking accomplish accomplished accomplishes "
                                 "happen happened happening do does did get got make made want wants wanted tell say "
                                 "said mention mentioned discuss discussed talk talked explain describe work works "
                                 "worked mean means meant use used using thing things detail details more bit")


GENERIC_TEMPORAL_QUESTION = re.compile(
    r"\bwhat\b.{0,90}\b(?:shown|seen|visible|happening|happens?|happened|accomplish(?:ed|es|ing)?|"
    r"ask(?:ing|ed)?|doing|done|do|did)\b", re.I)


def temporal_topics(query, *, explicit_range=False):
    """Separate a request to summarize an interval from the subjects named inside it."""
    if TEMPORAL_SUMMARY_COMMAND.match(query):
        explicit_subject = bool(re.search(r"\b(?:about|regarding|concerning)\s+", query, re.I))
        if not explicit_subject and re.search(r"\bwith\b", query, re.I):
            explicit_subject = not bool(re.search(r"\b(?:session|recordings?|videos?)\s+with\b", query, re.I))
        if not explicit_subject:
            return set()
    subject = TEMPORAL_SUMMARY_COMMAND.sub("", query)
    terms = question_topics(subject, prefer_subjects=True) - TEMPORAL_META - TEMPORAL_GENERIC
    generic_question = bool(GENERIC_TEMPORAL_QUESTION.search(query) and not re.search(r"\bwith\b", query, re.I))
    about = re.search(r"\b(?:about|regarding|concerning)\s+(.+)", subject, re.I)
    if generic_question:
        if not about:
            return set()
        subject_terms = (question_topics(about[1], prefer_subjects=True)
                         - TEMPORAL_META - TEMPORAL_GENERIC)
        if not subject_terms:
            return set()
    return terms - {"between"} if explicit_range else terms


def relevant(row, terms, *, spoken=False):
    evidence = row.get("evidence", [])
    if spoken and not any(ref["kind"] == "transcript" for ref in evidence):
        return False
    if not terms:
        return True
    text = " ".join((row["answer"], row.get("support_text", ""), row.get("context_text", "")))
    words = salient_words(text) - FILLER
    shared = words & terms
    if not spoken:
        shared |= {term for group in VISUAL_CONCEPTS if words & group for term in terms & group}
    minimum = 1 if spoken or len(terms) < 3 else 2
    return len(shared) >= minimum


def visual_reaction_query(query):
    visible_response = re.search(r"\b(?:visibl\w*|on.screen|facial|body language)\b",query,re.I) and re.search(
        r"\b(?:respond\w*|responses?|expressions?)\b",query,re.I)
    if visible_response:
        return True
    if not REACTIONS.search(query):
        return False
    if re.search(r"\b(?:visibly|on.screen|expressions?)\b", query, re.I):
        return True
    return not bool(re.search(r"\b(?:said|say|discuss|discussed|talked|spoken|quote)\b", query, re.I))


def reaction_records(store, source, query, speech):
    wanted = re.compile(r"\b(?:" + (LAUGHTER if re.search(LAUGHTER, query, re.I)
        and not re.search(r"\breactions?\b", query, re.I) else REACTION_TERMS) + r")\b", re.I)

    def signal(text):
        return any(not re.search(r"\b(?:not|no|never|without|pretend\w*|talk\w* about|said|says|recalled|described|story about)\b",
                                 text[max(0, match.start()-26):match.start()], re.I)
                   for match in wanted.finditer(text))

    if AUDIO_ONLY.search(query):
        return []
    sid, version = source["id"], source["context_version"]
    bundle = store.multimodal(sid, version) or {}
    with store.connect() as db:
        rows = [row for row in saved_event_rows(db, sid, False) if signal(row["answer"])]
        rows.extend(row for row in episode_rows(db, source, bundle.get("episodes", []), speech)
                    if row["kind"] == "episode_reactions" and signal(row["answer"])
                    and any(ref["kind"] == "frame" for ref in row["evidence"]))
        for item in db.execute("SELECT id,start,end,body FROM observation WHERE source=? AND context_key=?",
                               (sid, version or "")):
            body = json.loads(item["body"])
            if body.get("used_transcript"):
                continue
            clues = [text for text in [*body.get("activities", []), *body.get("events", []),
                     *body.get("state_changes", []), body.get("progression", "")] if signal(text)]
            if clues and body.get("evidence"):
                rows.append(dict(item) | dict(video_id=sid, kind="ai_observation", answer=clues[0],
                    evidence=body["evidence"], uncertainty=body.get("uncertainty", "")))
    # Frame evidence can suggest a reaction. Speech excerpts alone do not establish one.
    return [row | {"evidence": [ref for ref in row["evidence"] if ref.get("kind", "frame") == "frame"]}
            for row in rows]


def distinct_story(row, selected):
    for other in selected:
        if row["video_id"] != other["video_id"]:
            continue
        if row.get("episode_start",row["start"]) == other.get("episode_start",other["start"]) or (
                max(row["start"],other["start"]) < min(row["end"],other["end"])
                and row["kind"]==other["kind"]=="source_utterances"):
            return False
        terms, other_terms = topics(row["answer"]), topics(other["answer"])
        if len(terms & other_terms) / max(1, len(terms | other_terms)) >= .55:
            return False
    return True


def story_records(store, source, query=""):
    bundle = store.multimodal(source["id"], source["context_version"]) or {}
    from .source_units import utterance_units

    with store.connect() as db:
        candidates = [row for row in episode_rows(db, source, bundle.get("episodes", []), True)
                      if row["kind"] == "episode_discussion"]
        candidates.extend(row for row in utterance_units(db,source["id"]) if row["narrative"])
    subject = re.search(r"\b(?:stor(?:y|ies)|anecdotes?|experiences?) (?:about|regarding) (.+)", query, re.I)
    if subject:
        terms = question_topics(subject[1])
        candidates = [row for row in candidates if relevant(row, terms, spoken=True)]
    for row in candidates:
        text = row["answer"]
        row["story_score"] = row.get("story_score",0) + (3 * bool(STORY_SIGNAL.search(text)) +
            bool(STORY_SIGNAL.search(row.get("support_text", ""))) + min(len(topics(text)), 24) / 24)
    return [row for row in candidates if row["story_score"] >= 1 and len(topics(row["answer"])) >= 4]


def select_stories(rows, sources, limit):
    # Retrieve globally. Use time only as a deterministic tie-break for otherwise equal candidates.
    chosen = []
    for row in sorted(rows, key=lambda row: (-row["story_score"], row["start"], row["id"])):
        if distinct_story(row, chosen):
            chosen.append(row)
            if len(chosen) == limit:
                break
    return chosen
