"""Answer contextual questions from the persisted multimodal record."""
from difflib import SequenceMatcher
from functools import lru_cache
import re

import numpy as np

from .config import ConfigurationError, US, encode, key
from .reasoner import ModelError, array_of, choice, object_schema, short_text
from .retrieval import STOP_WORDS, tokens
from .semantic import encoder
from .telemetry import stage

SEARCH = re.compile(r"^(find|show|locate|where)\b", re.I)
DISCOVERY = re.compile(r"\b(interesting|memorable|highlights?|turning points?|shorts|youtube|surprising|notable|significant)\b")
OBJECTIVE = re.compile(r"\b(objectives?|goals?|plans?|aims?|intentions?)\b")
OUTCOME = re.compile(r"\b(successfully|complete[ds]?|completion|accomplish\w*|succeed\w*|achiev\w*|finish\w*)\b")
CONTEXT = re.compile(r"^(why|how did|what happened (before|after)|compare|contrast)\b"
                     r"|\b(discuss\w*|talk(?:ed|ing)? about|explain\w*|conversation|equipment|materials)\b")
QUOTE = re.compile(r"\b(quote|verbatim|exact words|exactly (?:said|say))\b")
IGNORE = STOP_WORDS | set(("they them their player players people session recording video during successfully "
                           "complete completed completion look looking discuss discussed talk talked equipment "
                           "objectives objective main goal goals quest exploration explored").split())
SIGNIFICANCE = set("death respawn collapse fight combat rescue encounter discovered discovery breakthrough "
                   "failure success lost found activates activated interrupts opens closes lands landing "
                   "crash escapes returns shift transitions".split())


def words(text):
    return {word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss","us","is")) else word for word in tokens(text) if word not in IGNORE}


def ordered_refs(items):
    refs = {item["id"]: item for item in items if item.get("id") and item.get("end", 0) > item.get("start", 0)}
    return sorted(refs.values(), key=lambda ref:(ref["start"], ref["id"]))


@lru_cache(maxsize=4)
def vectors(text):
    model = encoder()
    return np.concatenate([model.encode(list(text[i:i+32])) for i in range(0,len(text),32)]) if model and text else None


def episode_claims(bundle):
    result = []
    for episode in bundle["episodes"]:
        for field in ("objectives", "discussion", "outcomes", "events", "activity", "reactions"):
            claims = episode.get(field, [])
            for claim in claims if isinstance(claims, list) else [claims]:
                if claim.get("text") and claim.get("references"):
                    result.append((episode, field, claim))
    return result


def select_claims(query, claims, equipment=False):
    if not claims:
        return []
    phrases = [query]
    if equipment:
        phrases += ["equipment gear supplies materials for " + " ".join(sorted(words(query))),
                    "tools needed for " + " ".join(sorted(words(query)))]
    dense = vectors(tuple(claim["text"] for _,_,claim in claims))
    model = encoder() if dense is not None else None
    similarity = (dense @ model.encode(phrases, query=True).T).max(axis=1) if model else np.zeros(len(claims))
    terms = words(query)
    ranked = []
    for index, (episode, field, claim) in enumerate(claims):
        overlap = terms & words(claim["text"])
        score = float(similarity[index])
        if overlap or score >= .44:
            ranked.append((len(overlap), score, episode, field, claim))
    return sorted(ranked, key=lambda row:(-row[0],-row[1],row[2]["start"]))


def unique_claims(claims, limit):
    selected = []
    for claim in claims:
        if any(SequenceMatcher(None, claim["text"].casefold(), other["text"].casefold()).ratio() > .66
               for other in selected):
            continue
        selected.append(claim)
        if len(selected) == limit:
            break
    return selected


def discover(claims, query):
    candidates = []
    preference = words(query) - {"interesting", "moments", "moment", "short", "youtube", "memorable"}
    for episode, field, claim in claims:
        if field not in {"events", "outcomes", "reactions", "discussion", "objectives"}:
            continue
        refs = ordered_refs(claim["references"])
        if not refs:
            continue
        start, end = refs[0]["start"], max(ref["end"] for ref in refs)
        if end-start > 95*US:
            continue
        hits = set(tokens(claim["text"]))
        change = len(hits & SIGNIFICANCE)
        consequential = hits & {"death","respawn","combat","damage","encounter","activates","collapse",
                                "blocked","breakthrough","landed","landing","escape"}
        routine = hits & {"inventory","menu","overlay","map","interface"}
        score = 2*change + 4*len(consequential) - (2 if routine and not consequential else 0)
        score += 2*len(preference & words(claim["text"])) + (field in {"events","outcomes"})
        score += bool(any(ref.get("kind") == "visual" for ref in refs))
        if not change and score < 3:
            continue
        why = ("A visible change or action gives this clip a clear turning point." if field in {"events","outcomes"}
               else "The indexed discussion gives this moment a distinct topic or decision.")
        evidence = [item for ref in refs for item in (ref.get("evidence", []) if ref.get("kind") == "visual"
                    else [ref | {"kind":"transcript"}])]
        candidates.append((score, episode["start"], dict(id=key("discovery",start,end,claim["text"]),
            kind="episode", model="Indexed discovery", start=start,end=end,title=episode["title"],
            answer=claim["text"], relationship=why, match="related", evidence=evidence, verdict="indexed")))
    selected = []
    used = set()
    for _, episode, item in sorted(candidates,key=lambda row:(-row[0],row[2]["start"])):
        if episode in used or any(abs(item["start"] - prior["start"]) < 60*US for prior in selected):
            continue
        used.add(episode)
        selected.append(item)
        if len(selected) == 5:
            break
    return selected


def synthesize(store, reasoner, source, query, claims):
    refs = {f"E{i}": ref for i, ref in enumerate(ordered_refs(
        ref for claim in claims for ref in claim["references"])[:24], 1)}
    if not refs:
        return None
    try:
        reasoner.authorize(source, {"context", "transcripts"})
        packet = [[claim["text"], [alias for alias, ref in refs.items()
                                  if any(item["id"] == ref["id"] for item in claim["references"])]]
                  for claim in claims]
        result = reasoner.infer(source, "Answer the actual viewer question from indexed evidence only. "
            "Distinguish goals, actions and outcomes; use uncertainty for unsupported inferences. "
            "Only cite supplied E IDs. Question: " + encode(query) + " Evidence: " + encode(packet),
            object_schema(dict(answer=short_text(1400), citations=array_of(choice(refs),8),uncertainty=short_text(400))),
            transcript=True, limit=1000,kind="speech_question")
    except (ModelError, ConfigurationError):
        return None
    if not result["answer"].strip() or not result["citations"]:
        return None
    return result["answer"], ordered_refs(refs[alias] for alias in result["citations"]), result["uncertainty"]


def answer(store, reasoner, source, query, *, allow_provider):
    text = query.casefold().strip()
    if QUOTE.search(text) or (SEARCH.search(text) and not DISCOVERY.search(text)):
        return None
    discovery = bool(DISCOVERY.search(text))
    objective = bool(OBJECTIVE.search(text))
    outcome = bool(OUTCOME.search(text))
    contextual = bool(CONTEXT.search(text))
    bundle = store.multimodal(source["id"], source["context_version"])
    if not bundle or not bundle.get("episodes"):
        return None
    for item in bundle.get("questions", []):
        terms = words(item["question"])
        equivalent = tokens(item["question"]) == tokens(query) or (
            len(terms) >= 4 and terms == words(query))
        if item.get("answer") and item.get("references") and equivalent:
            return dict(answer=item["answer"], citations=ordered_refs(item["references"]),
                        mode="saved_answer", sources=["saved_discovery_answer"])
    if not (discovery or objective or outcome or contextual):
        return None
    with stage("episode_retrieval"):
        claims = episode_claims(bundle)
        if discovery:
            findings = discover(claims, query)
            return dict(answer="Suggested moments ranked from indexed actions and changes." if findings
                        else "No grounded highlights matched this request.", findings=findings,
                        mode="episode_discovery", sources=["episode_events", "episode_outcomes"])
        global_goals = objective and not outcome and bool(
            re.search(r"\b(main|overall|throughout|session|recording|whole|they|talked?|discussed)\b", text))
        if global_goals:
            goals = [(episode, claim) for episode,field,claim in claims if field == "objectives"
                     and not re.search(r"\b(offers?|asks? what|asks? whether|asks? to be told|stop recording)\b",
                                       claim["text"],re.I)]
            duration = max(item["end"] for item in bundle["episodes"])
            selected = []
            for third in range(3):
                start, end = duration*third//3, duration*(third+1)//3
                section = [(episode, claim) for episode,claim in goals if start <= episode["start"] < end]
                scored = sorted(section,key=lambda pair:(
                    -len(set(tokens(pair[1]["text"])) & {"build","gather","find","follow","travel","prepare",
                         "upgrade","craft","explore","before","breathe","lead","needed"}),
                    pair[0]["start"]))
                chosen = []
                for episode, claim in scored:
                    if any(prior["start"] == episode["start"] for prior, _ in chosen):
                        continue
                    chosen.append((episode,claim))
                    if len(chosen) == 3:
                        break
                selected.extend(claim for _,claim in sorted(chosen,key=lambda pair:pair[0]["start"]))
            selected = unique_claims(selected, 9)
            return dict(answer="Stated objectives included:\n" + "\n".join("• "+c["text"] for c in selected),
                        citations=ordered_refs(ref for c in selected for ref in c["references"]),
                        uncertainty="These are indexed statements of intent. Completion is evaluated separately.",
                        mode="indexed_objectives", sources=["all_episode_objectives"])
        equipment = bool(re.search(r"\b(equipment|gear|supplies|tools|materials)\b", text))
        ranked = select_claims(query, claims, equipment)
    terms = words(query)
    narrowed = [r for r in ranked if r[0] >= min(2,len(terms))]
    if outcome:
        goals = unique_claims((r[4] for r in narrowed if r[2] and r[3] in {"objectives","discussion"}),2)
        observed = unique_claims((r[4] for r in narrowed if r[3] == "outcomes"
                                 and terms <= words(r[4]["text"])),2)
        if goals:
            answer_text = "The indexed evidence does not establish completion. " + goals[0]["text"]
            if observed:
                answer_text = "The indexed visual outcome says: " + observed[0]["text"] + " Overall completion remains unconfirmed."
            return dict(answer=answer_text,citations=ordered_refs(ref for c in [*goals,*observed] for ref in c["references"]),
                        mode="indexed_outcome",sources=["episode_objectives","episode_outcomes"])
    if equipment:
        candidates = [r for r in ranked if r[3] in {"discussion","objectives"} and (r[0] or r[1]>=.49)]
        picks = unique_claims((r[4] for r in candidates), 5)
    elif text.startswith("why"):
        causes = [r for r in ranked if r[0] and r[3] == "objectives"
                  and re.search(r"\b(lead to|so (?:that|they|we)|in order to|because|to unlock|to reach)\b",
                                r[4]["text"], re.I)]
        picks = unique_claims([*(r[4] for r in causes), *(r[4] for r in narrowed
                                                         if r[3] in {"objectives","discussion"})], 2)
    else:
        picks = unique_claims((r[4] for r in narrowed), 5)
    if not picks:
        return dict(answer="The indexed evidence does not establish an answer to that question.",
                    mode="context_limit",sources=["multimodal_episodes"])
    if allow_provider and (re.search(r"\b(compare|contrast|differences)\b", text) or not narrowed and not equipment):
        result = synthesize(store,reasoner,source,query,picks)
        if result:
            value, refs, uncertainty = result
            return dict(answer=value,citations=refs,uncertainty=uncertainty,mode="context_answer",
                        sources=["multimodal_episodes","authorized_text_reasoning"])
    if equipment:
        prefix = "The indexed discussion mentions the following equipment and plans: "
    elif text.startswith("why"):
        prefix = "The recorded explanation connects the search to this stated objective: "
        picks = picks[:2]
    else:
        prefix = "The relevant indexed context says: "
    refs = [ref for c in picks for ref in c["references"]]
    sources = ["episode_objectives","episode_discussion","episode_observations"]
    if equipment:
        from .audio_index import speech_findings

        chosen_terms = set().union(*(words(c["text"]) for c in picks)) - words(query)
        with store.connect() as db, stage("supporting_speech"):
            speech = speech_findings(db, source["id"], query, limit=12)
        for hit in speech:
            if chosen_terms & words(hit["text"]) and words(query) & words(hit["text"]):
                refs.extend(hit["evidence"])
        if any(ref.get("kind") == "transcript" for ref in refs):
            sources.append("transcript_fts_minilm")
    return dict(answer=prefix+" ".join(c["text"] for c in picks),
                citations=ordered_refs(refs),
                uncertainty="Based on indexed speech and observations. Additional motives or causal links are unconfirmed.",
                mode="indexed_context_answer",sources=sources)
