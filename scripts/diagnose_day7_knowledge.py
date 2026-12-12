"""Read-only Day 7 audit and opt-in, text-only DeepSeek comparison."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from threading import Event, RLock
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import DATA_ROOT, ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, encode
from backend.conversational import (DRAFT, RELATION_FILLER, answer_limits, answer_prompt, converse, local_plan,
                                    missing_closing_evidence, normalize_draft, playable_rows, provider_failure,
                                    review_claims)
from backend.conversation_knowledge import playback_segments
from backend.deadline import Budget
from backend.engine import Engine
from backend.grounded_evidence import EPISODE_FIELDS, episode_rows, inspect_claim, observation_answer, scoped_reference
from backend.media import ANCHOR
from backend.project_discovery import discovery_pool
from backend.project_facts import words
from backend.project_knowledge import ProjectKnowledge
from backend.projects import LIBRARY, Projects
from backend.reasoner import ModelError, Reasoner
from backend.reasoner_errors import QueryStopped
from backend.store import Store
from backend.telemetry import Profile


QUESTIONS = (
    "Explain the entire recording like a story.",
    "What were the main objectives, how did they progress, and what remained unresolved?",
    "Suggest five compelling short-form video ideas grounded in actual events.",
)
VISUAL_FIELDS = ("environment", "visible_entities", "activities", "events", "state_changes",
                 "progression", "uncertainty")
UNITS = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def measure(value):
    payload = value if isinstance(value, str) else encode(value)
    size = len(payload.encode("utf-8"))
    return dict(utf8_bytes=size, proxy_tokens=max(sum(1 for _ in UNITS.finditer(payload)), (size + 3) // 4))


class Snapshot(Store):
    """Read the original once. Any projection refresh operates on disposable memory."""
    def __init__(self, path):
        self.uri = f"file:knowledge-diagnostic-{uuid4().hex}?mode=memory&cache=shared"
        self.keeper = sqlite3.connect(self.uri, uri=True)
        try:
            original = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            try:
                original.execute("PRAGMA query_only=ON")
                original.backup(self.keeper)
            finally:
                original.close()
        except BaseException:
            self.keeper.close()
            raise

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()


class PacketCaptured(Exception):
    pass


class OfflineReasoner:
    def authorize(self, source, modalities):
        pass

    def infer(self, source, prompt, schema, *, kind, **options):
        if kind != "conversation_plan":
            raise RuntimeError("No network inference is permitted in packet capture.")
        return {"requests": []}


def capture_a(store, settings, source, query):
    engine = Engine.__new__(Engine)
    engine.settings, engine.store = settings, store
    engine.projects, engine.project_knowledge = Projects(store), ProjectKnowledge(store)
    engine.reasoner, engine.guard, engine.readers = OfflineReasoner(), RLock(), Counter()
    captured = {}

    def capture(prompt, packet, aliases, navigation, ranking, answer, selected):
        captured.update(prompt=prompt, packet=packet, aliases=aliases, navigation=navigation,
                        ranking=ranking, fallback=answer, fallback_refs=[row["id"] for row in selected],
                        compact=isinstance(navigation, dict) and "schema" in navigation)
        raise PacketCaptured

    try:
        result = converse(engine, LIBRARY, [source["id"]], query, True, True, Event(),
                          persist=False, observe_packet=capture)
    except PacketCaptured:
        return captured
    return dict(prompt="", packet={}, aliases={}, navigation=[], ranking=result["ranking"],
                fallback=result["answer"], fallback_refs=[], no_production_packet=True,
                tools=result["tools"], notice=result["notice"])


def transcript_passages(rows, duration, query):
    """Select relevant excerpts across the timeline using saved text only."""
    terms = words(query) - {"recording", "story", "explain", "entire", "main", "actual", "grounded",
                            "video", "ideas", "compelling", "short", "five", "suggest"}
    signals = re.compile(r"\b(?:because|decided|agreed|found|we (?:need|must|should|will)|"
                         r"didn.t|couldn.t|managed|finished|finally)\b", re.I)
    bins = [[] for _ in range(6)]
    for row in rows:
        if len(row["text"].split()) < 7:
            continue
        score = 3 * len(terms & words(row["text"])) + 2 * bool(signals.search(row["text"]))
        if score:
            bins[min(5, row["start"] * 6 // duration)].append((score, row))
    return [row for bucket in bins for _, row in sorted(bucket, key=lambda pair: (
        -pair[0], pair[1]["start"], pair[1]["id"]))[:8]]


def load_records(store, source):
    sid, version = source["id"], source["context_version"]
    with store.connect() as db:
        observations = [dict(row) | {"body": json.loads(row["body"])} for row in db.execute(
            "SELECT id,start,end,body FROM observation WHERE source=? AND context_key=? ORDER BY start,id",
            (sid, version))]
        speech = [dict(row) for row in db.execute(
            "SELECT id,start,end,track,text FROM transcript WHERE source=? ORDER BY start,id", (sid,))]
        coverage = {table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE source=?", (sid,)).fetchone()[0]
                    for table in ("frame", "event")}
        coverage["visual_anchors"] = db.execute(
            "SELECT COUNT(*) FROM frame WHERE source=? AND flags & ?", (sid, ANCHOR)).fetchone()[0]
    multimodal, visual = store.multimodal(sid, version) or {}, store.overview(sid, version) or {}
    if not multimodal.get("complete") or not observations:
        raise ValueError("The selected Day 7 index does not contain the complete saved context.")
    events = [row for row in discovery_pool(store, [source], True) if row["kind"] == "verified_event"]
    return observations, speech, multimodal, visual, events, coverage


def expanded(store, source, records, query, strategy, baseline):
    observations, speech, multimodal, visual, events, _ = records
    aliases, packet = {}, {}
    editorial = bool(baseline["ranking"])
    sid = source["id"]

    def add(row):
        name = f"E{len(aliases) + 1}"
        aliases[name] = row | {"editorial": editorial}
        refs = [{"id": ref["id"], "kind": ref["kind"]} |
                {key: ref[key] for key in ("time", "start", "end", "track") if key in ref}
                for ref in row["evidence"]]
        packet[name] = dict(video=1, id=row["id"], start_us=row["start"], end_us=row["end"],
                            kind=row["kind"], text=row["answer"], source_context=row.get("support_text", ""),
                            uncertainty=row.get("uncertainty", ""), evidence=refs, editorial=editorial)
        return name

    episodes, provenance = [], []
    with store.connect() as db:
        for episode in multimodal["episodes"]:
            supported = playable_rows(store, list(episode_rows(db, source, [episode], True)), {sid: source}, True)
            claim_aliases = {}
            for row in supported:
                claim_aliases.setdefault((row["kind"], row["answer"]), []).append(add(row))
            outline = {key: episode[key] for key in ("title", "start", "end", "uncertainty") if key in episode}
            for field in EPISODE_FIELDS:
                claims = episode.get(field) or []
                outline[field] = []
                for claim in [claims] if isinstance(claims, dict) else claims:
                    content = claim.get("text", "").strip()
                    references = claim_aliases.get(("episode_" + field, content), [])
                    outline[field].append(dict(refs=references) if references else dict(text=content, refs=[]))
                    if content:
                        saved = claim.get("references", [])
                        provenance.append(dict(episode_start=episode["start"], field=field,
                                               saved_refs=len(saved), resolved_refs=sum(
                                                   scoped_reference(db, source, ref, True) is not None for ref in saved),
                                               playable_aliases=references))
            episodes.append(outline)
    event_ids = [add(row) for row in playable_rows(store, events, {sid: source}, True)]
    context = dict(overview={key: multimodal[key] for key in ("overview", "uncertainty") if key in multimodal},
                   episodes=episodes, significant_events=event_ids)
    if strategy == "C":
        locators = [dict(id=row["id"], start=row["start"], end=row["end"], video_id=sid,
                         kind="ai_observation", answer=observation_answer(row["body"]),
                         evidence=row["body"].get("evidence", [])) for row in observations]
        observation_ids = {row["id"]: add(row) for row in playable_rows(store, locators, {sid: source}, True)}
        context["visual_observations"] = [
            dict(id=row["id"], start=row["start"], end=row["end"], ref=observation_ids.get(row["id"]),
                 **{key: row["body"][key] for key in VISUAL_FIELDS if key in row["body"]})
            for row in observations]
        passages = transcript_passages(speech, source["duration"], query)
        context["transcript_passages"] = [add(dict(row, video_id=sid, kind="transcript", answer=row["text"],
                                                       evidence=[row | {"kind": "transcript"}])) for row in passages]
        context["visual_overview"] = {key: visual[key] for key in ("title", "overview", "uncertainties")
                                      if key in visual}
    # Preserve the production instruction and output schema. The appended context is uncitable
    # unless a field names an alias in the supplied evidence map.
    support_ids, draft_packet = {}, {}
    for alias, row in packet.items():
        support = row["source_context"]
        locator = support_ids.setdefault(support, f"S{len(support_ids) + 1}") if support else None
        draft_packet[alias] = {k: row[k] for k in ("video", "start_us", "end_us", "kind", "text")}
        if locator:
            draft_packet[alias]["support_excerpt"] = locator
        if row["uncertainty"]:
            draft_packet[alias]["uncertainty"] = row["uncertainty"]
    context["support_excerpts"] = {locator: excerpt for excerpt, locator in support_ids.items()}
    return dict(prompt=answer_prompt(query, draft_packet, context, baseline["ranking"]),
                packet=packet, draft_packet=draft_packet, aliases=aliases, navigation=context, ranking=baseline["ranking"],
                fallback=baseline["fallback"], fallback_refs=baseline["fallback_refs"],
                episode_provenance=provenance)


def audit(records, provenance):
    observations, speech, multimodal, visual, events, coverage = records
    inventory = {}
    for key, value in (("visual_observations", observations), ("multimodal_episodes", multimodal["episodes"]),
                       ("visual_overview_text", visual.get("overview", "")),
                       ("multimodal_overview_text", multimodal.get("overview", "")),
                       ("visual_overview_with_chapters", visual),
                       ("transcript_records", speech), ("transcript_text", "\n".join(r["text"] for r in speech))):
        inventory[key] = measure(value)
    counts = dict(coverage, visual_observations=len(observations), transcript_segments=len(speech),
                  episodes=len(multimodal["episodes"]), visual_chapters=len(visual.get("chapters", [])),
                  playable_verified_events=len(events))
    statuses = Counter((row["field"], "playable" if row["playable_aliases"] else
                        "unresolved" if row["saved_refs"] else "no_saved_reference") for row in provenance)
    return dict(counts=counts, sizes=inventory,
                episode_reference_totals=dict(saved=sum(row["saved_refs"] for row in provenance),
                                              resolved=sum(row["resolved_refs"] for row in provenance)),
                episode_provenance=[dict(field=f, status=s, count=n) for (f, s), n in sorted(statuses.items())])


def episode_coverage(aliases, episodes):
    explicit = {row["episode_start"] for row in aliases if "episode_start" in row}
    intersected = [ep["title"] for ep in episodes if any(
        row["start"] < ep["end"] and row["end"] > ep["start"] for row in aliases)]
    return dict(explicit_episodes=[ep["title"] for ep in episodes if ep["start"] in explicit],
                omitted_episode_claim_groups=[ep["title"] for ep in episodes if ep["start"] not in explicit],
                overlapping_episodes=intersected)


def packet_audit(bundle, episodes):
    aliases = list(bundle["aliases"].values())
    context = bundle["navigation"] if isinstance(bundle["navigation"], dict) else {}
    return dict(prompt=measure(bundle["prompt"]), evidence=measure(bundle.get("draft_packet", bundle["packet"])),
                navigation=measure(bundle["navigation"]), evidence_rows=len(aliases),
                evidence_kinds=dict(Counter(row["kind"] for row in aliases)),
                visual_observations=len(context.get("visual_observations", [])),
                transcript_passages=len(context.get("transcript_passages", [])),
                **episode_coverage(aliases, episodes))


class RawProfile(Profile):
    def __init__(self):
        super().__init__()
        self.raw = []

    def record(self, request, packet, response, elapsed, kind, **metadata):
        super().record(request, packet, response, elapsed, kind, **metadata)
        self.raw.append(dict(kind=kind, content=response["choices"][0]["message"].get("content")))


def compare(reasoner, source, bundle, episodes=()):
    started, calls = perf_counter(), 0
    profile = RawProfile()
    cancelled = Event()

    def invoke(prompt, schema, tokens, kind):
        nonlocal calls
        calls += 1
        with Budget(min(started + 55, perf_counter() + 25), cancelled).use():
            return reasoner.infer(source, prompt, schema, transcript=True, limit=tokens, kind=kind,
                                  normalize=normalize_draft if kind == "conversation_answer" else None)

    retained, diagnostics, failure_codes, trace, requested_more, raw_refs = [], [], [], [], [], set()
    with profile.use():
        try:
            claim_limit, output_limit = answer_limits(bundle.get("compact", False), bundle["ranking"])
            raw = invoke(bundle["prompt"], DRAFT, output_limit, "conversation_answer")
            requested_more = raw["more"]
            raw_refs = {ref for claim in raw["claims"] if isinstance(claim, dict) and isinstance(claim.get("refs"), list)
                        for ref in claim["refs"] if isinstance(ref, str) and ref in bundle["aliases"]}
            retained, diagnostics, review_error = review_claims(
                raw, bundle["aliases"], bundle["packet"], invoke, 0, bundle["ranking"], claim_budget=claim_limit)
            if review_error:
                failure_codes.append(provider_failure(review_error, cancelled, "claim_review"))
            accepted = Counter((claim["text"], tuple(claim["refs"])) for claim in retained)
            rejected = {row["claim"]: row["reason"] for row in diagnostics if row.get("state") != "retained"}
            repaired = {row["claim"] for row in diagnostics if row.get("state") == "retained"}
            for i, original in enumerate(raw["claims"], 1):
                claim, validation = inspect_claim(original, bundle["aliases"], editorial=bool(bundle["ranking"]))
                identity = (claim["text"], tuple(claim["refs"])) if claim else None
                if claim and i in repaired:
                    identity = next((item for item in accepted if accepted[item] and item[0] == claim["text"]
                                     and set(claim["refs"]) <= set(item[1])), identity)
                if identity is not None and accepted[identity] and i not in rejected:
                    accepted[identity] -= 1
                    state = "repaired" if original.get("refs") != list(identity[1]) else "retained"
                    trace.append(dict(claim=i, state=state, reason="review_supported" if validation == "needs_review"
                                      else validation, refs=list(identity[1])))
                else:
                    trace.append(dict(claim=i, state="rejected" if i in rejected else "omitted",
                                      reason=rejected.get(i, "output_limit_or_unselected")))
            if profile.raw:
                raw_count = len(json.loads(profile.raw[0]["content"])["claims"])
                trace.extend(dict(claim=i, state="omitted", reason="output_claim_limit")
                             for i in range(len(raw["claims"]) + 1, raw_count + 1))
        except (ModelError, ConfigurationError, QueryStopped) as error:
            failure_codes.append(provider_failure(error, cancelled, "synthesis"))
    usage_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    usage = {key: sum(call["usage"][key] for call in profile.calls if (call.get("usage") or {}).get(key) is not None)
             for key in usage_fields
             if any((call.get("usage") or {}).get(key) is not None for call in profile.calls)}
    refs = dict.fromkeys(alias for claim in retained for alias in claim["refs"])
    return dict(raw=profile.raw, final_claims=retained, claim_trace=trace, failures=failure_codes,
                final_answer=("\n".join(("Inference — " if claim["type"] == "inference" else "")
                                        + claim["text"] + " [" + ", ".join(claim["refs"]) + "]"
                                        for claim in retained) if retained else bundle["fallback"]),
                fallback_used=not retained, fallback_refs=bundle["fallback_refs"] if not retained else [],
                playable_citations={alias: bundle["aliases"][alias]["evidence"] for alias in refs},
                editorial_playback=[dict(title=claim["title"], segments=playback_segments(
                    [bundle["aliases"][ref] for ref in claim["refs"]])) for claim in retained if claim["type"] == "editorial"],
                raw_cited_episode_coverage=episode_coverage([bundle["aliases"][alias] for alias in raw_refs], episodes),
                final_cited_episode_coverage=episode_coverage([bundle["aliases"][alias] for alias in refs], episodes),
                requested_more_unexecuted=requested_more, usage_totals=usage, calls=calls,
                elapsed_seconds=round(perf_counter()-started, 3), **profile.metrics())


def api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    for path in (ROOT / ".env",):
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, _, value = line.partition("=")
                if name.strip() == "DEEPSEEK_API_KEY" and value.strip():
                    return value.strip().strip("'\"")
    raise ValueError("Set DEEPSEEK_API_KEY in the environment or dashboard .env.")


def replay_saved(compact=False):
    run = "20261208T105956Z-407a3748" if compact else "20261208T103317Z-bbd9e74c"
    folder = DATA_ROOT / "day7-knowledge-diagnostic" / run
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    for case in report["cases"]:
        if "comparison" not in case:
            continue
        comparison = case["comparison"]
        saved = {item["kind"]: json.loads(item["content"]) for item in comparison["raw"]}
        packet = json.loads((folder / case["packet_file"]).read_text(encoding="utf-8"))
        aliases = packet["alias_manifest"]
        editorial = case["question"] == QUESTIONS[2]
        ranking = {"requested": 5} if editorial else None
        reviewed = saved.get("conversation_claim_review", {"verdicts": []})
        reviewed_indices = {verdict["claim"] for verdict in reviewed["verdicts"]}
        draft = saved["conversation_answer"]
        retained, diagnostics, _ = review_claims(draft, aliases, {}, lambda *_: reviewed, 0, ranking)
        counts = Counter(item["reason"] for item in diagnostics)
        print(f"{case['strategy']} {case['question']} raw={len(draft['claims'])} "
              f"reviewed={len(reviewed_indices)} old_retained={len(comparison['final_claims'])} "
              f"retained={len(retained)} diagnostics={dict(counts)}")
        if compact and case["production_tool"] == "overview":
            wire = json.loads(packet["prompt"].rsplit(" Evidence: ", 1)[1])
            for trace in comparison["claim_trace"]:
                if trace["reason"] != "invalid_evidence_id":
                    continue
                i = trace["claim"]
                raw = draft["claims"][i - 1]
                absent = [ref for ref in raw["refs"] if ref not in aliases or ref not in wire]
                _, validation = inspect_claim(raw, aliases)
                print(f"  Claim {i}: aliases={','.join(raw['refs'])}; absent={absent}; "
                      f"structural_result={validation}; saved_verdict={i in reviewed_indices}")
            cited = [aliases[ref] for claim in retained for ref in claim["refs"]]
            print("  Saved closing evidence:", [row.get("episode", row["id"])
                                               for row in missing_closing_evidence(list(aliases.values()), cited)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-deepseek-text", action="store_true",
                        help="Authorize text from the saved Day 7 index for this one diagnostic to api.deepseek.com.")
    parser.add_argument("--compact-only", action="store_true", help="Run the three production compact packets only.")
    parser.add_argument("--replay-saved", action="store_true", help="Replay saved verdicts locally without provider calls.")
    parser.add_argument("--replay-compact-saved", action="store_true", help="Replay the latest compact run offline.")
    parser.add_argument("--max-proxy-tokens", type=int, default=96000)
    parser.add_argument("--max-prompt-bytes", type=int, default=320000)
    options = parser.parse_args()
    if options.replay_saved or options.replay_compact_saved:
        if options.authorize_deepseek_text:
            parser.error("Saved replay runs offline and cannot be combined with provider authorization.")
        replay_saved(options.replay_compact_saved)
        return
    pilot = json.loads((DATA_ROOT / "phase3/pilot-source.json").read_text(encoding="utf-8-sig"))
    store = Snapshot((DATA_ROOT / "phase3/original.sqlite3").resolve())
    reasoner = None
    try:
        source = store.source(pilot["source_id"])
        settings = Settings(provider="deepseek", cloud_enabled=True, reasoner_url=DEEPSEEK_URL, reasoner_model=DEEPSEEK_MODEL,
                            reasoner_version=DEEPSEEK_VERSION, api_key=api_key() if options.authorize_deepseek_text
                            else "offline-packet-capture", query_seconds=30, timeout=25,
                            auto_index=False, ingest_reasoning=False)
        records = load_records(store, source)
        bundles = []
        provenance = None
        for query in QUESTIONS:
            baseline = capture_a(store, settings, source, query)
            if options.compact_only:
                if provenance is None:
                    provenance = expanded(store, source, records, query, "B", baseline)["episode_provenance"]
                bundles.append(dict(compact=baseline))
            else:
                high_level = expanded(store, source, records, query, "B", baseline)
                provenance = high_level["episode_provenance"]
                bundles.append(dict(A=baseline, B=high_level, C=expanded(store, source, records, query, "C", baseline)))
        report = dict(model=DEEPSEEK_MODEL, endpoint=DEEPSEEK_URL, audit=audit(records, provenance), cases=[],
                      proxy="max(UTF-8 bytes / 4 rounded up, Unicode word and punctuation units)",
                      budget=dict(max_proxy_tokens=options.max_proxy_tokens, max_prompt_bytes=options.max_prompt_bytes,
                                  maximum_generations=3 if options.compact_only else 9,
                                  maximum_claim_reviews=3 if options.compact_only else 9),
                      scope="Day 7 only; indexed text; no video, image or audio payload",
                      protocol=("Production compact packets only; one synthesis and up to one review per question."
                                if options.compact_only else
                                "Production deterministic routing for A; same synthesis and claim review for A/B/C."),
                       evaluation_status="Manual scoring pending. Provider claim review is not ground truth.",
                       evaluation_rubric=["major activities and omitted episodes", "narrative coherence",
                                         "supported objectives, outcomes and unresolved plans",
                                         "editorial usefulness and playable intervals",
                                         "citation correctness and unsupported claims"])
        if options.authorize_deepseek_text:
            # The explicit flag grants this run only, in memory, for the pinned source revision
            # and official model. Reasoner still checks both modalities on every call.
            with store.connect() as db:
                db.executemany("INSERT OR REPLACE INTO consent VALUES (?,?,?,?)", [
                    (source["id"], source["fingerprint"], settings.model_scope, encode(["context"])),
                    (source["id"], source["fingerprint"], settings.model_scope + "/speech", "[]")])
            reasoner = Reasoner(settings, store)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        directory = DATA_ROOT / "day7-knowledge-diagnostic" / name
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / "report.json"
        stopped = False
        for index, (query, comparison) in enumerate(zip(QUESTIONS, bundles), 1):
            for strategy, bundle in comparison.items():
                packet = packet_audit(bundle, records[2]["episodes"])
                plan = local_plan(query)
                exceeds_budget = (packet["prompt"]["proxy_tokens"] > options.max_proxy_tokens or
                                  packet["prompt"]["utf8_bytes"] > options.max_prompt_bytes)
                case = dict(question=query, strategy=strategy, packet=packet, production_tool=plan[0]["tool"],
                            exceeds_budget=exceeds_budget)
                if plan[0]["tool"] == "relationships":
                    case["production_objective_filter_terms"] = sorted(
                        word for word in words(query) - RELATION_FILLER if len(word) > 2)
                report["cases"].append(case)
                if bundle.get("no_production_packet"):
                    case.update(status="no_production_packet", local_answer=bundle["fallback"],
                                local_notice=bundle["notice"])
                elif not reasoner:
                    case["status"] = "local_audit_only"
                elif exceeds_budget:
                    case["status"] = "over_budget"
                elif stopped:
                    case["status"] = "stopped_after_provider_error"
                else:
                    case["status"] = "ran"
                    packet_file = f"question-{index}-{strategy}.json"
                    case["packet_file"] = packet_file
                    (directory / packet_file).write_text(json.dumps({
                        "prompt": bundle["prompt"], "alias_manifest": bundle["aliases"],
                    }, ensure_ascii=False, indent=2), encoding="utf-8")
                    try:
                        case["comparison"] = compare(reasoner, source, bundle, records[2]["episodes"])
                    except KeyboardInterrupt:
                        case["status"] = "interrupted"
                        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                        raise
                    stopped = any(item["reason"] in {"authorization", "http_401", "http_402", "http_403",
                                                       "rate_limit", "provider_transport"}
                                  for item in case["comparison"]["failures"])
                target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"{strategy} {case['status']}: {packet['prompt']['proxy_tokens']:,} proxy tokens, "
                      f"{packet['prompt']['utf8_bytes']:,} bytes, {packet['evidence_rows']} evidence rows", flush=True)
        print(f"Local report: {target}", flush=True)
    finally:
        if reasoner:
            reasoner.close()
        store.keeper.close()


if __name__ == "__main__":
    main()
