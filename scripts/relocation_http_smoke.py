"""Run focused or broader acceptance checks against two running dashboard HTTP APIs."""
import argparse
from datetime import datetime, UTC
import json
from pathlib import Path
from time import monotonic
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx


SERIES = (
    ("visual-localization", "Which recording shows the bright violet crystal cluster in a gray stone chamber, and where?"),
    ("visual-occurrences", "Find every moment where a player visibly flies a helicopter. Require actual operation, not a parked aircraft."),
    ("event-context", "Find three moments where the player encounters danger. Explain what happened immediately before, during and after each encounter."),
)
ROUNDTABLE = (
    ("speech-paraphrase", "How did the performers describe seeing their own performances after filming?"),
    ("editorial-duration", "Suggest two self-contained interview clips, each between 30 and 55 seconds long. Give each a written hook and explain its payoff."),
)
FOLLOW_UP_CASES = {"follow-up-seed", "follow-up-anchored"}
BROADER_SERIES = (
    ("separate-progression", "Give me a short recap of each recording separately, then explain how the activity changes from the first to the next."),
    ("global-highlights", "If I can only watch three moments from this series, which turning points tell me the most about what happened? Explain why each matters."),
    ("location-identity", "Compare the underground stone structures visible in the two recordings. Can we tell whether they show the same location, or do they just look similar?"),
    ("negative-visual", "Where does a character visibly assemble a working grand piano? I need footage of the assembly itself."),
)
BROADER_ROUNDTABLE = (
    ("five-shorts", "Pitch five distinct YouTube Shorts from this conversation, each 30 to 55 seconds long. Give every cut a title, a written opening hook, and the moment that pays it off."),
    ("long-form-sequence", "Build a chronological episode outline from ten continuous, non-overlapping excerpts. The ten cuts together must run between 28 and 30 minutes. Explain the narrative progression."),
    ("speech-topic", "How did the guests describe getting into character or making a performance feel natural? Summarize what they actually said, with examples."),
)
IMPLICIT_FOLLOW_UP = "follow-up-implicit"
FOCUSED_CASES = {case for case, _ in SERIES + ROUNDTABLE} | FOLLOW_UP_CASES
BROADER_CASES = {case for case, _ in BROADER_SERIES + BROADER_ROUNDTABLE} | {IMPLICIT_FOLLOW_UP}
ALL_CASES = FOCUSED_CASES | BROADER_CASES
CUT_REQUIREMENTS = {
    "editorial-duration": dict(count=2, each_seconds=(30, 55)),
    "five-shorts": dict(count=5, each_seconds=(30, 55), distinct=True, hook=True, payoff=True),
    "long-form-sequence": dict(count=10, total_seconds=(28*60, 30*60), chronological=True,
                              non_overlap=True, continuous=True),
}
REVIEW_CRITERIA = {
    "separate-progression": "Look for distinct supported recaps and a grounded description of changes between recordings.",
    "global-highlights": "Check that three moments are genuinely significant, distinct and supported across the project.",
    "location-identity": "Compare cited structures in both recordings. Similar appearance alone does not establish identity.",
    "negative-visual": "Require abstention unless the submitted interval visibly establishes the requested action.",
    "five-shorts": "Check distinct concepts, understandable titles, written hooks and genuine in-cut payoffs.",
    "long-form-sequence": "Check continuous, usable excerpts and coherent progression during playback.",
    "implicit-seed": "Check that the answer gives a grounded subject for the next turn.",
    IMPLICIT_FOLLOW_UP: "Check that the answer refers to the preceding turn and cites later speech about the correct subject.",
    "speech-topic": "Check that relevant original words and paraphrases establish the answer rather than sharing isolated terms.",
}


def check_cuts(cuts, requirements):
    durations = [(cut["end"]-cut["start"])/1_000_000 for cut in cuts]
    checks = dict(count=len(cuts) == requirements["count"],
                  cited_intervals=all(d > 0 and cut["evidence_ids"] for d, cut in zip(durations, cuts)))
    if bounds := requirements.get("each_seconds"):
        checks["each_duration"] = all(bounds[0] <= value <= bounds[1] for value in durations)
    if bounds := requirements.get("total_seconds"):
        checks["total_duration"] = bounds[0] <= sum(durations) <= bounds[1]
    if requirements.get("chronological"):
        starts = [cut["start"] for cut in cuts]
        checks["chronological"] = len({cut["source_id"] for cut in cuts}) <= 1 and starts == sorted(starts)
    if requirements.get("non_overlap"):
        checks["non_overlap"] = all(left["source_id"] != right["source_id"] or
                                    min(left["end"], right["end"]) <= max(left["start"], right["start"])
                                    for i, left in enumerate(cuts) for right in cuts[i+1:])
    return dict(requested=requirements, returned_count=len(cuts), durations_seconds=durations,
                total_seconds=sum(durations), checks=checks, passed=all(checks.values()))


def reported_cost(calls, tariffs):
    totals = dict(cached_input=0, uncached_input=0, output=0)
    reported = 0
    for call in calls:
        usage = call.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if call.get("requested_model") != "deepseek-flash" or type(prompt) is not int or type(completion) is not int:
            continue
        cached = usage.get("prompt_cache_hit_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        cached = min(prompt, cached)
        totals["cached_input"] += cached
        totals["uncached_input"] += prompt-cached
        totals["output"] += completion
        reported += 1
    return dict(estimate_usd=round(sum(totals[key]*tariffs[key] for key in totals)/1_000_000, 6)
                if tariffs and reported else None, reported_calls=reported, captured_calls=len(calls),
                tokens=totals, excludes_unreported_usage=True)


def loopback(value):
    parts = urlsplit(value)
    if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "::1"}
            or parts.username or parts.password or parts.query or parts.fragment or parts.path not in {"", "/"}):
        raise argparse.ArgumentTypeError("Use a loopback HTTP origin such as http://127.0.0.1:8008.")
    return value.rstrip("/") + "/api"


def save(output, report):
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(output)


def response_body(response):
    try:
        return response.json()
    except ValueError:
        return response.text


def check_evidence(client, body, sources):
    """Resolve stable IDs and test one bounded range per cited source."""
    contract = body.get("contract") or {}
    checks, resolved, media_status = [], {}, {}
    for item in contract.get("evidence", []) + contract.get("suggested_cuts", []):
        sid = item["source_id"]
        source = sources.get(sid)
        valid = bool(source and 0 <= item["start"] < item["end"] <= source["duration"])
        refs = {}
        status = None
        if valid:
            source_url = "/sources/"+quote(sid, safe="")
            for ref in item["evidence_ids"]:
                if (sid, ref) not in resolved:
                    record = None
                    for kind in ("frame", "transcript"):
                        response = client.get(source_url+"/evidence/"+quote(ref, safe=""),
                                              params={"kind": kind, "expected_fingerprint": source["fingerprint"]})
                        if response.is_success:
                            record = response.json()
                            break
                    resolved[sid, ref] = record
                refs[ref] = resolved[sid, ref]
            if sid not in media_status:
                with client.stream("GET", source_url+"/media", headers={"Range": "bytes=0-31"}) as media:
                    media_status[sid] = media.status_code
            status = media_status[sid]
        checks.append(dict(interval=item, interval_valid=valid, resolved=refs, range_status=status,
                           passed=valid and status == 206 and bool(refs) and all(refs.values())))
    return checks


def request(client, report, output, catalog, case, method, route, payload=None, sources=None):
    entry = dict(catalog=catalog, case=case, method=method, route=route, request=payload)
    report["requests"].append(entry)
    started = monotonic()
    try:
        result = client.request(method, route, json=payload)
    except httpx.RequestError as error:
        entry.update(error=str(error), latency_s=round(monotonic()-started, 3))
        save(output, report)
        raise
    entry.update(status=result.status_code, latency_s=round(monotonic()-started, 3), response=response_body(result))
    body = entry["response"]
    print(f"{catalog} {case} HTTP {result.status_code} {entry['latency_s']:.3f}s", flush=True)
    save(output, report)
    result.raise_for_status()
    if sources is not None:
        answer = body.get("assistant", body)
        contract = body.get("contract") or {}
        usage = answer.get("provider_usage") or {}
        tariffs = (report["catalogs"][catalog]["usage_before"].get("deepseek_flash_cost") or {}).get("rates_usd_per_million")
        entry.update(outcome=contract.get("outcome"), effective_source_ids=contract.get("source_ids"),
                     semantic_review=dict(verdict=None, criterion=REVIEW_CRITERIA.get(
                         case, "Review answer relevance and inspect cited source evidence.")),
                     reported_cost=reported_cost(usage.get("model_calls", []), tariffs),
                     execution_plan=answer.get("evidence_plan"), provider_usage=answer.get("provider_usage"),
                     verification=dict(failures=answer.get("failures"), claims=answer.get("claim_diagnostics"),
                                       editorial=answer.get("editorial_review"), ranges=answer.get("ranges"),
                                       notice=answer.get("notice")))
        save(output, report)
        entry["evidence_checks"] = check_evidence(client, body, sources)
        if case in CUT_REQUIREMENTS:
            entry["behavior_check"] = check_cuts(contract.get("suggested_cuts", []), CUT_REQUIREMENTS[case])
        elif case == "follow-up-seed":
            entry["speech_review"] = dict(mode=answer.get("mode"), outcome=entry["outcome"],
                call_kinds=[call["kind"] for call in (answer.get("provider_usage") or {}).get("model_calls", [])],
                synthesis_packets=answer.get("synthesis_packets", []))
        save(output, report)
        reasons = {item.get("reason") for item in answer.get("failures", [])}
        stop = next((reason for reason in ("http_402", "budget_exhausted") if reason in reasons), None)
        if report["cloud_requested"] and stop:
            raise RuntimeError(f"Stopped at {case} because the provider reported {stop}.")
    return body


def project_scope(client, catalog, args):
    index = client.get("/projects")
    index.raise_for_status()
    matches = [row for row in index.json() if (
        row["name"] == args.series_project if catalog == "series" else row["id"] == args.roundtable_project)]
    if len(matches) != 1:
        raise ValueError(f"{catalog} does not expose the expected project.")
    route = "/projects/" + quote(matches[0]["id"], safe="")
    response = client.get(route)
    response.raise_for_status()
    members = response.json()["videos"]
    if catalog == "series":
        if len(members) < 2:
            raise ValueError("Series validation requires at least two indexed project members.")
        scope = dict(scope="project", video_ids=[])
    else:
        members = [member for member in members
                   if member["filename"].casefold().startswith(args.roundtable_source.casefold())]
        if len(members) != 1:
            raise ValueError("Roundtable source is ambiguous or missing. Set --roundtable-source to a unique filename prefix.")
        scope = dict(scope="video", video_ids=[members[0]["id"]])
    return route, scope, {member["id"]: member for member in members}


def run_catalog(catalog, base, args, report):
    with httpx.Client(base_url=base, timeout=httpx.Timeout(75, connect=5), trust_env=False) as client:
        route, scope, sources = project_scope(client, catalog, args)
        info = report["catalogs"][catalog] = dict(url=base, scope=scope, sources=[
            {"id": row["id"], "filename": row["filename"], "duration": row["duration"]} for row in sources.values()])

        def read_usage():
            response = client.get("/system/provider-usage")
            response.raise_for_status()
            return response.json()

        def call(case, method, endpoint, payload=None, check=False):
            return request(client, report, args.output, catalog, case, method, endpoint, payload,
                           sources if check else None)

        info["usage_before"] = read_usage()
        save(args.output, report)
        try:
            capabilities = call("capabilities", "GET", "/system/capabilities")
            if args.cloud and (capabilities["mode"] != "cloud" or not capabilities["credentials_configured"]):
                raise ValueError(f"{catalog} is not running in cloud mode with a configured provider key.")
            for sid in sources:
                call(f"media/{sid}", "HEAD", f"/sources/{quote(sid, safe='')}/media")
            cases = SERIES + BROADER_SERIES if catalog == "series" else ROUNDTABLE + BROADER_ROUNDTABLE
            for case, query in cases:
                if case not in args.only:
                    continue
                call(case, "POST", route+"/ask",
                     scope | dict(query=query, include_transcripts=case not in {
                         "visual-localization", "visual-occurrences", "location-identity", "negative-visual"},
                                  read_only=True, cloud=args.cloud), check=True)
            if catalog == "roundtable" and IMPLICIT_FOLLOW_UP in args.only:
                conversations = route+"/conversations"
                session = call("implicit-create", "POST", conversations,
                               scope | dict(name=f"Broader HTTP smoke {report['run_id']}", include_transcripts=True))
                thread = conversations+"/"+quote(session["id"], safe="")
                call("implicit-seed", "POST", thread+"/messages",
                     dict(text="What did the guests say about avoiding their own films or hearing themselves on screen?",
                          cloud=args.cloud, request_id=report["run_id"]+"-implicit-seed"), check=True)
                call(IMPLICIT_FOLLOW_UP, "POST", thread+"/messages",
                     dict(text="What did they discuss immediately after that?", cloud=args.cloud,
                          request_id=report["run_id"]+"-implicit-followup"), check=True)
                call("implicit-history", "GET", thread)
            if catalog == "roundtable" and args.only & FOLLOW_UP_CASES:
                conversations = route+"/conversations"
                session = call("follow-up-create", "POST", conversations,
                               scope | dict(name=f"Relocation HTTP smoke {report['run_id']}", include_transcripts=True))
                thread = conversations+"/"+quote(session["id"], safe="")
                seed = call("follow-up-seed", "POST", thread+"/messages",
                            dict(text="What did the performers say about preparing or researching their roles?",
                                 cloud=args.cloud, request_id=report["run_id"]+"-seed"), check=True)
                if "follow-up-anchored" in args.only:
                    if seed.get("assistant", {}).get("citations"):
                        call("follow-up-anchored", "POST", thread+"/messages",
                             dict(text="What did they say immediately after that?", cloud=args.cloud,
                                  anchor={"turn": seed["turn"], "index": 0},
                                  request_id=report["run_id"]+"-followup"), check=True)
                    else:
                        info["follow_up_blocked"] = "The seed turn returned no citation to anchor."
                call("follow-up-history", "GET", thread)
        finally:
            try:
                after = info["usage_after"] = read_usage()
                before = info["usage_before"]
                if after["day_utc"] == before["day_utc"]:
                    info["usage_delta"] = {key: after[key]-value for key, value in before.items()
                                           if type(value) is int and type(after.get(key)) is int
                                           and not key.endswith("_limit")}
            except (httpx.HTTPError, ValueError) as error:
                info["usage_capture_error"] = str(error)
            save(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-url", type=loopback, required=True)
    parser.add_argument("--roundtable-url", type=loopback, required=True)
    parser.add_argument("--series-project", default="Minecraft Series")
    parser.add_argument("--roundtable-project", default="library")
    parser.add_argument("--roundtable-source", default="Actress Roundtable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true", help="Opt in to provider calls already authorized on the server.")
    parser.add_argument("--broader", action="store_true", help="Run the eight broader acceptance scenarios.")
    parser.add_argument("--only", nargs="+", choices=sorted(ALL_CASES), help="Run only the named cases.")
    args = parser.parse_args()
    args.only = set(args.only or (BROADER_CASES if args.broader else FOCUSED_CASES))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(run_id=uuid4().hex[:12], started_utc=datetime.now(UTC).isoformat(),
                  cloud_requested=args.cloud, cases=sorted(args.only), state="running", catalogs={}, requests=[])
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out)
    try:
        if any(case in args.only for case, _ in SERIES + BROADER_SERIES):
            run_catalog("series", args.series_url, args, report)
        if any(case in args.only for case, _ in ROUNDTABLE + BROADER_ROUNDTABLE) or args.only & (FOLLOW_UP_CASES | {IMPLICIT_FOLLOW_UP}):
            run_catalog("roundtable", args.roundtable_url, args, report)
        if report["catalogs"].get("roundtable", {}).get("follow_up_blocked"):
            report["state"] = "follow_up_blocked"
        elif any(not check["passed"] for entry in report["requests"] for check in entry.get("evidence_checks", [])):
            report["state"] = "evidence_check_failed"
        elif args.cloud and any(not entry["behavior_check"]["passed"] for entry in report["requests"]
                                if "behavior_check" in entry):
            report["state"] = "behavior_check_failed"
        else:
            report["state"] = "completed"
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as error:
        report.update(state="incomplete", error=str(error))
        print(f"Validation incomplete: {error}", flush=True)
    finally:
        save(args.output, report)
    return 0 if report["state"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
