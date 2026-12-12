"""Exercise the isolated series through the real dashboard API and local MCP SDK."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import asyncio
import json
from pathlib import Path
import site
import sys
from time import monotonic, perf_counter, sleep

import httpx

from backend.config import DATA_ROOT, ROOT

WORK = DATA_ROOT / "minecraft-series"
QUESTIONS = (
    "What happened across both recordings?",
    "How did progress change between the two sessions?",
    "Which objectives continued from Day 7 into Day 8?",
    "Which objectives were completed, and which remain unresolved?",
    "What are the most interesting moments across both recordings?",
    "Suggest five Shorts ideas using these recordings.",
)


def get(client, route):
    response = client.get(route)
    response.raise_for_status()
    return response.json()


def ask(client, project, query, ids=(), *, cloud):
    return client.post(f"/projects/{project}/ask", json=dict(
        query=query, scope="video" if ids else "project", video_ids=list(ids), cloud=cloud,
        include_transcripts=True, read_only=True))


def readiness(client, manifest):
    project, day7, day8 = (manifest[k] for k in ("project","day7","day8"))
    before = get(client,f"/sources/{day8}")
    known = ask(client,project,"What is this recording about?",[day7],cloud=False)
    together = ask(client,project,"What happened across both recordings?",cloud=False)
    after = get(client,f"/sources/{day8}")
    scope_state = "changed_during_check" if (before["readiness"]["conversation"]["ready"] !=
                                             after["readiness"]["conversation"]["ready"]) else "stable"
    if scope_state == "stable":
        assert together.status_code == (200 if after["readiness"]["conversation"]["ready"] else 409), together.text
    known.raise_for_status()
    answer = known.json()
    result = dict(day7_status=known.status_code, day7_citations=len(answer["findings"]),
                  day8=after["readiness"]["conversation"], day8_ingestion=after["ingestion"]["state"],
                  project_status=together.status_code, scope_state=scope_state,
                  project_blocker=together.json().get("detail"))
    (WORK/"readiness-acceptance.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def verify_citations(client, answer, sources):
    seen = set()
    checked = []
    for row in answer.get("findings", []):
        for hit in row.get("citations") or [row]:
            sid = hit["video_id"]
            assert sid in sources and 0 <= hit["start"] < hit["end"] <= sources[sid]["duration"], hit["id"]
            for ref in hit["evidence"]:
                key = sid,ref["id"],ref["kind"]
                if key in seen:
                    continue
                resolved = client.get(f"/sources/{sid}/evidence/{ref['id']}", params={
                    "kind": ref["kind"], "expected_fingerprint": sources[sid]["fingerprint"]})
                resolved.raise_for_status()
                found = resolved.json()
                assert found["id"] == ref["id"] and found["kind"] == ref["kind"]
                for field in ("time","pts","time_base") if ref["kind"]=="frame" else ("start","end","track"):
                    assert found[field] == ref[field]
                seen.add(key)
            checked.append(dict(video_id=sid, start=hit["start"], end=hit["end"],
                                playback=f"/api/sources/{sid}/media", evidence=len(hit["evidence"])))
    for sid in {row["video_id"] for row in checked}:
        with client.stream("GET",f"/sources/{sid}/media",headers={"Range":"bytes=0-31"}) as media:
            assert media.status_code == 206, media.status_code
            assert media.headers["content-range"].startswith("bytes 0-31/")
            assert len(media.read())==32
    return checked


def acceptance(client, manifest, held_out):
    project = manifest["project"]
    sources = {manifest[k]:get(client,f"/sources/{manifest[k]}") for k in ("day7","day8")}
    if not all(s["readiness"]["conversation"]["ready"] for s in sources.values()):
        raise SystemExit("Both recordings must be conversationally ready before paid acceptance.")
    context = get(client,f"/projects/{project}/context")
    if context.get("partial"):
        raise SystemExit("The project relationship projection must finish before paid acceptance.")
    (WORK/"project-context.json").write_text(json.dumps(context,indent=2,ensure_ascii=False),encoding="utf-8")
    report = WORK/"cross-video-acceptance.jsonl"
    done = {item["query"] for line in report.read_text(encoding="utf-8").splitlines()
            if (item:=json.loads(line)).get("http")==200} if report.exists() else set()
    for query in (*QUESTIONS,*held_out):
        if query in done:
            continue
        start=perf_counter()
        reply=ask(client,project,query,cloud=True)
        item=dict(query=query,split="held-out" if query in held_out else "development",
                  seconds=round(perf_counter()-start,3),http=reply.status_code)
        if reply.is_success:
            item["result"]=reply.json()
            item["checked_citations"]=verify_citations(client,item["result"],sources)
        else:
            item["failure"]=reply.json().get("detail")
        with report.open("a",encoding="utf-8") as out:
            out.write(json.dumps(item,ensure_ascii=False)+"\n")
        print(query,reply.status_code,item["seconds"],
              sorted({row["video_id"] for row in item.get("checked_citations",[])}),flush=True)


async def mcp(base, client, manifest):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    recipient="minecraft-series-local-sdk"
    sid7,sid8=manifest["day7"],manifest["day8"]
    permission=dict(recipient=recipient,projects=[manifest["project"]],sources={
        sid:dict(fingerprint=get(client,f"/sources/{sid}")["fingerprint"],modalities=["findings","context"])
        for sid in (sid7,sid8)})
    grant=WORK/"mcp-local-sdk-grant.json"
    grant.write_text(json.dumps(permission,indent=2),encoding="utf-8")
    parameters=StdioServerParameters(command=sys.executable,args=["-B",str(ROOT/"scripts/mcp_stdio.py")],
        cwd=str(ROOT),env=dict(VIDEO_MCP_URL=base,VIDEO_MCP_RECIPIENT=recipient,VIDEO_MCP_GRANT=str(grant)))
    async with stdio_client(parameters) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()
            async def call(name, **arguments):
                result=await session.call_tool(name,arguments)
                assert not result.isError, result.content
                return result.structuredContent or json.loads(result.content[0].text)
            project=manifest["project"]
            projects=await call("list_projects")
            assert {item["id"] for item in projects["projects"]} == {project}
            videos=await call("list_videos",project_id=project)
            assert {item["id"] for item in videos["videos"]} == {sid7,sid8}
            assert all("transcript_segments" not in row["coverage"] for row in videos["videos"])
            evidence_search=await call("search_moments",scope="video",video_id=sid7,project_id=project,
                                       question="Find a Water Elemental.")
            evidence=None
            for group in evidence_search.get("results",[]):
                if group.get("intervals"):
                    interval=group["intervals"][0]
                    if interval.get("evidence_ids"):
                        evidence=await call("get_evidence",finding_id=interval["finding_id"],
                                            evidence_id=interval["evidence_ids"][0],include_image=True)
                        assert evidence["source_id"] == sid7 and evidence["image_status"]=="consent_required"
                        break
            project_search=await call("search_moments",scope="project",project_id=project,
                                      question="Find a wooden deck.")
            project_intervals = {group["source_id"]: len(group.get("intervals", []))
                                 for group in project_search.get("results", [])}
            assert set(project_intervals) <= {sid7,sid8}
            context=await call("get_context",project_id=project)
            result=dict(projects=projects,videos=videos,context_status=context["status"],
                        evidence=evidence,project_intervals=project_intervals,transport="local MCP SDK over stdio",hosted_codex_agent_tested=False)
            (WORK/"mcp-acceptance.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
            return {"project":project,"videos":len(videos["videos"]),"context":context["status"],
                    "evidence_permissions_checked":bool(evidence),"project_interval_counts":project_intervals}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("readiness","live","mcp"))
    p.add_argument("--port",type=int,default=8010)
    p.add_argument("--wait", type=int, default=0, help="Seconds to wait for automatic Day 8 readiness.")
    p.add_argument("--held-out",type=Path,help="Private JSON array of questions selected from independently reviewed evidence.")
    args=p.parse_args()
    manifest=json.loads((WORK/"workspace.json").read_text(encoding="utf-8"))
    base=f"http://127.0.0.1:{args.port}/api"
    with httpx.Client(base_url=base,timeout=50,trust_env=False) as client:
        if args.action=="readiness":
            print(json.dumps(readiness(client,manifest),indent=2))
        elif args.action=="mcp":
            print(json.dumps(asyncio.run(asyncio.wait_for(mcp(base,client,manifest),45)),indent=2))
        else:
            if args.wait:
                until = monotonic() + args.wait
                while True:
                    source = get(client, f"/sources/{manifest['day8']}")
                    job = source["ingestion"]
                    if source["readiness"]["conversation"]["ready"] and job["state"] == "complete":
                        context = get(client, f"/projects/{manifest['project']}/context")
                        if not context.get("partial"):
                            break
                    if job["state"] in {"error", "partial", "paused", "cancelled", "waiting_authorization"}:
                        raise SystemExit(f"Automatic ingestion stopped in {job['state']}: {job['error']}")
                    if monotonic() >= until:
                        raise SystemExit("Day 8 is still processing at the monitoring deadline.")
                    sleep(10)
            held_out=json.loads(args.held_out.read_text(encoding="utf-8")) if args.held_out else []
            acceptance(client,manifest,held_out)


if __name__=="__main__":
    main()
