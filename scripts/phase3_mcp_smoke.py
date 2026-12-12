"""Exercise real stdio MCP calls, no-write search and a local model-selected tool call."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import asyncio
import json
import os
from pathlib import Path
import site
import sqlite3
import sys

# A pip --target directory does not process pywin32's .pth on PYTHONPATH alone.

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.config import DATA_ROOT, ROOT

DATA = DATA_ROOT / "phase3"
TOOLS = {"get_context", "search_moments", "get_evidence", "list_projects", "list_videos"}


def decode(result):
    if result.isError:
        raise RuntimeError(str(result.content))
    if result.structuredContent is not None:
        return result.structuredContent
    return json.loads(result.content[0].text)


def counts(database):
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in
                ("source", "frame", "observation", "event", "investigation", "verification")}


def launcher(pilot, grant=None):
    env = {"PYTHONPATH": os.pathsep.join([str(ROOT)]),
           "PYTHONDONTWRITEBYTECODE": "1",
           "VIDEO_MCP_URL": f"http://127.0.0.1:{pilot['port']}/api",
           "VIDEO_MCP_RECIPIENT": "local-protocol-and-llama-review"}
    if grant:
        env["VIDEO_MCP_GRANT"] = str(grant)
    launcher_script = ROOT / "scripts/mcp_stdio.py"
    return StdioServerParameters(command=sys.executable, args=["-B", str(launcher_script)],
                                 env=env, cwd=str(ROOT))


def choose_tool(tools, source_id):
    definitions = [{"type": "function", "function": dict(name=tool.name,
                    description=tool.description, parameters=tool.inputSchema)} for tool in tools]
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=60) as local:
        response = local.post("http://127.0.0.1:8081/v1/chat/completions", json=dict(
            model="dashboard-qwen",
            messages=[{"role": "system", "content": "Use one supplied tool to answer. Call it with the specified video ID."},
                      {"role": "user", "content": f"Read the indexed summary and context coverage for video ID {source_id}."}],
            tools=definitions, tool_choice="auto", temperature=0, max_tokens=180,
        ))
        response.raise_for_status()
        choice = response.json()["choices"][0]["message"]
        if choice.get("tool_calls"):
            selected = choice["tool_calls"][0]["function"]
            return selected["name"], json.loads(selected["arguments"]), "native_tool_call"
        fallback = local.post("http://127.0.0.1:8081/v1/chat/completions", json=dict(
            model="dashboard-qwen", temperature=0, max_tokens=125,
            messages=[{"role": "user", "content":
                       "Select the best registered MCP tool for reading the video summary and coverage. "
                       + json.dumps([{"name": tool.name, "description": tool.description} for tool in tools])}],
            response_format={"type": "json_schema", "json_schema": {"name": "selection", "schema": {
                "type": "object", "properties": {"name": {"type": "string", "enum": sorted(TOOLS)}},
                "required": ["name"], "additionalProperties": False,
            }}},
        ))
        fallback.raise_for_status()
        chosen = json.loads(fallback.json()["choices"][0]["message"]["content"])["name"]
        return chosen, {"scope": "video", "video_id": source_id}, "structured_tool_selection"


async def main():
    pilot = json.loads((DATA / "pilot-source.json").read_text(encoding="utf-8"))
    sid = pilot["source_id"]
    database = Path(pilot["database"])
    with httpx.Client(trust_env=False, timeout=10) as client:
        source = client.get(f"http://127.0.0.1:{pilot['port']}/api/sources/{sid}").json()
    grant = DATA / "mcp-local-test-grant.json"
    grant.write_text(json.dumps({"recipient": "local-protocol-and-llama-review", "sources": {
        sid: {"fingerprint": source["fingerprint"], "modalities": ["context", "findings", "frames"]}
    }}, indent=2), encoding="utf-8")
    checks = {"deny_by_default": False}
    before = counts(database)
    async with stdio_client(launcher(pilot)) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = decode(await session.call_tool("get_context", {"scope": "project"}))
            assert result["status"] == "consent_required" and "videos" not in result
            checks["deny_by_default"] = True
    async with stdio_client(launcher(pilot, grant)) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            catalogue = (await session.list_tools()).tools
            assert {tool.name for tool in catalogue} == TOOLS
            assert all(tool.annotations.readOnlyHint for tool in catalogue)
            scope = {"scope": "video", "video_id": sid}
            context = decode(await session.call_tool("get_context", scope))
            assert context["status"] == "ok" and context["videos"][0]["coverage"]["indexed_us"] >= 4_000_000_000
            result = decode(await session.call_tool("search_moments", scope | {
                "question": "Where can I see violet crystals surrounded by gray stone?"
            }))
            assert result["status"] == "ok" and result["results"][0]["source_id"] == sid
            hits = result["results"][0]["intervals"]
            fallback = next(item for item in context["videos"][0]["observations"] if item["evidence_ids"])
            finding = next((item for item in hits if item["evidence_ids"]), fallback)
            ref = {"finding_id": finding["finding_id"], "evidence_id": finding["evidence_ids"][0]}
            metadata = decode(await session.call_tool("get_evidence", ref))
            assert metadata["status"] == "ok" and "pts" in metadata
            image = await session.call_tool("get_evidence", ref | {"include_image": True})
            assert not image.isError and any(item.type == "image" for item in image.content)
            name, arguments, protocol = choose_tool(catalogue, sid)
            assert name == "get_context", name
            assert arguments.get("video_id", sid) == sid
            agent = decode(await session.call_tool(name, arguments | scope))
            assert agent["status"] == "ok" and agent["videos"][0]["source_id"] == sid
            checks.update(tools=sorted(TOOLS), live_search_verdict=result["results"][0]["verdict"],
                          image_timestamp_us=metadata["time_us"], native_pts=metadata["pts"],
                          context_status=agent["videos"][0]["context_status"],
                          agent_model="dashboard-qwen via loopback", agent_choice=name,
                          agent_tool_selection=protocol, actual_agent_call=True)
    after = counts(database)
    assert before == after, (before, after)
    checks["persistent_rows_unchanged"] = before == after
    (DATA / "mcp-smoke.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
