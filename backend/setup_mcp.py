"""Create the local grant used by the existing independent stdio MCP bridge."""
import json
import sys
from importlib.util import find_spec
from uuid import uuid4

from .config import DATA_ROOT, ROOT, encode, key
from .paths import frozen, install_root

RECIPIENT = "askyourfootage-local"


def grant_path(engine):
    return DATA_ROOT / "grants" / ("workspace-" + key(str(engine.settings.database.resolve()))[:16] + ".json")


def configuration(engine, port):
    path = grant_path(engine)
    grant = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    valid = False
    if grant:
        try:
            members = engine.projects.members(grant["projects"][0], list(grant["sources"]))
            valid = bool(members) and all(row["fingerprint"] == grant["sources"][row["source"]]["fingerprint"]
                                          for row in members)
        except (KeyError, ValueError):
            pass
    executable = install_root() / "AskYourFootage-MCP.exe" if frozen() else sys.executable
    args = ["--mcp-stdio"] if frozen() else ["-B", str(ROOT / "scripts/mcp_stdio.py")]
    command = dict(command=str(executable), args=args, cwd=str(DATA_ROOT if frozen() else ROOT),
                   env={"VIDEO_MCP_URL": f"http://127.0.0.1:{port}/api",
                        "VIDEO_MCP_RECIPIENT": RECIPIENT, "VIDEO_MCP_GRANT": str(path)})
    if frozen():
        command["env"]["ASKYOURFOOTAGE_DATA_DIR"] = str(DATA_ROOT)
    return dict(installed=find_spec("mcp") is not None and (not frozen() or executable.is_file()), grant_valid=valid, grant=grant,
                config={"mcpServers": {"askyourfootage": command}})


def write_grant(engine, project, sources, transcripts, frames):
    members = engine.projects.members(project, sources)
    if not members:
        raise ValueError("Select at least one recording for the local MCP grant.")
    modalities = ["findings", "context"] + (["transcripts"] if transcripts else []) + (["frames"] if frames else [])
    grant = dict(recipient=RECIPIENT, projects=[project], sources={
        row["source"]: {"fingerprint": row["fingerprint"], "modalities": modalities}
        for row in members})
    path = grant_path(engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(encode(grant), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
