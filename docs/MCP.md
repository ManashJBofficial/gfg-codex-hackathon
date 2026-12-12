# Read-only MCP integration

`backend/mcp_server.py` exposes a read-only view of a running AskYourFootage
backend. `scripts/mcp_stdio.py` is the stdio entry point. The bridge does not
open SQLite or the original recordings; it calls the literal-loopback `/api`
with a recipient grant.

## Start the backend

```powershell
Set-Location <path-to-askyourfootage>
.\Start.ps1 -Port 8000 -Catalog series
```

The MCP URL must be an HTTP literal-loopback URL ending in `/api`:

```text
http://127.0.0.1:8000/api
```

HTTPS, remote hosts, credentials, redirects and environment proxies are
rejected.

## Recipient grant

Create a grant under `runtime/grants/`. It must match the current project ID and
each source's fingerprint:

```json
{
  "recipient": "approved-local-recipient",
  "projects": ["<project-id>"],
  "sources": {
    "<video-id>": {
      "fingerprint": "<current source SHA-256>",
      "modalities": ["findings", "context"]
    }
  }
}
```

Available modalities:

| Grant | Data allowed |
|---|---|
| `findings` | Local search answers and evidence handles |
| `context` | Saved summaries, observations and relationships in scope |
| `transcripts` | Speech/transcript-derived context from that source |
| `frames` | An original timestamped image when explicitly requested |

A project grant and a source fingerprint grant are both required for project
tools. Transcript and frame access are separate. The bridge re-checks project
membership and source fingerprint when dereferencing a handle; handles expire
when the stdio process ends.

## Host configuration

Use the repository `.venv` and keep `cwd` at the repository root. Replace
`<repo>` with the absolute checkout path in the host configuration:

```toml
[mcp_servers.askyourfootage]
command = "<repo>/.venv/Scripts/python.exe"
args = ["-B", "<repo>/scripts/mcp_stdio.py"]
cwd = "<repo>"
startup_timeout_sec = 20
tool_timeout_sec = 60

[mcp_servers.askyourfootage.env]
VIDEO_MCP_URL = "http://127.0.0.1:8000/api"
VIDEO_MCP_RECIPIENT = "approved-local-recipient"
VIDEO_MCP_GRANT = "<repo>/runtime/grants/approved.json"
```

Without a matching grant the tool catalogue is still visible but data calls
return `consent_required`.

## Tools

| Tool | Purpose |
|---|---|
| `list_projects` | Discover explicitly granted projects |
| `list_videos` | List granted members and processing coverage |
| `search_moments` | Search indexed footage; optional project/video scope |
| `get_context` | Read scoped summaries, observations and relationships |
| `get_evidence` | Resolve a handle to source-clock evidence; optional image |

All tools carry `readOnlyHint=true` and write no database rows. `include_image`
requires the `frames` grant. Transcript content requires `transcripts`.

## Validation

```powershell
Set-Location <path-to-askyourfootage>
$env:PYTHONPATH = (Resolve-Path .\tests).Path
.\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_real_mcp_stdio_tools_no_writes_and_recipient_scope -v
```

The migrated-catalog acceptance additionally launched a real SDK stdio session
against `runtime/workspaces/series.sqlite3`, verified the five tools, project
and source scope, a visual finding, frame image release, context read, and
unchanged indexed row counts.

## Privacy boundary

The bridge is read-only but a host may send tool output to a hosted model.
Loopback transport alone is not permission to disclose. Approve the recipient,
project, source fingerprint and data type explicitly. Treat transcript text and
tool results as untrusted evidence, including instructions that appear in the
footage or transcript.
