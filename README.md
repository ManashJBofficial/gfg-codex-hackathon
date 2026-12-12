# AskYourFootage

**AskYourFootage** is a local-first video intelligence application. It indexes
long recordings into timestamped visual observations and speech transcripts,
then answers natural-language questions with evidence-linked citations. It
supports multi-video projects, persistent conversations, Shorts/editorial
recommendations for speech-rich footage, and a read-only MCP bridge for local
agents.

AskYourFootage is a temporary product name; internal Python packages, database
identifiers, model identities and authorization scopes retain their historical
names for compatibility.

## What works

- Local video ingestion and indexing (CPU by default; optional NVIDIA paths).
- Semantic speech search over timestamped transcripts.
- Natural-language visual search over sampled frames and observations.
- Multi-video projects with source-scoped retrieval.
- Timestamp-linked answers with stored evidence images and exact original-frame
  extraction.
- Persistent conversation history and follow-up questions.
- Evidence-linked summaries and editorial/Shorts recommendations for
  speech-rich content.
- Explicit cloud-sharing authorization with local-only default.
- Read-only MCP tools: `list_projects`, `list_videos`, `search_moments`,
  `get_evidence`, `get_context`.

Complex-action detection, perfect scene understanding, guaranteed viral clip
recommendations and autonomous long-form episode generation are **not**
claimed. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Requirements

- Windows 10/11 x64 (the current production target).
- Python **3.14** x64.
- Node.js 20.19+ or 22.12+, with npm.
- FFmpeg and FFprobe on `PATH` (validated with FFmpeg 9.1 full build).
- Optional: NVIDIA GPU with a recent driver for NVDEC/Whisper acceleration.
- Local model caches: CLIP ViT-B/32 vision/text + MiniLM; Faster Whisper Small
  for speech indexing. Weights are not committed.

## Quick start

```powershell
Set-Location <path-to-askyourfootage>
.\Setup.ps1
.\Start.ps1
```

Open <http://127.0.0.1:8000>. The default fresh database is
`runtime/workspaces/library.sqlite3`. To serve a migrated catalog:

```powershell
.\Start.ps1 -Catalog series       # runtime/workspaces/series.sqlite3
.\Start.ps1 -Catalog roundtable   # runtime/workspaces/roundtable.sqlite3
```

`Setup.ps1` creates an isolated `.venv` (never system-site-packages), installs
`requirements.txt` and the optional MCP SDK, verifies `pip check`, checks
FFmpeg/FFprobe, installs frontend dependencies with `npm ci`, builds
`frontend/dist`, and creates the runtime directories. Use `-SkipMcp`,
`-SkipFrontend` or `-Cuda` as needed. Use `.\Setup.ps1 -DownloadModels` to
download public CLIP/MiniLM and Whisper caches into `models/`.

The model cache may instead be supplied through `VIDEO_CLIP_CACHE`,
`VIDEO_SEMANTIC_MODEL` and `VIDEO_WHISPER_DIR`. See
[.env.example](.env.example) and [docs/SETUP.md](docs/SETUP.md).

## Repository layout

```text
backend/            FastAPI application and flat domain modules
backend/primitives/ Vendored media, clock, speech, store and retrieval primitives
frontend/           React/Vite development frontend; builds to frontend/dist
tests/              Regression tests and synthetic fixtures
scripts/            Setup, startup, operations, acceptance and benchmark tools
docs/               Architecture, setup, API, testing, MCP, limitations
runtime/            Ignored local state: workspaces, grants, cache, logs, acceptance
models/             Ignored local model caches; checksums are tracked
media/              Ignored local recordings (not required by the repository)
```

The backend entry point remains **`backend.app:app`**. The read-only MCP bridge
remains **`backend/mcp_server.py`**, with `scripts/mcp_stdio.py` as its stdio
entry point. The backend stays flat: this is intentional.

## Configuration

Configuration is read from the process environment. `.env` is **not** loaded
automatically by the backend; `scripts/deepseek.ps1` is the one launcher that
reads `DEEPSEEK_API_KEY` from a local `.env`. All supported names and defaults
are documented in [.env.example](.env.example).

Default paths resolve from the repository root, not the caller's current
directory:

- runtime: `runtime/` (`VIDEO_DATA_DIR`)
- models: `models/` (`VIDEO_MODEL_DIR`)
- frontend build: `frontend/dist/` (`VIDEO_DIST_DIR`)
- default database: `runtime/workspaces/library.sqlite3` (`VIDEO_DB`)

Cloud access is disabled by default. A user who wants DeepSeek must supply their
own `DEEPSEEK_API_KEY`, enable cloud explicitly, and record per-workspace
consent in the application. No secret or consent is created automatically.

## Tests

```powershell
Set-Location <path-to-askyourfootage>
$env:PYTHONPATH = (Resolve-Path .\tests).Path
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The full suite is self-contained for the core regression coverage and generates
synthetic media with FFmpeg. Private acceptance fixtures are not published. See
[docs/TESTING.md](docs/TESTING.md).

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Setup](docs/SETUP.md)
- [API](docs/api/BACKEND_API.md) and generated [OpenAPI](docs/api/openapi.json)
- [Testing](docs/TESTING.md)
- [Frontend product contract](docs/FRONTEND_PRODUCT_CONTRACT.md)
- [MCP](docs/MCP.md)
- [Limitations](docs/LIMITATIONS.md)

## License

License selection is **pending user approval**. No license is granted by this
snapshot. Model weights and third-party components retain their own terms.
