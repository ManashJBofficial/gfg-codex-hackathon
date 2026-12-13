# Architecture

AskYourFootage is one local FastAPI process, one React/Vite frontend build, one
SQLite workspace per catalog, and one read-only MCP bridge. It is deliberately
not a microservice system.

```mermaid
flowchart LR
    UI[React frontend] -->|/api| API[FastAPI backend.app:app]
    API --> DB[(SQLite workspace)]
    API --> MEDIA[Registered local recordings]
    API --> PRIM[backend/primitives/src]
    API --> CLIP[CLIP + MiniLM cache]
    API --> ASR[Faster Whisper cache]
    API --> LLM[Optional llama.cpp or cloud provider]
    MCP[scripts/mcp_stdio.py] -->|loopback /api| API
```

## Backend

`backend/` is a flat Python package. The production modules are reachable from
`backend.app` or `backend.mcp_server`; `perception.py` is the unreachable Mirage
adapter and remains out of scope. Keeping the package flat preserves the large
conversation/retrieval orchestrators and their import graph.

Primary layers:

| Area | Modules |
|---|---|
| HTTP and lifecycle | `app.py`, `runtime.py`, `contracts.py` |
| Configuration and paths | `paths.py`, `config.py` |
| Persistence | `store.py`, `schema.sql` |
| Media and indexing | `media.py`, `hardware.py`, `encoder.py`, `engine.py`, `ingestion.py`, `ingestion_resources.py` |
| Speech | `audio_processing.py`, `audio_index.py` |
| Retrieval and evidence | `retrieval.py`, `indexed_lookup.py`, `query.py`, `intent.py`, `evidence.py`, `original_frames.py` |
| Planning and answers | `conversational.py`, `production_planning.py`, `structured_plan.py`, `grounded_evidence.py`, `answer_snapshot.py` |
| Projects | `projects.py`, `project_*.py`, `source_units.py` |
| Conversations | `conversations.py`, `conversation_*.py`, `knowledge_answer.py` |
| Editorial | `editorial_concepts.py`, `clip_duration.py`, `reaction_verification.py` |
| Providers and safety | `reasoner.py`, `provider_usage.py`, `acceptance_budget.py`, `telemetry.py`, `readiness.py`, `mcp_server.py` |

`backend/primitives/` is a vendored subset of the earlier research prototype.
It keeps the `src` package identity because production imports use
`src.clock_video`, `src.media`, `src.speech`, `src.retrieval`, `src.store`,
`src.pipeline` and `src.hardware_video`. `backend.config.load_research()` points
at `backend/primitives` by default and rejects an unrelated installed `src`
package.

## Data model

A workspace is one SQLite file. The schema is created and migrated additively by
`backend/store.py`; it includes sources, projects, frames/images, embeddings,
transcripts, observations, knowledge projections, conversations, consent records
and provider accounting. Evidence JPEGs are BLOBs inside SQLite. Native PTS,
time base and source-clock microseconds are preserved.

Source identity is derived from the registered absolute local path; the content
fingerprint is a full SHA-256. A path move must use `scripts/relocate_media.py`
rather than re-registration. Frame evidence IDs bind source ID, source revision,
PTS and time base.

## Path resolution

`backend/paths.py` resolves every default from the repository root:

- research: `backend/primitives` (`VIDEO_RESEARCH_DIR`)
- models: `models/` (`VIDEO_MODEL_DIR`), CLIP cache `models/clip`
- runtime: `runtime/` (`VIDEO_DATA_DIR`)
- frontend build: `frontend/dist/` (`VIDEO_DIST_DIR`)
- default database: `runtime/workspaces/library.sqlite3` (`VIDEO_DB`)
- media default for operations: `media/` (`VIDEO_MEDIA_DIR`)

`VIDEO_TEST2_DIR` remains a one-release compatibility alias for an explicitly
configured research root. Normal operation does not require it.

## Frontend

`frontend/` is the existing React/Vite development UI. `index.html` loads
`/src/main.tsx`; Vite proxies `/api` to `ASKYOURFOOTAGE_API_URL`, with
`DASHBOARD_BACKEND` retained as a compatibility name. The default proxy target
is `http://127.0.0.1:4281`. Vite serves the frontend on port 4280.
`npm run build` writes `frontend/dist`, which Vite serves with `-Preview`.
The next product milestone is a production
frontend; this migration only relocates and preserves the current one.

## Security and authorization

- The server binds only to `127.0.0.1` in the documented launchers.
- `TrustedHostMiddleware` permits `localhost` and `127.0.0.1`; the request guard
  rejects cross-site browser origins.
- Cloud access requires explicit cloud mode, a provider key and per-workspace
  or per-source consent. Consent scopes include provider, endpoint, model and
  version, so they must not be renamed casually.
- Startup seeds an absent workspace policy. The consent API can replace the
  policy or persist a revocation. Source-specific denials restrict inherited
  grants by fingerprint and modality. The shared reasoner rechecks every
  source after reserving usage and immediately before admitting a disclosure.
- The native Windows picker runs in a bounded helper process reached from an
  exact-origin request. Selected paths enter the same probe and fingerprint
  pipeline as advanced path imports. The picker does not copy video files.
- MCP is a separate recipient grant. It uses a literal-loopback `/api` URL, has
  no redirects or environment proxies, and requires grants under `runtime/`.
  Agent reads are annotated read-only and re-check project membership and source
  fingerprints before releasing data.

## Startup

`Start.ps1` starts Vite and FastAPI. The API defaults to the shared library
database, and the frontend selects projects by ID. The workspace lease
(`<database>.runtime.lock`) prevents two processes from serving one database.
`Setup.ps1` creates the isolated environment and frontend build.
