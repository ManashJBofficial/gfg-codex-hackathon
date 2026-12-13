# Frontend integration guide

This guide is the contract for building the production frontend against the
current AskYourFootage backend. It records what was runtime-verified on
2026-12-12 against a brand-new SQLite library, what must be descoped for the
first production release, and the client rules that avoid known backend
limitations.

**Gate decision:** `READY FOR PRODUCTION FRONTEND DEVELOPMENT WITH DOCUMENTED LIMITATIONS`

The FastAPI contract is stable: 49 paths, 65 operations and 38 schemas are
identical between the running application and `docs/api/openapi.json`. The core
local workspace (library, projects, chat, evidence, transcript, discovery and
per-source processing) is ready to build against. Settings editing,
Integrations/MCP grant management, Storage management, Shorts authoring and a
workspace-global processing queue do **not** have backend APIs and must be
descoped or built later.

## 1. Runtime and hosting contract

- The backend binds to `127.0.0.1:4281`. Vite serves the frontend on port 4280
  in dev or preview. Every API route is under `/api`.
- There is no authentication. Loopback plus trusted-host/origin checks are the
  security boundary. Do not deploy behind a remote proxy or expose the port.
- Use same-origin relative URLs (`fetch('/api' + path)`). Vite proxies `/api`
  during development to `ASKYOURFOOTAGE_API_URL` (default
  `http://127.0.0.1:4281`). The proxy preserves the browser-facing Host.
- One backend process owns one SQLite workspace. Do not open the SQLite file
  from the browser or a second writer.
- `GET /api/health` may probe a local model server. Use
  `GET /api/system/capabilities` for page-load diagnostics and poll
  `GET /api/sources/{id}/processing` for job progress.
- Use hash routing (for example `/#/library`). Static serving preserves
  normal 404s for missing API routes, assets, media and evidence.

## 2. Confirmed lifecycle evidence

| Check | Result |
|---|---|
| Brand-new SQLite library initializes automatically through `Start.ps1` | PASS: 462,848 B, 48 table objects, 58 indexes, WAL, FTS5 `search`, integrity `ok` |
| Empty-library API and UI | PASS: Library project only, zero sources, empty page; 17/17 browser checks, no console/page errors |
| Ingest speech and visual recordings | PASS: 65/65 API/DB checks; 37 transcript rows, 338 frames/images/embeddings, FTS rows |
| Project create/add/remove/reorder/query/delete | PASS: membership isolated per project, removed member keeps the source |
| Conversation create/rename/two turns/evidence/follow-up/delete | PASS: 2 turns persisted with scope and citations |
| Evidence, media range, transcript, invalid IDs | PASS: JPEG evidence, 206 range, 404s, original frame preserved |
| Source index deletion | PASS: source/index gone, original file preserved, DB integrity `ok` |
| Restart persistence | PASS: 2 sources, 2 turns, conversation and project intact |
| Pause -> resume | PASS: paused state persisted, resumed to ready with full coverage |
| Cancel | PASS: canceled state persisted; source row remains registered |
| Crash recovery | PASS: killed mid-visual, restarted, job completed with full coverage and no running stage |
| Manual retry after missing original | PASS: failed with persisted error, completed after restore |
| Regression suite | PASS: 164 tests in 111.961 s |
| Frontend build | PASS: TypeScript + Vite production build |
| Python dependencies | PASS: `pip check` reports no broken requirements |
| OpenAPI comparison | PASS: 65/65 operations, 49/49 paths, 38/38 schemas |
| Database integrity (canonical + acceptance) | PASS: 7/7 databases, `integrity_check=ok`, zero FK violations |

Artifacts are under `runtime/acceptance/frontend-readiness/` and
`repository-migration/FRONTEND_READINESS_RESULTS.json`.

## 3. Client conventions

### Errors

Errors use the envelope from `backend/contracts.py`:

```ts
type ApiErrorInfo = {
  code: string
  message: string
  retryable: boolean
  request_id: string
  details?: unknown
}
type ApiErrorBody = {
  detail: string | { loc: (string | number)[]; msg: string; type: string }[]
  error: ApiErrorInfo
}
```

Show `error.message` and a copyable `request_id`. Do not parse `detail` for
business logic. A missing resource returns 404, a validation failure 422, a busy
workspace 409, and a missing cloud authorization a 4xx/5xx error envelope.

### Time and identifiers

- `timestamp_unit` is `"us"`; all timestamps, durations and playback bounds are
  integer microseconds.
- Source IDs are path-derived; fingerprints are full SHA-256 content hashes.
  Do not construct or normalize either value in the client.
- Frame evidence IDs bind source ID, source revision, PTS and time base. Never
  cache a frame ID across a source revision.

### Pagination

- `GET /api/library?q=&limit=&offset=` returns
  `{items, next_offset, timestamp_unit}`; `limit` is clamped to 1..100.
- Conversation history uses descending turns with `before` / `next_before`, not
  an offset.
- `GET /api/projects/{id}/queue` is a legacy, project-scoped list capped at 100.

### Response typing

Only `AnswerEnvelope`, `Chapters`, `KnowledgeSnapshot`, `LibraryPage`,
`Processing`, `Readiness`, `SourceSummary` and `TranscriptPage` have typed
success schemas. Many 200 responses are schema-less. Hand-type those responses
and validate defensively; unknown extra fields are intentional.

## 4. Screen-by-screen integration

### 4.1 Video library

Use:

- `GET /api/library` for the all-recording list.
- `GET /api/sources/{id}` for source detail and coverage.
- `GET /api/sources/{id}/processing` for job state.
- `POST /api/sources` with `{ "path": "D:\\absolute\\recording.mp4" }` to import.
- `PATCH /api/sources/{id}` with `{ "name": "..." }` to rename.
- `DELETE /api/sources/{id}?remove_index=true` to remove the index.
- `GET /api/sources/{id}/media` for playback (range/HEAD supported).

Important:

- Use the [native picker](FRONTEND_PRODUCT_CONTRACT.md#library-and-import) for
  user-initiated import on an interactive Windows desktop. Keep absolute local
  path entry under advanced import.
- `POST /api/sources` attaches the recording to the built-in `library` project.
  Project import attaches only to that project. The `library` project is **not**
  a universal membership container; `/api/library` is the reliable all-recordings
  list.
- `DELETE ...?remove_index=true` deletes derived index data and the source row
  but preserves the original media file. If the file is missing, the request
  fails and the row remains.
- Renaming a source changes `display_name`; it does not rename or move the file.
- A changed file at an indexed path returns `source_changed` and preserves
  the old source and its metadata. Restore the old file for historical playback,
  or import the replacement from a distinct path. Use the relocation utility
  for an identified move of unchanged media.

### 4.2 Projects

Use:

- `GET /api/projects`, `POST /api/projects`, `GET/PATCH/DELETE /api/projects/{id}`.
- `POST /api/projects/{id}/videos` with `{ "video_id": "..." }`.
- `DELETE /api/projects/{id}/videos/{video_id}`.
- `PATCH /api/projects/{id}/videos/{video_id}` with `{ "recorded_on": "YYYY-MM-DD" }`.
- `PUT /api/projects/{id}/order` with `{ "video_ids": [...] }`.
- `GET /api/projects/{id}/queue`, `GET /api/projects/{id}/readiness`,
  `GET /api/projects/{id}/context`.

Important:

- Removing a project member preserves the source and its index; deleting a
  project deletes memberships but not sources.
- `GET /api/projects/{id}/context` performs a projection refresh and can take a
  write lock. Treat it as an explicit refresh action, not a page-load or
  high-frequency poll.
- Project detail includes videos plus `position` and `recorded_on`, but does not
  include every source in the workspace. Use `/api/library` for the library.
- Conversations remain after a source/membership deletion and become
  historical/stale. Render `mode=historical`, `stale=true`, missing playback and
  empty citations instead of assuming they are playable.

### 4.3 Chat workspace

Use:

- `GET /api/projects/{id}/readiness` before enabling chat. If not ready, render
  the returned blockers. Do not infer readiness from project detail.
- `POST /api/projects/{id}/ask` for one-shot questions.
- `POST /api/projects/{id}/query` for project-scoped retrieval/answers.
- `POST /api/sources/{id}/query` for a single source.
- Conversations:
  - `GET/POST /api/projects/{id}/conversations`
  - `GET/PATCH/DELETE /api/projects/{id}/conversations/{conversation_id}`
  - `PATCH .../scope` to change scope
  - `POST .../messages` with
    `{ text, cloud?, request_id?, anchor?: { turn, index } }`
- History turns use `turn.assistant` plus a per-turn `contract`. One-shot
  `ask`/`query` responses put answer fields at the top level.

Important:

- `ask`, `query` and `messages` are synchronous. There is no streaming or
  explicit cancel endpoint. Use `AbortController` for client-side cancellation
  and a stable `request_id` for idempotent retries.
- `scope_not_ready` means the authoritative blockers are in the response
  details; show them rather than retrying blindly.
- `message_id` is the persisted turn number for conversation messages; it is
  absent for one-shot asks.
- `contract.evidence[].role` is one of `support`, `context`, `candidate`,
  `verified_event`, `inferred_relationship`, `suggested_cut`.
- `suggested_cuts` are editorial suggestions, not observed claims. Preview only
  when `playback_available`.
- Render `limitations` next to the answer. Sampled timestamps are approximate;
  do not present them as exact event onsets.
- Conversation history is descending by turn and paginates with
  `before` / `next_before`.

### 4.4 Evidence and media

Use:

- `GET /api/sources/{id}/media` with HTTP Range and HEAD.
- `GET /api/evidence/{frame_id}` for the stored JPEG (320 px thumbnail).
- `GET /api/evidence/{frame_id}?original=true` for a decoded full-resolution
  original frame.
- `GET /api/sources/{id}/original-frame/{frame_id}?time=&pts=&time_base=`.
- `GET /api/sources/{id}/evidence/{evidence_id}?kind=frame|transcript&expected_fingerprint=`.
- `GET /api/sources/{id}/transcript` and `/audio` for transcript data.
- `GET /api/sources/{id}/events`, `/chapters`, `/observations`, `/knowledge`.

Important:

- The typed playback contract carries `evidence_ids` without `kind`, while the
  evidence resolver requires `kind`. Try frame first, then transcript, or use
  the legacy findings objects that include `kind`.
- The normal evidence endpoint returns a thumbnail. Use `?original=true` or the
  original-frame endpoint when the UI needs zoomable proof. Original-frame
  recovery requires the registered media file to still exist.
- Playback is approximate at evidence boundaries; treat intervals as guidance.

### 4.5 Discovery and Shorts

Use `GET /api/projects/{id}/discovery` for indexed suggestions. Ask or send a
conversation message for focused editorial recommendations. Render the returned
title, description and optional hook, payoff and rationale with the playable
`contract.suggested_cuts`. Check `contract.outcome` and the cut's
`editorial_status` before presenting a recommendation.

### 4.6 Processing

Use per-source status and controls:

- `GET /api/sources/{id}/processing`
- `POST /api/sources/{id}/ingestion/pause`
- `POST /api/sources/{id}/ingestion/cancel`
- `POST /api/sources/{id}/resume` (also acts as retry)
- `GET /api/projects/{id}/queue` for a project-scoped list.

Contract states: `queued`, `processing`, `retry_scheduled`, `pausing`, `paused`,
`blocked`, `failed`, `canceling`, `canceled`, `ready`.

Client rules:

- Use `coverage.indexed_us / duration` and
  `coverage.observation_count / planned_observations` as the reliable progress
  source. Stage/ETA fields are incomplete.
- Treat `pausing` and `canceling` as "stopping", not terminal.
- Disable Resume for `ready` and while `pausing`/`canceling`.
- For `blocked`, read stage reasons before deciding whether to send the user to
  consent, retry or resume.
- After a cancel, `GET /api/sources/{id}` can still report `status="indexing"`
  even though processing is `canceled`. Use the processing state for controls
  and display; the source status can remain stale until a resume or reindex.
- Resume is the only retry. It can requeue terminal jobs and resets retry
  counters. Do not offer it as a generic "refresh" action.
- There is no workspace-global, paginated queue, job-id lookup, priority, bulk
  control or event stream. A cross-project queue would require N+1 polling; keep
  v1 queue UI project-scoped or omit it.

### 4.7 Settings, Integrations and Storage

- Settings: read `GET /api/system/capabilities`, `/api/system/provider-usage`
  and per-source `/privacy`. Use `GET/PUT/DELETE /api/system/cloud-consent`
  for workspace consent. Provider credentials and configuration are managed
  outside the browser and applied at startup.
- Integrations: MCP grants are filesystem/env configuration. There is no
  list/create/revoke/status API. `POST /api/projects/{id}/agent-view` is for the
  MCP adapter and must not be exposed in the browser UI.
- Storage: only `capabilities.storage.free_bytes` exists. There is no inventory,
  cleanup, vacuum, bulk-delete or relocation API.

See [the product contract](FRONTEND_PRODUCT_CONTRACT.md) for effective
permissions, origin requirements and anticipated errors.

## 5. Recommended production v1 scope

Build now:

1. Video library with a native picker, advanced path import, rename, delete-index, playback and
   processing status.
2. Projects with CRUD, membership, recording date and ordering.
3. Chat workspace with readiness gating, one-shot ask/query, conversations,
   follow-ups, citations and limitations.
4. Evidence viewer with range playback, thumbnail/full-frame handling,
   transcript and original-frame recovery.
5. Transcript browser.
6. Read-only content discovery and Shorts suggestions.
7. Per-source processing panel and project-scoped queue with pause/cancel/resume.

Descope or add backend APIs first:

- Provider credential and runtime editing.
- Integrations/MCP grant management.
- Storage management.
- Shorts clip authoring/rendering/export.
- Workspace-global processing queue.
- Upload and unrestricted filesystem browsing.
- History-routed multi-screen navigation without an SPA fallback.
- Remote or multi-user deployment (no auth/TLS).


## 6. Verification commands

```powershell
# Regression and dependency gates
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check

# Frontend production build
Push-Location frontend; npm run build; Pop-Location

# Acceptance evidence
Get-Content ..\repository-migration\FRONTEND_READINESS_REPORT.md
Get-Content ..\repository-migration\FRONTEND_READINESS_RESULTS.json
```

Do not run paid/cloud provider requests during frontend development. Use the
local llama.cpp reasoner or the documented offline/local-only mode.
