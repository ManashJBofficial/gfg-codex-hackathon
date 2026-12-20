# Dashboard backend API v1

The FastAPI service listens on loopback. Use `/openapi.json` for request schemas, status codes and typed release responses. The checked-in snapshot and generated TypeScript are in [docs/api](api/). The release adds fields and routes under the existing `/api` prefix. Legacy developer responses still include historical fields. Consumers should use `contract.version` to identify the answer envelope.

There is no account authentication on this local service. Trusted loopback origins and the local operating-system session define the browser boundary. Use a same-origin Vite proxy for future frontend development. Cloud processing and the read-only MCP recipient bridge enforce separate grants. Keep the backend bound to `127.0.0.1`.

## Response conventions

- Media positions, durations and evidence intervals are integer microseconds relative to the start of the registered recording. `*_epoch_s` are Unix seconds for scheduling. Operation durations and ETA fields with `_seconds` are seconds, and native frame PTS uses the associated `time_base`.
- A successful conversational response includes `contract` with scope IDs, request and message identity where applicable, reasoning origin, and a machine-readable outcome. Read `outcome` for answered, partial, insufficient evidence, clarification required, temporarily unavailable and other outcomes. Render `answer` or `assistant.answer` as safe Markdown with HTML disabled.
- `contract.evidence` carries roles and scoped evidence IDs. `contract.suggested_cuts` carries independent editorial intervals. Preview only when `playback_available` is true, and route playback through the citation's source ID. A verified sampled point or bracket does not imply an exact event onset.
- Errors include `error.code`, `error.message`, `error.request_id`, `error.retryable`, and optional details. The compatible `detail` field remains. Readiness conflicts return HTTP 409 with `scope_not_ready` and source-specific blockers. A conflict with only knowledge preparation pending is retryable after the scoped readiness endpoint reports ready. Site-level host/transport rejections and streamed file failures can have ordinary HTTP bodies. Safe input errors use 422, missing resources use 404, budget or rate limits use 429, and provider errors use 503.
- List endpoints that accept `limit` and `offset` specify `next_offset` when another page exists. These are snapshot-per-request views. `before` paginates saved chat in descending-turn order and returns each page chronologically. Use stable IDs to reconcile changes between requests.

## Workspace and source APIs

| Method and path | Request and response |
|---|---|
| GET `/api/system/capabilities` | Dependency availability, configured mode, provider consent, scheduler admission, cached model checks, and storage. No provider calls. |
| GET `/api/system/provider-usage` | UTC-day workspace attempts, transport status, reported tokens and estimated reservations. DeepSeek estimate states the rates. |
| POST `/api/system/provider-test` | `{authorize_network: true}` explicitly allows the configured cloud model-list request in enabled mode. It submits no media or private text. |
| GET `/api/health` | Compatibility status for the existing dashboard. A local provider health check may contact its loopback model service. |
| GET `/api/library` | Lightweight `q`, `limit` and `offset` access. Use for the library list. |
| GET `/api/sources` | Legacy full list with per-source metadata. |
| POST `/api/sources` | `{path}` with an absolute path. Returns HTTP 202 and the recorded source. Identical bytes and visual identity reuse the index. Changed bytes at the registered path require a new source revision. |
| GET, PATCH, DELETE `/api/sources/{source_id}` | Detail, rename with `{name}`, or delete the library index with `?remove_index=true`. Active sources must be paused first. Deletion removes memberships and index rows and preserves the file. |
| GET `/api/sources/{source_id}/processing` | Normalized job and source readiness, committed coverage, next retry, active stages and reported device. Poll this endpoint. |
| GET `/api/sources/{source_id}/knowledge` | Separate visual-only and complete multimodal overview fields, source revision, semantic context version and audio status. |
| GET `/api/sources/{source_id}/chapters` | Chronological visual chapters with stable IDs, bounds, and observation references for the active version. |
| GET `/api/sources/{source_id}/observations` | Bounded versioned observation page with `limit` and `offset`. |
| GET `/api/sources/{source_id}/transcript` | `limit`, `offset`, optional `q` and audio `track`. Returns timestamped ASR segments and audio status. Missing text and silent media are distinguishable. |
| GET, HEAD `/api/sources/{source_id}/media` | Stream the registered original. Range requests return 206 where valid. Changed and missing originals return conflicts or unavailable responses. |
| GET `/api/evidence/{frame_id}` | Indexed JPEG. The optional legacy `original=true` retrieves the exact source frame where available. |
| GET `/api/sources/{source_id}/evidence/{evidence_id}` | Resolve `kind=frame\|transcript` for one source. Supply `expected_fingerprint` to pin a source revision. |
| GET `/api/sources/{source_id}/original-frame/{frame_id}` | Exact original frame for a valid source-bound `time`, `pts` and `time_base` digest. |
| GET `/api/sources/{source_id}/events` | Up to 100 locally stored, supported verified-event records. |
| POST `/api/sources/{source_id}/query` | Existing single-video search with `read_only`, transcript preference and optional explicit model/visual investigation. Source-bound `expected_fingerprint` searches are read-only and local. |
| POST `/api/sources/{source_id}/resume`, `/ingestion/pause`, `/ingestion/cancel` | Durable controls. Poll `/processing` to observe changes. Retry through resume after failed or blocked work. |
| GET `/api/sources/{source_id}/privacy` | Current effective modalities and provider identity, without credentials. |
| GET or POST `/api/sources/{source_id}/overview`, `/audio`, `/multimodal` | Legacy inspection and manual stage commands. A manual write may schedule later automatic work. Prefer automatic processing. |
| GET `/api/sources/{source_id}/context` | Legacy unpaged observation and summary bundle. Use the paged observations and chapters endpoints in the product. |
| POST `/api/sources/{source_id}/semantic-run`, `/context-preview`, `/pause-context` | Legacy batch and preview controls. Preview is bounded to three windows. |
| POST or DELETE `/api/sources/{source_id}/consent`, `/speech-consent` | Legacy source-scoped cloud grants. An active workspace grant takes precedence. See [configuration](BACKEND_RELEASE.md#configuration-and-privacy). |

## Project and conversation APIs

| Method and path | Request and response |
|---|---|
| GET or POST `/api/projects` | List or create projects and their ingestion preferences. POST returns 201. |
| GET, PATCH, DELETE `/api/projects/{project_id}` | Details and members, metadata changes, or removal of a project and its memberships. Source indexes and files remain. |
| POST `/api/projects/{project_id}/import` | Up to 16 absolute paths and optional `start_ingestion`. HTTP 202 contains successful sources and per-item errors. |
| POST `/api/projects/{project_id}/videos` | Add an existing source with `{video_id}`. |
| PATCH or DELETE `/api/projects/{project_id}/videos/{video_id}` | Set the recording date or remove membership. |
| PUT `/api/projects/{project_id}/order` | Set the complete `{video_ids}` permutation. Preserves the files and records explicit chronology. |
| POST `/api/projects/{project_id}/videos/{video_id}/resume` | Resume that member using the project's processing preference. |
| GET `/api/projects/{project_id}/queue` | Bounded legacy project queue. |
| GET `/api/projects/{project_id}/readiness` | Authoritative selected-scope chat gate. Omit `video_id` for the project, or repeat `video_id` for a subset. |
| GET `/api/projects/{project_id}/context` | Project summary, projection version, relationship candidates, and partial status. A read may advance local projection. |
| GET `/api/projects/{project_id}/discovery` | Bounded editorial candidates, distinct from factual evidence. No user-saved-moment contract in this release. |
| POST `/api/projects/{project_id}/query` | Advanced indexed search. Can query committed regions before conversational readiness. Honors `scope`, `video_ids` and `focus`. |
| POST `/api/projects/{project_id}/ask` | Validated conversational answer with `scope`, optional `cloud`, and `read_only`. `scope` is `project`, `selected`, or `video`. |
| GET or POST `/api/projects/{project_id}/conversations` | List recent conversations or create one with name and scope. |
| GET, PATCH, DELETE `/api/projects/{project_id}/conversations/{conversation_id}` | Paginate history with `before` and `limit`, rename, or delete the conversation and turns. |
| PATCH `/api/projects/{project_id}/conversations/{conversation_id}/scope` | Update the source scope. Historical turns are marked stale if their evidence no longer applies. |
| POST `/api/projects/{project_id}/conversations/{conversation_id}/messages` | Submit `text`, optional citation `anchor`, optional `cloud` and a client `request_id`. The same key and input replays a committed turn. Reusing a key with different input conflicts. A disconnected pending turn does not finalize. |
| POST `/api/projects/{project_id}/agent-view` | Loopback read-only context projection for the authorized MCP bridge, pinned to allowed source versions. Agent applications should use [MCP setup](MCP_SETUP.md). |

Regenerate contract artifacts using `scripts/export_backend_contract.py`. The API JSON keeps compatibility routes while the TypeScript declarations include the primary release envelopes. The backend has no live event stream, automatic browser codec transcoder, acoustic event classifier or speaker identification claim.

### DeepSeek account availability

A payment failure is surfaced as a structured `http_402` failure and blocks further inference for the configured endpoint. The authorized `POST /api/system/provider-test` reads DeepSeek account availability and returns `account_available`. The read-only account check sends no source data. The result contract uses `temporarily_unavailable` when cloud inference cannot proceed and local evidence cannot resolve the question. Local evidence-backed results remain available.

### V2.5 evidence boundaries

Explicit clock queries bind visual inspection and playback to the requested slot. A comparison that requires distinct recordings requests clarification when fewer than two are in scope. Ordinal “point” follow-ups resolve to a saved validated claim and its cited evidence. Explicit citation anchors retain their existing behavior. Earlier turns without a saved claim map may need an explicit citation selection.

No new public routes or required fields were introduced. The isolated HTTP evaluation launcher can expose local debugging fields for candidate and packet analysis. Normal dashboard startup leaves tracing off. The release measurements and evaluation commands are in [V2.5 reliability and acceptance](EVIDENCE_V2_5_ACCEPTANCE.md).
## Offline model import

`POST /api/system/setup/recommended-models/import` accepts `directory` (an absolute local model or hub-cache folder) and `speech_model` (`large-v3-turbo`, `small`, or `none`). It starts a local asynchronous copy through the required-model and speech-model installers, using pinned weight checksums. Poll the existing recommended-models and transcription status endpoints for progress and errors. The route requires the same browser origin as the existing model-download routes. Source files are read-only and copies are placed in the configured managed cache.
