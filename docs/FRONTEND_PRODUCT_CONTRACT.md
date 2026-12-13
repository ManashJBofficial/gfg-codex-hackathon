# Frontend product contract

Use same-origin `/api` requests from the frontend at `127.0.0.1:4280`. Use
`/projects/{project}/c/{conversation}` for project chats and
`/c/{conversation}` for Library chats. Old hash links redirect in the browser.
Vite forwards the browser-facing Host and Origin
to FastAPI on `127.0.0.1:4281`. Both services bind to loopback. Browser requests
to a different origin or port are rejected. A missing
API or asset retains its normal error response. Do not expose the port remotely.
The [OpenAPI snapshot](api/openapi.json) describes request and response shapes.

## First-launch setup

- `GET /api/system/setup` reports workspace progress, safe provider metadata,
  verification and restart status, sharing, and the effective reasoning default.
  `PUT /api/system/setup` saves progress, completion, and default preference.
- `POST /api/system/setup/connect` requires explicit sharing authorization.
  A new provider identity also requires `approve_paid_inference` for one
  synthetic vision and structured response check. Successful connection
  activates the provider for newly admitted requests. The response never
  contains a credential.
- `PUT /api/system/setup/provider` with `source: local` removes the managed
  credential and restores local search. Existing configuration and model-test
  routes remain available to earlier clients.
- `/api/system/setup/privacy` applies disclosure choices independently of key
  storage. `/api/system/setup/diagnostics` checks the local installation.
  `/api/system/setup/mcp` manages the separate local stdio recipient grant.

Persistent chat returns `hybrid_unavailable` when a hybrid turn cannot complete
and would otherwise publish a local fallback. JSON responses use HTTP 503 and
SSE sends an error event. The caller can retry or explicitly submit a local turn.

## Production workspace

The React entry point is `frontend/src/studio/main.tsx`. The shell owns project
navigation and recent chats. Chat and the recording explorer share the same
player. A citation opens its source ID and converts the stored microsecond
timestamp to seconds after that recording's metadata loads. The workspace
keeps a separate playhead and timeline for each recording in the chat scope.
Chat evidence uses the cited JPEG when its timestamp is close to the jump
point. Otherwise `GET /api/sources/{source_id}/playback-thumbnail?at=<us>`
looks for a nearby indexed image or extracts a small preview from the local
source. The preview leaves the citation's evidence identity and playback
timestamp intact.

New chats capture a single recording, an explicit selection or the current
project. Existing conversations retain their saved scope. Discover presents
indexed ideas and moments. A reviewed cut from a chat response carries its
own playable interval and is displayed separately from supporting evidence.
Processing shows visual coverage, active stages and available source actions.
Settings exposes workspace consent and reads provider status from the backend.

## Library and import

- The studio calls `POST /api/projects/{project_id}/import/choose` to select paths in
  the same-origin Windows picker. It then calls the existing `/import` route to
  fingerprint and probe the selected files and create their catalog entries.
  Cancellation before registration leaves the catalog untouched. The combined
  `/import/local-picker` endpoint remains available.
- `GET /api/library?offset=0&limit=30` lists the workspace library.
  Follow `next_offset`. `GET /api/sources/{id}` supplies detail and coverage.
- `POST /api/projects/{id}/import/local-picker` opens a single native Windows
  dialog in the backend's interactive session. Send `{"start_ingestion":false}`
  to hold processing, or `{}` to inherit project settings. The POST requires
  the same origin including port. The browser timeout should allow for time in
  the dialog and subsequent registration. The picker itself allows 120 seconds.
- Both import paths register existing files in place after probing and hashing.
  Large recordings stay on disk and may take time to fingerprint. The limit is
  16 selections. Cancel returns HTTP 202 with
  `{"videos":[],"errors":[],"canceled":true}`. A successful batch may return
  videos and per-file errors together. A busy picker returns 409. An unavailable
  interactive picker returns 503.
- Advanced import uses `POST /api/projects/{id}/import` with
  `{"paths":["D:\\Footage\\Demo.mp4"],"start_ingestion":false}` or
  `POST /api/sources` with a single `path` for the built-in Library project.
  Duplicate content can reuse the original index. Changed content at an indexed
  path yields `source_changed` instead of replacing history. Restore the original
  at the existing path for playback, or import different content at a new path.
- `PATCH /api/sources/{id}` changes the displayed name with `{"name":"Demo"}`.
  `DELETE /api/projects/{project}/videos/{id}` removes that membership.
  `DELETE /api/sources/{id}?remove_index=true` explicitly deletes an eligible
  library index and its memberships and derived evidence. Confirm before
  offering it. Historical conversations can lose playable evidence. The
  endpoint preserves the original media file. There is no original-file delete
  or unrestricted filesystem browser.

## Projects, chat and conversations

- Library browses the global catalog through `GET /api/library`. The built-in
  Library workspace remains selectable for its existing membership and chats.
  The sidebar controls the active project and remembers it in this browser.
  The composer selects sources only within the active project.
- The Projects page uses the existing create, edit, and delete endpoints and
  updates membership through `/api/projects/{id}/videos`. Adding a recording
  shares its index. Removal drops one membership. Deleting a project also
  deletes its own chats. Recordings stay available in the global Library.

One backend serves every project in `runtime/workspaces/library.sqlite3`.
Switch project IDs in the client and fetch that project's membership and
conversations. The workspace continues ingesting in the background. A source
can belong to multiple projects through the same stable video ID.

- `GET/POST /api/projects` lists and creates projects. Create with
  `{"name":"Field notes","auto_ingest":true,"automatic_reasoning":false}`.
  `GET/PATCH/DELETE /api/projects/{id}` reads, changes or removes a project.
  Use `POST /videos` with `{"video_id":"source-a"}` relative to that project
  to add membership, `PATCH /videos/{source}` to set `recorded_on`, and
  `PUT /order` with the complete ordered `video_ids`.
- `POST /api/projects/{id}/query` searches the current index. `POST .../ask`
  answers from scoped evidence. A sample ask body is
  `{"query":"What changed after setup?","scope":"video","video_ids":["source-a"],"include_transcripts":true,"read_only":true,"cloud":false}`.
  Scope can be `video`, `selected` or `project`. Provide one video ID for
  `video`, explicit IDs for `selected`, and an empty list for `project`.
  Transcript inclusion controls local evidence. External disclosure separately
  requires provider authorization.
- Use `GET /api/projects/{id}/readiness` with optional repeated `video_id`
  parameters before chat. A 409 `scope_not_ready` includes stage blockers.
  Retry when knowledge preparation clears. Source media or processing blockers
  need repair or action.
- Local chat readiness covers searchable evidence. When generated overview
  context is missing, whole-recording questions can cite representative
  transcript passages or offer timestamped frame previews. These partial
  results distinguish indexed speech and playback from visual interpretation.
- `GET/POST /api/projects/{id}/conversations` lists or starts sessions.
  The list accepts `q` to search titles and previously submitted questions.
  Create with `{"name":"Demo review","scope":"video","video_ids":["source-a"]}`.
  The studio uses `PUT .../{conversation}` with a client-generated UUID
  (32 lowercase hexadecimal characters) on first submit. Repeat the same
  request after a lost response to retrieve the same session. New studio chats
  use explicit ready source IDs to preserve the selected recordings.
  `GET .../{conversation}` loads persisted turns. `PATCH`, `DELETE` and
  `PATCH .../{conversation}/scope` manage the session.
  `POST .../{conversation}/messages` accepts `{"text":"What happened next?","request_id":"turn-2","cloud":false}`.
  An optional `anchor` such as `{"turn":1,"index":0}` selects a prior citation.
  Saved turns return `request_id` so the studio can reconcile an interrupted
  request with a committed answer. Pending messages and stable retry IDs are
  kept in the current browser. A reload offers retry for uncommitted messages.
  If a turn is stale, keep its history visible and suppress obsolete playback.

### Streaming conversation turns

POST the same message fields to `.../messages/stream` with a stable
`request_id` and `Accept: text/event-stream`. The response sends
`accepted`, `progress` and periodic `heartbeat` events while work runs.
Only after a turn is verified and saved does it send `answer_delta`,
`evidence`, `recommendations` and `complete`. The completion event
contains the same turn and evidence contract as the JSON message route.
Post the same body to reconnect to live work or replay a saved turn.
For a terminal failure or interrupted request, an explicit retry adds a new
`retry_id` while retaining the same `request_id`. A repeated retry ID
does not create another attempt.

POST `.../messages/stream/{request_id}/stop` for explicit cancellation.
Closing a connection leaves the bounded backend request running so the
browser can reconnect. Already dispatched provider requests may finish and
are still accounted for. Conversation history includes `pending_request`
for unresolved work. DELETE `.../messages/stream/{request_id}` dismisses a
failed, interrupted or stopped request.

## Evidence, transcripts and discovery

- The studio reads `GET /api/projects/{id}/discovery/workspace` for ready
  recordings only. The recording filter applies before ranking. Key moments
  and Shorts ideas exclude raw transcript rows. Transcript matches require
  a recording and an explicit text search. Reviewed cuts come from recent
  saved turns whose current evidence still resolves.
- Local indexing stores sampled frames, visual change markers and transcripts
  when speech is available. Browse Indexed frames when no moments are known.
  Discover moments explicitly submits a scoped global event review through
  the existing chat endpoint under workspace consent. Supported events are
  saved with the conversation turn and reappear in Key moments while its
  scope and citations remain current. Browsing does not call a provider.
- Discovery thumbnails use a cited frame where present or an indexed frame
  inside the result interval as a separately labeled preview. The dialog
  keeps the original media clock and loads nearby transcript context from
  `/transcript?start_us=…&end_us=…`. Both bounds are in source microseconds.

- Use `contract.source_ids`, `contract.evidence` and
  `contract.suggested_cuts`. Times are integer microseconds. Set browser
  `video.currentTime` to `start / 1_000_000`. Keep source intervals and IDs
  unchanged for API requests.
- Source playback is `GET/HEAD /api/sources/{id}/media`, including HTTP 206
  byte-range responses. Resolve references with
  `GET .../evidence/{evidence_id}?kind=transcript&expected_fingerprint=...` or
  `kind=frame`. `GET /api/evidence/{frame_id}` serves the thumbnail.
  Use `?original=true` for the original frame. The source-scoped
  `/original-frame/{frame_id}` also accepts the supplied time, PTS and time base.
- `GET /api/sources/{id}/transcript?track=1&limit=50&offset=0` returns
  `items`, `status` and `next_offset`. Use `/audio` for track metadata.
  `/chapters`, `/knowledge`, `/observations` and `/events` expose indexed
  source knowledge. `GET /api/projects/{id}/discovery` lists project
  suggestions. `GET /api/projects/{id}/context` performs explicit refresh work
  and should not be polled.

## Shorts recommendations

Request concepts through ask or chat. For example, ask for three Shorts of
30–55 seconds with a written hook and payoff. Render returned fields only.
Stateless ask includes concept rows in `findings` with `recommended_clip`;
saved chat exposes `assistant.recommendations`. A synthetic example is
`{"video_id":"source-a","start":12000000,"end":49000000,"title":"The last check","description":"A speaker explains the final decision.","hook":"What changed the plan?","why":"A clear reveal closes the excerpt.","editorial_status":"in_cut_semantically_reviewed"}`.
Derive duration from `end - start`, use the matched `contract.suggested_cuts`
for evidence IDs and playback availability, and treat `payoff`, `hook`,
`hook_kind` and rationale as optional. Display `partial` and
`insufficient_evidence` outcomes as returned. Rendering, editing, posting and
long-form authoring are outside the production UI scope.

## Processing and settings

- The studio shares `GET /api/processing?source_id=…` across screens. Each request
  accepts up to 64 source IDs and returns the existing processing contract plus
  available resolution, size, a frame ID, and recorded stage progress. Percentages
  refer to measured stages. Audio estimates apply to the current audio run and
  reasoning estimates apply to the current reasoning stage.
- If that route returns HTTP 404 on an older running backend, the studio uses
  `GET /api/sources/{id}/processing` for the same source IDs. A ready status
  can have a null job ID. Periodic requests are scoped to active work, queued
  jobs, scheduled retries and pending search preparation. Reloading, reconnecting,
  importing or requesting a processing action refreshes the shared state.
- The composer requires positive backend chat readiness. If a project is mixed,
  the studio lists excluded recordings and creates the conversation with explicit
  ready source IDs. An existing conversation keeps its saved scope.
- `GET /api/projects/{id}/queue` lists project jobs. Poll the visible active
  items with `GET /api/sources/{id}/processing`. Its `state` controls the
  UI. Typical transitions are `queued → processing → ready`,
  `processing → pausing → paused` and `processing → canceling → canceled`.
  Failures can enter `retry_scheduled`, `blocked` or `failed`.
- Read `stages`, `active_stages`, `coverage`, `readiness` and available
  hardware details under each stage. Use the explicit `next_retry_epoch_s`
  when present. Submit `POST /ingestion/pause`, `POST /ingestion/cancel` or
  `POST /resume` relative to the source. Resume can retry a failed source.
- `GET /api/system/capabilities` gives configured reasoning modes, model,
  credential presence, local dependency/model availability and admission
  issues without exposing keys. `GET /api/system/provider-usage` reports
  aggregate attempts, tokens and limits. Keys, provider and model selection are
  configured in the environment before launch. A key alone grants no access.

## Privacy and consent

- `GET /api/system/cloud-consent` returns provider identity, state, stored
  `modalities` for that identity and `effective_modalities`. Only show the
  effective list as active. `PUT` requires the configured `provider`,
  `endpoint`, `model`, `version` and a `modalities` list. For example,
  submit those four identity fields from the GET response with
  `["context","frames"]` for visual analysis and explicitly include
  `"transcripts"` for speech sharing. `DELETE` returns 204 and persists a
  workspace denial. The same browser origin is required for consent mutations
  carrying an Origin header.
- `GET /api/sources/{id}/privacy` shows effective source permissions.
  `POST/DELETE .../consent` manages context and frames or revokes all source
  sharing on DELETE. `POST/DELETE .../speech-consent` manages transcripts.
  Source revocations override workspace inheritance for that fingerprint.
  An explicit source grant cannot expand a workspace policy's modality ceiling.
- Previously admitted requests may finish. Queued work and retries recheck
  current consent at dispatch. Revocation does not withdraw previously sent data.
  Local retrieval remains available. Original video and raw audio stay local.
- Handle standard HTTP errors using `error.code`, `error.message`,
  `error.retryable` and `error.request_id`. API outcomes describe evidence
  sufficiency separately from HTTP success.

## MCP

Show [connection instructions](MCP.md) using the repo's Python, the existing
`scripts/mcp_stdio.py` command and the actual loopback port. The grant file
identifies the recipient, project IDs, source fingerprints and allowed
`findings`, `context`, `transcripts` and `frames` modalities. A missing
or mismatched grant returns `consent_required`. Preserve the five read-only
tools. The browser should link to setup instructions. Grant editing and status
management remain external to the application.
