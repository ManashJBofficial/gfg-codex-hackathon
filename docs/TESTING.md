# Testing

## Regression suite

The migrated repository preserves the 23 original Python regression files plus
one focused GPU-probe regression, and the safe synthetic fixtures they require.
The suite is offline by default: synthetic H.264 fixtures are generated with
FFmpeg and provider calls use mocked transports.

```powershell
Set-Location <path-to-askyourfootage>
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = (Resolve-Path .\tests).Path
$env:VIDEO_RESEARCH_DIR = (Resolve-Path .\backend\primitives).Path
$env:VIDEO_CLIP_CACHE = (Resolve-Path .\models\clip).Path
$env:VIDEO_SEMANTIC_MODEL = (Resolve-Path .\models\clip\models--Qdrant--all-MiniLM-L6-v2-onnx\snapshots\d13954661f83248295ba75c1ed411eef3b7b936e).Path
$env:VIDEO_AUTO_INDEX = '0'
$env:VIDEO_CLOUD_ENABLED = '0'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Validated result on the migrated source: **164 tests passed in 76.441 s**,
with no skips or failures. The static `def test_` count is also 164; that is a
coincidence, not the basis for the pass claim.

Focused checks:

```powershell
.\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_real_mcp_stdio_tools_no_writes_and_recipient_scope -v
.\.venv\Scripts\python.exe -B -m unittest test_editorial_concepts test_production_recovery -v
.\.venv\Scripts\python.exe -B -m unittest test_relocate_media -v
```

The MCP test starts a real FastMCP stdio process over a synthetic loopback
dashboard, checks the five read-only tools, recipient/project/source scope,
separate transcript and frame grants, revocation and database preservation.

## Fixtures and privacy

- `tests/fixtures/phase1_v3_parser_fixtures.json` — synthetic parser responses.
- `tests/fixtures/phase1_planner_*.json` — synthetic routing expectations.
- Other historical evaluation JSON files are private recording-derived evidence.
  They are preserved locally under `runtime/acceptance/legacy-fixtures/` and
  ignored by Git; they are not required by the regression suite.
- Browser `.mjs` smoke scripts remain in `tests/`. The current development UI
  was exercised with `tests/acceptance_browser.mjs` against both migrated
  catalogs; screenshots and JSON reports are under the ignored
  `runtime/acceptance/browser-series` and `browser-roundtable` directories.
  The historical campfire-specific `browser.mjs` remains available but was not
  used because its synthetic scene fixture is not part of the repository.

## Frontend build

```powershell
Set-Location .\frontend
npm ci --cache ..\runtime\cache\npm
npm run build
```

The build runs TypeScript checking and writes Vite assets to `frontend/dist`.
`node_modules` and `dist` are ignored.

## Setup and provider activation

From the repository root, run the mocked provider and API lifecycle checks.
They use temporary SQLite catalogs and make no billed inference requests.

```powershell
$env:PYTHONPATH = (Resolve-Path .\tests).Path
$env:VIDEO_CLOUD_ENABLED = '0'
$env:VIDEO_SERVE_FRONTEND = '1'
$env:ASKYOURFOOTAGE_PROJECT_BROWSER = '1'
.\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_setup_provider_consent_restart_and_chat_attribution test_task5.Task5Tests.test_provider_change_drains_admitted_work_with_its_original_client -v
```

For visual acceptance, start with a fresh workspace and skip setup to verify
that the composer opens in local mode. In an existing workspace, open **Setup
wizard** from the sidebar, browse the steps, then close it and verify that
the provider, reasoning mode, and permissions are preserved. To perform live
acceptance, explicitly approve the synthetic
connection check, complete setup, then submit a hybrid question only if you
also approve sharing evidence from that recording. Inspect the turn's
execution metadata and the Settings usage ledger for the requested model,
provider-reported model, and usage. Changing the provider, revoking sharing,
and removing credentials take effect in the open session.

## Production workspace acceptance

Run from the repository root in PowerShell. The following starts an isolated
empty workspace with cloud sharing and automatic indexing disabled.

```powershell
$env:VIDEO_CLOUD_ENABLED = '0'
$env:VIDEO_AUTO_INDEX = '0'
$frontendFixture = "runtime/acceptance/frontend-$([guid]::NewGuid()).sqlite3"
.\Start.ps1 -Database $frontendFixture
```

Open `http://127.0.0.1:4280/`. Check the empty recording state, project creation
and switching, native file picking or absolute-path import, and duplicate
import. Verify the keyboard shortcuts and desktop and narrow layouts. Stop
with Ctrl+C when finished.

Repeat with a working copy of an indexed catalog for evidence acceptance.
Open one chat in each of two projects, switch projects, and reopen each chat
from history. In a selected-recordings chat, click two timestamps from
different recordings. The video, timeline and transcript source should
switch together, and the player should seek to the citation in each recording.
Test a follow-up anchored to a returned turn and reopen it from history.
Verify that Discover previews indexed moments and that reviewed chat cuts
appear separately from supporting citations. Check that actual processing
states control the available actions and that local mode disables cloud
reasoning. The historical browser smoke scripts target the earlier UI.

### Visual and keyboard review

After installing the locked dependencies and building, use the browser's
responsive viewport with page zoom at 100%. Check **1280×720**, **1440×900**
and **1920×1080** with the empty fixture and an indexed workspace. Keep cloud
disabled. Use an existing conversation for evidence checks.

| Review surface | Expected behavior |
| --- | --- |
| Empty home and import | The first-recording action is visible without scrolling. Escape closes an idle import dialog and returns focus to the opener. Canceling the native picker leaves the import dialog usable. |
| Populated home and sidebar | The footage strip scrolls independently. Filtering a large project leaves the selected scope intact. Project switching shows scoped history only. The sidebar can collapse without moving content offscreen. |
| Project select, dialogs and composer | Arrow keys and typeahead navigate the project select. Tab exposes a visible focus ring. Mouse clicks do not add that ring. Enter sends a ready question and Shift+Enter inserts a line. |
| Single, selected-recording and project chats | The composer stays reachable. Clicking a citation switches the video and seeks to its timestamp. Source tabs and timelines remain distinct. Arrow keys switch inspector tabs. |
| Explorer | Playback, the active recording timeline and transcript or frame details remain usable with a long recording title. Playback and transcript browsing can be operated independently. |
| Slow and reduced-motion states | In DevTools, throttle the local network temporarily to inspect loading in Library, Discover, a conversation and the explorer. Skeletons follow the layout and respect reduced motion. No placeholder footage appears. |

Capture the empty home, populated home, an open project select, the import
dialog and a multi-recording chat at each viewport for design review. Keep
private evidence out of any screenshots you share externally.

### Import and processing handoff

Use the isolated frontend acceptance database with cloud disabled. Cancel the
Windows picker, then import a short local fixture with **Hold processing after
import** selected. Confirm that the dialog distinguishes choosing files from
verifying them and opens Processing as soon as the catalog entry is saved. Add
the same file again and confirm that the recording ID and card are reused. Try
a batch with one usable file and one invalid file. The registered item should
open in Processing with the other file's error visible.

In a mixed-readiness test project, check Library, Projects, the sidebar and New
Chat while one fixture processes. Confirm that they report the same readiness,
that selecting all ready footage excludes and names unfinished recordings,
and that a finished recording becomes selectable without reloading the page.
Use the browser network panel to check that the studio shares batched status
requests. Verify that reduced motion stops the meter animation.

### Discover workspace

Use an indexed project with at least two ready recordings and a held or
unfinished recording. Open each Discover view and check recording and
evidence filters and source-order sorting. Search a ready recording's
transcript for a known line and confirm that it appears only as a transcript
match. Open two previews from different recordings and check the exact
interval, original playback, timeline, and surrounding transcript. Check
that a preview-only frame is labeled as such and that reviewed cuts link
back to their saved chat. Use a narrow viewport and slow network to confirm
card alignment, matching loading states, and readable preview controls.

### Chat-first workspace and explorer

Use a project with ready and held recordings. New Chat should show a centered
composer with a recording scope control. Use it to switch to explicit
recordings, clear the selection, open a source preview, and check that a held
recording cannot be added to the chat. The ready-only scope must state when it
excludes footage. Enter several lines and check that the input grows while
the send controls stay reachable.

Open a saved single-recording and a multi-recording chat. The composer should
stay below the scrollable conversation. Click an evidence timestamp from
each recording, collapse the explorer while playback is active, and reopen
it. Confirm that playback pauses on collapse and that the correct recording,
seek position, and evidence remain available. Resize with a pointer and
with Left/Right on the focused divider. On narrow viewports, check the
stacked explorer without the divider.

Watch the sidebar while a test recording runs, pauses, resumes, and finishes.
Only active jobs should appear in the count or animate. A queued or scheduled
retry can update without a running indicator. Check the same recording in
Library and in the source picker before and after completion.

With Vite and the backend running and an indexed recording available, check
the homepage in Edge from the repository root.

```powershell
node .\tests\homepage_browser.mjs
```

Screenshots for the expanded and collapsed sidebar, the narrow layout, and
the explorer are written to `runtime/acceptance/homepage-review/`.

### Processing status compatibility

With Vite serving the current frontend and an indexed recording available,
run the read-only browser check from the repository root. It tests completed
status, navigation, idle polling and recovery from an intercepted HTTP 503.
It uses the local Microsoft Edge installation by default.

```powershell
node .\tests\processing_browser.mjs
```

The backend release test named
`test_registration_readiness_playback_and_idempotent_chat_survive_restart`
uses an isolated fixture to verify that a completed source stays ready across
restart after its ingestion job row is removed.

### Project management

Run from the repository root with Microsoft Edge installed. This uses three
short synthetic recordings, an isolated SQLite catalog, and a loopback
backend. It builds the frontend, tests membership and conversation
persistence across backend restart, then drives the real browser UI. The
browser check covers clean project and Library links, a lost creation reply,
message retry after reload, navigation during a request, older citation
playback, search, sidebar title truncation/tooltips, rename and deletion.

```powershell
npm --prefix .\frontend run build
$env:PYTHONPATH = (Resolve-Path .\tests).Path
$env:VIDEO_CLOUD_ENABLED = '0'
$env:VIDEO_SERVE_FRONTEND = '1'
$env:ASKYOURFOOTAGE_PROJECT_BROWSER = '1'
$env:ASKYOURFOOTAGE_STREAM_PROXY = '1'
try {
    .\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_chat_stream_progress_reconnect_stop_and_restart test_task5.Task5Tests.test_conversation_creation_retry_search_and_history_after_restart test_task5.Task5Tests.test_project_management_preserves_shared_sources_and_history test_task5.Task5Tests.test_playback_thumbnail_uses_registered_recording_without_indexing -v
} finally {
    Remove-Item Env:ASKYOURFOOTAGE_PROJECT_BROWSER
    Remove-Item Env:ASKYOURFOOTAGE_STREAM_PROXY
}
```

For visual review, start the workspace and open a saved conversation with
transcript citations and more than four evidence cards. At 1280×720, 1440×900
and 1920×1080, expand the evidence, then open a citation and check that the
explorer opens the matching recording and timestamp. Collapse and reopen the
sidebar. Check that the last card can scroll clear of the composer, that
**Show fewer** leaves nearby text in place, and that an incoming response only
follows the bottom while you are reading there. Repeat with reduced motion.
Saved conversations can be used for the thumbnail and layout checks without a
provider request.

The streaming check uses real loopback HTTP through the Vite proxy. It
requires progress and a heartbeat before releasing the fixture answer, then
checks reconnect, stop, error, evidence and Shorts parity, and restart recovery.
With `ASKYOURFOOTAGE_STREAM_PROXY=1`, it also opens a browser and prints arrival
times in milliseconds for retrieval progress, heartbeat, first answer content,
and completion. A 1.4-second wait applies only to the synthetic browser turn.
The check fails if the first answer arrives less than 600 ms after retrieval.
Production answer chunks still contain only verified, saved text.

For whole-recording scope, run the focused tests below. They check actual
retrieval bounds and synthesis packet evidence across the beginning, middle
and ending. They also exercise a stale citation anchor, a true follow-up,
beginning and ending requests, explicit timestamps, missing activity
findings, and indexed-frame review with and without sharing permission.
Only temporary catalogs and mocked providers are used.

```powershell
$env:PYTHONPATH = (Resolve-Path .\tests).Path
.\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_detailed_overview_samples_indexes_only_with_verified_frame_consent test_task5.Task5Tests.test_conversation_time_scope_keeps_explicit_ranges_and_real_followups test_task5.Task5Tests.test_local_overview_cites_native_speech_and_respects_speech_exclusion -v
```

To compare fresh and existing chat execution, run
`test_task5.Task5Tests.test_whole_recording_stream_uses_same_packet_with_history_and_keeps_deadline_diagnostics`.
The mocked HTTP transport checks that both conversations send the same
provider packet. It also checks failure timings, replay without a duplicate
provider request, and explicit retry with history intact. Failed hybrid stream
requests retain timing, phase, scope, and token metadata under
`pending_request.failure_diagnostics` while pending. The metadata excludes
prompts, transcripts, images, and provider credentials.

**Recorded results (December 14, 2026).** The five focused temporal relevance
and neighboring tests passed in **16.383 s**. A trace reproduced the original
empty citation list in a ready synthetic workspace. The transcript passed
playability validation, then the relevance filter discarded it because
“analyze” and “only” were treated as evidence topics. The regression now
checks a supported and an unsupported subject within the same interval.

The deadline diagnostics and catalog compatibility run passed **11 tests in
25.916 s**. Read-only comparison of the saved live turns established the same
question, recording scope, and speech setting. The failed request retained
only its error message, so the original timeout cause could not be
established. Commit `14ae923` added failure diagnostics, and the mocked
fresh-versus-existing comparison produced identical provider packets. Neither
offline run made paid provider requests or reindexed existing recordings.

```powershell
npm --prefix .\frontend run build
$env:PYTHONPATH = (Resolve-Path .\tests).Path
$env:VIDEO_CLOUD_ENABLED = '0'
$env:ASKYOURFOOTAGE_STREAM_PROXY = '1'
try {
    .\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_chat_stream_progress_reconnect_stop_and_restart test_task5.Task5Tests.test_detailed_overview_samples_indexes_only_with_verified_frame_consent test_task5.Task5Tests.test_speech_packet_keeps_repeat_and_track_evidence -v
} finally {
    Remove-Item Env:ASKYOURFOOTAGE_STREAM_PROXY
}
```

The project browser check covers the searchable Projects directory, workspace
tabs, project counts, and built-in workspace membership. It checks Settings
categories and non-destructive setup reopening at 1440 × 900 and 430 × 844,
including the expanded and collapsed sidebar. Set
`ASKYOURFOOTAGE_MANAGEMENT_SCREENSHOTS` to an ignored directory under
`runtime/acceptance` to save screenshots of the synthetic fixture. The test
also verifies initial setup and local mode after skipping setup.

The Windows provider acceptance is fully mocked at the HTTP
transport boundary and exercises DPAPI, compatibility, consent, restart,
both chat endpoints, provider errors and credential removal:

```powershell
$env:PYTHONPATH = (Resolve-Path .\tests).Path
.\.venv\Scripts\python.exe -B -m unittest test_task5.Task5Tests.test_setup_provider_consent_restart_and_chat_attribution -v
```

## Backend and database acceptance

The migration validation suite is stored outside the public repository in the
`repository-migration` report directory. It covers:

- isolated import origins (`src` resolves to `backend/primitives/src`);
- both copied catalogs with `quick_check`, `foreign_key_check`, source IDs,
  fingerprints and row counts;
- capabilities/readiness, project/source discovery, media HEAD/Range (206,
  32 bytes), transcripts, local speech search, evidence and exact original
  frames, single/two-source filtering, persistent conversations, consent
  rejection in local mode and built frontend serving;
- real MCP SDK stdio tools with a scoped grant and no row changes;
- restart persistence;
- a bounded 12-second CPU ingestion smoke (7.063 s to ready, 48 CPU frames,
  0 provider attempts);
- bounded 90-second speech and visual ingestion samples on CPU and GPU, with
  real Whisper transcription, NVDEC, CUDA ASR and evidence retrieval;
- browser acceptance of the development UI, including queries, citations,
  evidence images, playback/seek, multi-video scope, conversations and reload.

## Product integration validation

Run from the consolidated repository. These tests use temporary databases,
synthetic videos and mocked provider transports.

```powershell
Set-Location 'D:\Projects\gfg\askyourfootage'
$env:PYTHONPATH = (Resolve-Path .\tests).Path
Remove-Item Env:VIDEO_ACCEPTANCE_LEDGER -ErrorAction SilentlyContinue
$python = '.\.venv\Scripts\python.exe'
& $python -B -m unittest -v test_backend_release test_evidence_provider test_ingestion test_projects test_editorial_concepts test_task5
& $python -B -m unittest discover -s tests -v
& $python -B .\scripts\export_backend_contract.py
Push-Location frontend
try { npm run build } finally { Pop-Location }
```

Expect the focused and complete suites to pass without real provider calls.
The export writes `docs/api/openapi.json` and `docs/api/contracts.ts`. The
integration snapshot has 51 paths, 69 operations and 42 schemas. The checked-in
additions were inspected statically. Regenerate and compare against the running
application before treating the export as verified. The build uses existing
frontend dependencies.

For a bounded local HTTP check, open two PowerShell windows from the repository.
Use a new SQLite path so acceptance cannot touch an existing catalog.

```powershell
$env:VIDEO_CLOUD_ENABLED = '0'
$env:VIDEO_AUTO_INDEX = '0'
$env:VIDEO_MODEL_PROVIDER = 'llama.cpp'
Remove-Item Env:VIDEO_CLOUD_MODALITIES -ErrorAction SilentlyContinue
$database = Join-Path 'runtime\acceptance\product-integration' (([guid]::NewGuid()).ToString() + '.sqlite3')
.\Start-Backend.ps1 -Port 8065 -Database $database
```

In the second window, cancel the first chooser and select one or two disposable
synthetic recordings on the second call.

```powershell
$origin = 'http://127.0.0.1:8065'
$api = "$origin/api"
Invoke-RestMethod "$api/system/capabilities"
Invoke-RestMethod "$api/system/cloud-consent"
$picker = @{
    Uri = "$api/projects/library/import/local-picker"
    Method = 'Post'
    Headers = @{ Origin = $origin }
    ContentType = 'application/json'
    Body = '{"start_ingestion":false}'
    TimeoutSec = 180
}
Invoke-RestMethod @picker
$selected = Invoke-RestMethod @picker
$selected | ConvertTo-Json -Depth 10
Invoke-RestMethod "$api/library"
foreach ($item in $selected.videos) {
    Invoke-RestMethod "$api/sources/$($item.id)/processing"
    Invoke-RestMethod "$api/sources/$($item.id)/privacy"
}
Invoke-RestMethod "$api/system/provider-usage"
```

The first call returns `canceled=true`. Successful selections appear in the
library with paused processing, external source permissions false and zero
provider attempts. Repeat a selection to check index reuse. The focused
FFmpeg fixtures check changed-file rejection and guarded index removal. Share
test totals, the build result, and sanitized HTTP status and result fields.

## Split startup and unified workspace

Run these from the repository. They cover catalog rollback, preserved evidence
and conversation scope, FTS, origin protection, lifecycle and recovery,
recommendation responses and mocked provider revocation.

```powershell
Set-Location 'D:\Projects\gfg\askyourfootage'
$env:PYTHONPATH = (Resolve-Path .\tests).Path
Remove-Item Env:VIDEO_ACCEPTANCE_LEDGER -ErrorAction SilentlyContinue
$python = '.\.venv\Scripts\python.exe'
& $python -B -m unittest -v test_consolidate_catalogs test_backend_release test_projects test_conversational test_ingestion test_editorial_concepts test_evidence_provider test_task5
& $python -B -m unittest discover -s tests -v
Push-Location frontend
try { npm run build } finally { Pop-Location }
```

For an isolated launch, open three PowerShell windows from the repository:

```powershell
# Window 1
$env:VIDEO_CLOUD_ENABLED = '0'
$env:VIDEO_AUTO_INDEX = '0'
$fixture = Join-Path 'runtime\acceptance' ('split-' + ([guid]::NewGuid()).ToString() + '.sqlite3')
.\Start-Backend.ps1 -Port 4281 -Database $fixture
```

```powershell
# Window 2
.\Start-Frontend.ps1 -Port 4280 -BackendPort 4281
```

```powershell
# Window 3
$ui = 'http://127.0.0.1:4280'
$api = "$ui/api"
Invoke-RestMethod "$api/projects"
curl.exe -sS -o NUL -w '%{http_code}' -H "Origin: $ui" "$api/projects"
curl.exe -sS -o NUL -w '%{http_code}' -H "Origin: $ui" 'http://127.0.0.1:4281/api/projects'
curl.exe -sS -o NUL -w '%{http_code}' -H 'Sec-Fetch-Site: cross-site' "$api/projects"
$picker = @{ Uri = "$api/projects/library/import/local-picker"; Method = 'Post'
             Headers = @{ Origin = $ui }; ContentType = 'application/json'
             Body = '{"start_ingestion":false}'; TimeoutSec = 180 }
Invoke-RestMethod @picker # Cancel once
Invoke-RestMethod @picker # Pick one disposable recording
Invoke-RestMethod "$api/system/provider-usage"
```

The expected origin statuses are **200, 403, 403**. The picker should report
cancellation and then return the selected file's source ID. Repeat import to
check ID reuse. In the browser, create two projects and add the same source
to both, including a second short synthetic source in only one project.
Switch between them during a fixture's processing. Verify member lists,
conversations and evidence stay scoped, and that cited media seeks to the
displayed time. After restart using the same isolated path, check both
projects and the conversation history. Provider attempts should remain zero.
Use Ctrl+C in each service window, then try the combined launcher with the
same isolated database and verify both ports close on Ctrl+C.

For SQLite checks after the approved merge and after shutting down the
backend:

```powershell
& .\.venv\Scripts\python.exe -B -c "from pathlib import Path; import sqlite3; p=Path('runtime/workspaces/library.sqlite3').resolve(strict=True); db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True); print(db.execute('PRAGMA integrity_check').fetchall(),db.execute('PRAGMA foreign_key_check').fetchall()); db.close()"
```

Expect `[('ok',)] []`. Review the [consolidation commands](SETUP.md#import-existing-catalogs-without-indexing)
before any real destination write. Share test totals, the dry-run plan and
sanitized HTTP statuses.

## Visual retrieval and routing validation

The December 14, 2026 offline runs used synthetic recordings, temporary
catalogs, and mocked providers. The **focused run passed 35/35 in 22.675 s**.
The **broader run passed 46/47 in 42.785 s**. The mocked HTTP transport
observed one image for the exact timestamp and two for the comparison.
The tests also verified playable frame citations, frame-sharing and model
capability checks, and the reported shortfall when only one distinct
occurrence could be verified. No live or paid provider requests were made.

### Whole-scope regression reproduced on the baseline

`test_conversational.ConversationalTests.test_whole_scope_and_conversation_intents_use_the_right_evidence`
failed at `tests/test_conversational.py:565`. The same assertion failed when
replayed with the checked-in planner code from baseline `65a85d4` loaded in
memory. Both runs expected the opening of a chronological summary and
received “The selected interval has no playable indexed evidence.”

The fixture asks “How did our activities change from the beginning to the
end?” The baseline whole-recording predicate recognizes the boundary phrase
but requires an explicit recording noun for that route. The question omits
one. The comparison parser recognizes “beginning” but omits the bare word
“end” from its period alternatives, so it cannot form a pair. Planning
falls through to a beginning-only temporal interval. The fix recognizes the
explicit progression across both boundaries before selecting a temporal
interval. The original test passes with its assertions intact.

Run the regression independently from the repository root with the
offline settings used during validation.

```powershell
$env:PYTHONPATH = (Resolve-Path .\tests).Path
$env:VIDEO_CLOUD_ENABLED = '0'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m unittest test_conversational.ConversationalTests.test_whole_scope_and_conversation_intents_use_the_right_evidence
```

### Mixed questions in one persistent conversation

Saved request diagnostics showed that the older conversation's negative visual
search reached the then-default 15-second deadline (now 32 seconds by default)
with hybrid reasoning enabled and no citation anchor. Original-frame decoding
accounted for 9.75 s. The fresh
conversation completed both candidate checks in 13.91 s, so the observed
difference was the completed verification work within the deadline. The
recorded requests do not identify what caused decoding to take longer.

A bounded visual search now saves an insufficient-evidence answer if it
completed a frame review before reaching its deadline and found no matches.
It discloses incomplete coverage. Provider failures and timeouts before any
completed review still surface separately. Standalone visual sightings use
their own scope even when a previous speech citation is selected. The backend
checks sharing for the requested modality. In chat, a local retry applies to
that request, and submitting a new question can replace a failed pending turn.

The broader offline suite passed **52/52 in 76.474 s**, including speech,
visual localization, exact-time analysis, comparison, and later speech in
the same persistent chat. It also covered provider authorization, deadline
diagnostics, and both whole-recording and anchored temporal behavior.
The frontend TypeScript and Vite build passed.

The real Edge browser through the local Vite proxy received retrieval
progress at **97 ms**, a heartbeat at **159 ms**, the first verified answer
chunk at **1,615 ms**, and completion at **1,616 ms**. The fixture holds the synthetic answer
while the test measures arrival. The same browser test submitted a new
question after a failed turn, stayed on the original conversation URL, and
confirmed the new answer and cleared pending state after reload. The test
passed in **17.832 s** with no live provider requests.

## Interpreting acceptance results

A passing suite does not establish intelligence quality, perfect visual
understanding, or an independent 90% accuracy rate. Those claims were not part
of this migration and are explicitly not made.
