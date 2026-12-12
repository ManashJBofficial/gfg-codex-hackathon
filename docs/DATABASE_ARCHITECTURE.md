# Database architecture

AskYourFootage uses one SQLite workspace per catalog. The same database stores
sources, projects, ingestion checkpoints, visual and audio evidence, semantic
projections, knowledge, conversations, consent and provider accounting. There is
no ORM and no separate metadata database.

This document describes the persisted architecture verified on 2026-12-12,
including the empty-library lifecycle, restart behavior and known limitations
that affect frontend integration.

## 1. Physical topology

| Property | Value |
|---|---|
| Engine | SQLite 3, single file plus `-wal` / `-shm` while open |
| Journal mode | WAL |
| Busy timeout | 5,000 ms |
| Foreign keys | `PRAGMA foreign_keys=ON` on every application connection |
| Connections | Short-lived; no shared connection pool |
| Application table objects | 43: 42 ordinary tables + one FTS5 virtual table |
| FTS5 shadow tables | 5 (`search_content`, `search_data`, `search_docsize`, `search_idx`, `search_config`) |
| Physical table objects | 48 |
| Indexes | 58 |
| Triggers | 25 |
| Default workspace | `runtime/workspaces/library.sqlite3` (`VIDEO_DB`) |
| Runtime lease | `<database>.runtime.lock`; one writer process per workspace |

A new database is created automatically on first connection. The verified
empty-library baseline was 462,848 bytes with 48 table objects, 58 indexes,
WAL mode, FTS5 `search` and `integrity_check=ok`.

The canonical catalogs in `runtime/workspaces/` are:

| Catalog | Size | Integrity | FK violations |
|---|---:|---|---:|
| `library.sqlite3` | 462,848 B | `ok` | 0 |
| `series.sqlite3` | 460,988,416 B | `ok` | 0 |
| `roundtable.sqlite3` | 121,569,280 B | `ok` | 0 |

All acceptance databases created for this gate also passed `integrity_check`
with zero foreign-key violations.

## 2. Initialization and migrations

`backend/store.py` owns initialization:

1. Resolve/create the database parent directory.
2. Open a connection, enable foreign keys and set the busy timeout.
3. Apply `backend/schema.sql` with `CREATE TABLE/INDEX/TRIGGER IF NOT EXISTS`.
4. Apply additive migrations guarded by `PRAGMA table_info` and
   `dashboard_migration`.
5. Ensure the built-in `library` project exists.

The schema is additive and idempotent. There is no down-migration or schema
version counter; deploy new columns/tables with `IF NOT EXISTS` and guarded
`ALTER TABLE`, as the existing migrations do.

`Start.ps1 -Database <path>` selects the workspace. The runtime lease prevents a
second backend from serving the same database. Do not start two writers and do
not edit the file while a backend owns it.

## 3. Transaction and concurrency model

- Normal writes use a short connection with an explicit transaction; commits are
  frequent and resumable.
- Registration and job claiming use `BEGIN IMMEDIATE` to serialize writers.
- Ingestion commits visual chunks, speech checkpoints and semantic evidence
  incrementally, so a crash loses at most the in-flight checkpoint.
- One durable ingestion worker claims one queued job at a time. Manual
  audio/semantic/fusion jobs are in-memory and outside that durable queue; this
  is a known queue-contract limitation, not a second SQLite writer.
- Reads are allowed during ingestion. WAL keeps readers from blocking the
  writer, subject to the busy timeout and the write-lock behavior of
  `GET /api/projects/{id}/context`.
- FTS writes are application-synchronized. There are no FTS triggers; new write
  paths must use the existing helpers that update `search`.

## 4. Table groups

### Sources and media

`source` is the recording registry. It stores the path-derived ID, absolute
path, SHA-256 fingerprint, size, mtime, origin, duration, stream metadata,
visual/audio versions, status fields, revision, creation time and optional
`display_name`.

Derived media tables include:

- `chunk`, `frame`, `image`, `embedding` — visual sampling, JPEG blobs and CLIP
  vectors. Normal stored frames are 320 px JPEG thumbnails; full frames are
  decoded from the original on demand.
- `transcript`, `transcript_embedding`, `audio_chunk`, `speech_checkpoint` —
  speech segments, MiniLM vectors and resumable ASR checkpoints.
- `screen_text`, `screen_text_sample`, `native_ocr_checkpoint` — native OCR
  output and checkpoints. These tables were empty in the canonical catalogs;
  OCR is not validated against real data.

### Projects and membership

- `project` — `library` plus user projects; `auto_ingest` and
  `automatic_reasoning` flags.
- `project_video` — membership, `position`, `recorded_on`,
  `explicitly_ordered`; primary key `(project, source)`.
- `project_relation`, `project_knowledge_seen`, `project_knowledge_dirty`,
  `project_knowledge_summary` — project knowledge projection and change tracking.
- `project_order_dirty`, `project_order_cursor` — ordering reconciliation.

A source can belong to multiple projects. `POST /api/sources` attaches to
`library`; project import attaches only to the requested project. The `library`
project is therefore not a universal membership container.

### Ingestion jobs

`ingestion_job` is the durable job row:

- `source`, `state`, `error`, `retry_at`, `retries`, `reasoning`
- `stages` JSON, `started_at`, `updated`, `active_since`, `active_seconds`
- terminal states include `complete`, `local_only`, `error`, `cancelled`

`dashboard_migration` records applied migrations. Job stages are advisory
presentation data; the job state row is authoritative.

### Evidence and semantic projections

- `semantic_evidence` — retrieval evidence with source/revision/time ranges.
- `observation`, `observation_embedding` — sampled visual observations.
- `summary`, `overview`, `event`, `verification`, `multimodal` — chapters,
  summaries, events and cross-modal projections.
- `knowledge_source`, `knowledge_item`, `knowledge_term` — per-source knowledge.

### Conversations and investigations

- `conversation` — project, name, scope, source IDs, transcript flag, timestamps.
- `conversation_turn` — user/assistant payloads, citations, contract, scope.
- `conversational_cache`, `investigation` — cache and investigation state.

Conversations are not deleted when a source or project membership disappears.
They become historical; turns can carry `mode=historical` and `stale=true`.

### Consent and provider accounting

- `consent` — source/fingerprint grants and modality denials. The existing
  scope key distinguishes source grants, speech grants and inherited-grant denials.
- `workspace_cloud_consent` — workspace-scoped cloud grant, seeded at startup
  from `VIDEO_CLOUD_MODALITIES`.
- `provider_request`, `provider_account` — usage/budget ledger.

Startup seeds only an absent workspace record. Workspace revocation stores
an empty modality list, so environment settings cannot restore a revoked
grant on restart. The consent changes reuse the current tables.

### FTS5

`search` is an FTS5 virtual table with 5 shadow tables. It is populated by
application helpers for transcripts, events, knowledge and other text. It has no
foreign keys or triggers; canonical data was clean, but future write paths must
keep it synchronized.

## 5. Persistence lifecycle

### Registration

`Engine.register`:

1. Probes the file with FFprobe and computes the SHA-256 fingerprint.
2. Derives a path-based source ID and checks for an existing source by ID/path,
   then by fingerprint + visual version.
3. Starts a `BEGIN IMMEDIATE` transaction.
4. Inserts or updates the source and project membership.
5. Creates/updates the `ingestion_job` row if the project requests ingestion.
6. Attaches to the requested project or `library`.

Duplicate registration of the same path returns the existing source. Registering
identical content at a different path can dedupe to the existing fingerprint.
A different fingerprint at an indexed path returns `source_changed` before
any source, project membership or index is replaced.

### Ingestion

The durable worker:

- claims `queued` (or due `retry_scheduled`) jobs in `updated` order;
- persists `running`, stage JSON, checkpoints and coverage as it works;
- writes visual chunks, transcripts and evidence incrementally;
- finishes as `complete`/`local_only`, `error`, `paused` or `cancelled`;
- retries rate-limit/transient failures up to the configured limit.

On startup with auto-index enabled, `running` jobs are requeued. Pausing jobs are
normalized to `paused`; canceling jobs to `cancelled`. A killed job therefore
resumes from its last checkpoint instead of remaining `running` forever.

Runtime verification:

- Pause -> resume: 13/13 checks; paused row persisted, resumed to ready.
- Cancel: canceled state persisted; source remains registered.
- Crash mid-visual: 2/2 pre-kill and 6/6 recovery checks; job requeued,
  completed with full coverage, no running stage, integrity `ok`.
- Missing original: 7/7 retry checks; job failed with a persisted error, then
  completed after the file was restored.

### Restart

The verified restart kept:

- both sources and their membership;
- the conversation and both turns;
- project detail and library page;
- database integrity and zero FK violations.

### Deletion and cascade behavior

- `DELETE /api/sources/{id}?remove_index=true` removes the search rows and the
  `source` row, cascading derived chunks, frames, transcripts, observations,
  jobs, consent and membership rows. It collects removed image hashes and
  deletes orphan `image`/`embedding` blobs. The original media file is preserved.
- `DELETE /api/projects/{id}` deletes the project and its memberships
  (`project_video` cascade), but preserves sources, indexes and conversations.
- `DELETE .../conversations/{id}` deletes the conversation and its turns.
- Removing a project member deletes only that membership; the source and index
  remain.

The lifecycle test verified that source deletion preserved the original file,
removed the source row, and left integrity `ok` with zero FK violations.

## 6. Integrity, backup and recovery

- Inspect with a read-only connection:
  `file:<path>?mode=ro` plus `PRAGMA query_only=1`.
- Check `PRAGMA integrity_check` and `PRAGMA foreign_key_check`.
- Back up with SQLite's backup API, not an operating-system copy, while a writer
  is active. A raw copy can capture a torn WAL state.
- Do not copy a database while the backend owns the runtime lease. Stop the
  backend or use the backup API.
- The acceptance gate read all canonical and acceptance databases read-only and
  found `integrity_check=ok` and zero FK violations in all seven.

## 7. Known database limitations

| ID | Limitation | Frontend impact |
|---|---|---|
| D2 | Visual invalidation can orphan `image`/`embedding` blobs | Disk growth after repeated reindex; no read impact |
| D3 | Normal evidence endpoint serves a 320 px thumbnail | Use `?original=true` or `/original-frame` for zoomable proof |
| D4 | `project_order_cursor` can survive member/source removal | Project ordering/projection can be partial until refresh |
| D5 | `GET /projects/{id}/context` writes and can lock | Treat as explicit refresh, not a passive poll |
| D6 | No unique DB constraint on source path/fingerprint | Application guard is sufficient for one writer; do not add blindly |
| D7 | `Store.view` is not a single read snapshot | Source detail can be momentarily inconsistent during ingestion |
| D8 | FTS is application-synchronized, no triggers | New write paths must update `search` explicitly |
| D10 | Historical/cache/provider tables grow without pruning | Long-running workspaces need retention maintenance |
| — | Canonical media paths are external absolutes | Playback/original frames fail if files disappear |
| — | Native OCR tables are empty | OCR/screen-text features are unvalidated on real data |

D5 is avoided by keeping the project context endpoint out of the polling loop.

## 8. Operational commands

```powershell
# Read-only integrity check
.\.venv\Scripts\python.exe -B -c "import sqlite3; db=sqlite3.connect('file:runtime/workspaces/library.sqlite3?mode=ro', uri=True); print(db.execute('PRAGMA integrity_check').fetchall()); print(len(list(db.execute('PRAGMA foreign_key_check'))))"

# Run the regression suite
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# Inspect acceptance results
Get-Content ..\repository-migration\DATABASE_LIFECYCLE_RESULTS.json
```

For relocation, use `scripts/relocate_media.py` with an explicit mapping, a
backup under `runtime/relocation`, and a receipt. Do not re-register or reindex a
canonical recording merely to change a path.
