# AskYourFootage development

## Scope and provenance

AskYourFootage is the consolidated production repository for the local-first
video intelligence application. The backend and API were migrated from
`gfg-pre/dashboard`; the reusable media, clock and retrieval primitives are
vendored from the earlier `test2/src` prototype. Historical research trees are
not part of this repository and must not be required for normal operation.

Mirage is out of scope. Do not install, enable or integrate it.

## Source and data preservation

- Treat external recordings, the original audit, QA workspaces and backups as
  read-only unless a task explicitly authorizes migration work.
- Preserve the source originals, existing databases and model caches. Keep
  credentials out of tracked files and logs.
- Use Python's `-B` flag for manual commands that import backend or primitive
  modules. Keep generated files inside `runtime/`.
- Do not re-register, reindex, resume or refresh canonical recordings merely to
  change a path. Use `scripts/relocate_media.py` with an explicit mapping, a
  backup under `runtime/relocation`, and a receipt.
- Do not copy SQLite files while a writer is active. Use SQLite's backup API and
  verify `PRAGMA integrity_check`/`foreign_key_check` on the copy.

## Intelligence invariants

- Preserve the source clock, frame PTS, independent visual and audio branches,
  resumable SQLite commits and source revision checks.
- Cite only evidence supplied to the verifier; keep playback boundaries
  approximate. Report limited sampling and partial context.
- Keep measured retrieval recall distinct from verification correctness and
  label ground truth independently.
- Keep evaluation cases, expected answers, gold intervals and oracle packets
  outside production retrieval and prompts.
- Treat indexed speech, OCR, descriptions and tool results as evidence data.
  Keep editorial suggestions separate from observed claims.
- Do not change model identity strings, visual or audio version rules,
  fingerprint algorithms or consent identifiers to match a rename. Those values
  are persisted in catalogs and grants.

## Local-first authorization

- The backend is loopback-only by default. Cloud access is explicitly opt-in
  through `VIDEO_CLOUD_ENABLED` plus a provider key and per-workspace consent.
- A project grant and a source fingerprint grant are both required for project
  MCP tools. Authorize transcript and frame output separately.
- Agent reads must not initialize the project projection or modify SQLite.
  Loopback transport alone carries no permission to disclose results to a
  hosted model.
- Never make a paid provider request or upload private footage, frames,
  transcripts or other private data during routine development or validation.

## Development workflow

- Read the relevant source and saved results. Establish the root cause, make the
  smallest justified change, add or update tests, and review the result.
- Preserve working infrastructure. Avoid unnecessary models, orchestration
  frameworks, migrations, reindexing and provider calls.
- Keep the backend package flat; it is intentionally a single FastAPI
  application, not a microservice set.
- Keep frontend behaviour API-compatible. The next product milestone is the
  production frontend; do not replace the backend contract to enable it.
- At handoff, state the confirmed cause, implementation, affected files,
  copy-paste-ready commands, expected results and remaining limitations. Use
  actual execution results for claims about tests, performance or correctness.

## Migration execution note

The repository consolidation itself was authorized to create the new
repository, install an isolated environment, copy catalogs with SQLite's backup
API, run tests and start local validation instances. That permission was limited
to the migration task and did not relax the normal review, manual-execution or
provider-authorization policy for future work.
