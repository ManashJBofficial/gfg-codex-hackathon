# Setup

## Prerequisites

| Requirement | Validated version | Notes |
|---|---|---|
| Windows x64 | Windows 10/11 | Current production target |
| Python | 3.14.0 x64 | `py -3.14` must be available |
| Node.js / npm | Node 26.13.1 / npm 11.20.0 | Vite 7 requires Node 20.19+ or 22.12+ |
| FFmpeg / FFprobe | 9.1 full build | Must be on `PATH` |
| NVIDIA driver | 610.47 (optional) | For NVDEC / CUDA Whisper; CPU is supported |
| Disk | ~4 GB for venv, node_modules, frontend and model cache | Media and catalogs additional |

## Automated setup

The first browser launch opens a workspace setup wizard. It records the
current step and completion in SQLite. Settings can reopen it later.

For an app-managed provider on Windows, save the HTTPS endpoint, model ID,
and API key. Windows DPAPI encrypts the key for the current user in
`runtime/credentials/`; the catalog stores a reference. The free connection
check requests the model list. The compatibility check requires separate
approval for one possibly billed text-and-vision request with a generated
image. It counts toward the workspace provider budget.

Connect & Continue combines the approved compatibility check, sharing consent,
and provider activation. The new configuration applies immediately. Detailed
privacy and MCP settings are available separately in Settings. Launch the
workspace as usual:

```powershell
.\Start.ps1 -Catalog library
```

Hybrid becomes the default after setup is complete, the active model has
passed compatibility checks, and the selected recording scope permits its
required evidence types. Local search remains available in the composer.
Environment-configured providers remain supported. Configuring credentials
through the wizard leaves automatic cloud ingestion disabled.

```powershell
Set-Location <path-to-askyourfootage>
.\Setup.ps1
```

The script is idempotent:

1. Creates `.venv` with `py -3.14 -m venv` (no `--system-site-packages`).
2. Installs `requirements.txt` and, unless `-SkipMcp`, `requirements-mcp.txt`.
3. Runs `pip check`.
4. Verifies `ffmpeg` and `ffprobe` and reports the GPU probe.
5. Creates `runtime/` and `models/` subdirectories.
6. Runs `npm ci --cache runtime/cache/npm` and `npm run build` in `frontend/`.

Options:

- `-DownloadModels` — download CLIP ViT-B/32 vision/text, MiniLM and Faster
  Whisper Large-v3-Turbo (recommended) into `models/`.
- `-Cuda` — install optional NVIDIA Python libraries.
- `-SkipMcp` — do not install the MCP SDK.
- `-SkipFrontend` — skip npm install/build.

For an exact reproduction of the validated environment, `requirements.lock`
contains the full resolved set produced by `pip freeze`. The regular manifests
remain the supported installation path; the lock is an audit and rollback aid.

## Model assets

Weights are never committed. The migrated catalog validation used:

- `models/clip/models--Qdrant--clip-ViT-B-32-vision` (snapshot
  `e0c24ed0fa57fa3e4f97f30de74c51d944036ace`)
- `models/clip/models--Qdrant--clip-ViT-B-32-text` (snapshot
  `48ca1db27cb4063eb311ec2aa7f087a808112876`)
- `models/clip/models--Qdrant--all-MiniLM-L6-v2-onnx` (snapshot
  `d13954661f83248295ba75c1ed411eef3b7b936e`)
- Faster Whisper Large-v3-Turbo (recommended), downloaded to
  `models/whisper/large-v3-turbo` (snapshot
  `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`).
- Faster Whisper Small, optional lightweight model retained at the approved
  external snapshot
  `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-small\snapshots\536b0662742c02347bc0e980a01041f333bce120`
  for existing-catalog context compatibility.

Fresh installations can run:

```powershell
.\Setup.ps1 -DownloadModels
# or
.\.venv\Scripts\python.exe scripts\download_models.py --all
```

For an existing catalog, changing the Whisper path or file mtimes changes
`audio_version` and may re-key semantic context. Keep the external path stable
or accept that trade-off after reviewing the catalog.

`models/CHECKSUMS.txt` records required identifiers and SHA-256 values. Optional
llama.cpp assets live under `models/llama/` or any configured local path.

## Catalogs

The migration includes two verified canonical catalogs:

- `runtime/workspaces/series.sqlite3` — Minecraft Day 7 + Day 8, 2 sources,
  337 observations, 2,746 transcripts.
- `runtime/workspaces/roundtable.sqlite3` — Roundtable, 1 source, 118
  observations, 1,039 transcripts, 5 conversations / 10 turns.

Both were copied with SQLite's online backup API from read-only source
connections and passed `PRAGMA quick_check` and `foreign_key_check` with source
IDs and fingerprints unchanged. The catalogs still reference the original media
at absolute paths; access is read-only. Media relocation is a separate future
procedure.

A fresh install creates `runtime/workspaces/library.sqlite3` on first start.
The frontend switches among projects in that workspace.

### Import existing catalogs without indexing

Stop backends using the destination or either input catalog. From the repository:

```powershell
$python = '.\.venv\Scripts\python.exe'
$catalogs = @('--series', '.\runtime\workspaces\series.sqlite3',
              '--roundtable', '.\runtime\workspaces\roundtable.sqlite3',
              '--destination', '.\runtime\workspaces\library.sqlite3')
& $python -B .\scripts\consolidate_catalogs.py --dry-run @catalogs
# Run only after reviewing the dry run and approving the destination write.
& $python -B .\scripts\consolidate_catalogs.py --apply @catalogs --backup-dir .\runtime\consolidation
```

The dry run executes the same checks against an isolated temporary copy.
Apply takes the workspace lease, creates a verified SQLite backup of an
existing destination, and commits both catalogs together. Leave room for
the backup and SQLite journal. Original catalogs are attached read-only.
Source IDs, native timestamps, vectors, transcripts, observations, evidence
and conversation history stay intact. The reserved input `library` projects
become separate named projects so previous project-scoped turns retain their
original membership. Colliding project or conversation identifiers can be
remapped and are listed in the report. Identical evidence rows are reused.
Conflicting source identities or evidence stop the transaction for review.
Existing pending input jobs are held when necessary. Import receipts prevent
duplicates on a repeat of the same catalog paths. This is a one-time snapshot
import, so changes made to the inputs afterward are not synced automatically.

The tool does not copy source or workspace consent, outbound usage, or
derived conversational caches. A destination with an active workspace grant
must have that grant revoked before import. Run local-only for post-merge
inspection and check the originals remain available at their registered paths.
If needed, select the reported backup as the database in an isolated backend
to inspect the prior state before any restore.

## Configuration

The backend reads process environment variables; it does not auto-load `.env`.
Use PowerShell, a process manager, or the launchers. Copy names from
[.env.example](../.env.example); never commit values.

Common profiles:

**CPU local retrieval / playback**

```powershell
$env:VIDEO_DECODE_BACKEND = 'cpu'
$env:VIDEO_CLIP_DEVICE = 'cpu'
$env:VIDEO_AUDIO_DEVICE = 'cpu'
$env:VIDEO_GPU_SCHEDULE = 'sequential'
$env:VIDEO_CLOUD_ENABLED = '0'
```

**Cloud reasoning (explicit opt-in)**

Configure DeepSeek or any OpenAI-compatible provider in Settings; API keys are
stored in Windows secure storage. Record per-workspace consent in the
application. `VIDEO_CLOUD_ENABLED=1` and `DEEPSEEK_API_KEY` remain optional
environment overrides for launcher-configured providers. No consent is created
automatically. The provider and model identity strings must remain unchanged
for existing grants.

**Optional local llama.cpp**

Place the runtime and GGUF files under `models/llama/` or set
`VIDEO_LLAMA_SERVER`, `VIDEO_LLAMA_MODEL`, `VIDEO_LLAMA_MMPROJ`. Start
`scripts/model.ps1` before the backend. This is not required for CPU or cloud
operation.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -c "import backend.app, backend.mcp_server; print('imports ok')"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Start both services in one PowerShell window:

```powershell
.\Start.ps1
# Built frontend with the same proxy:
.\Start.ps1 -Preview
# Optional alternate ports and backend reload:
.\Start.ps1 -FrontendPort 4282 -BackendPort 4283 -Reload
```

Or start independently in two PowerShell windows:

```powershell
# Window 1
.\Start-Backend.ps1 -Port 4281
# Window 2
.\Start-Frontend.ps1 -Port 4280 -BackendPort 4281
```

Open `http://127.0.0.1:4280/`. Vite reloads frontend changes and proxies
relative `/api` requests to the backend at `127.0.0.1:4281`. Use
`-Reload` on the backend for source development between ingestion runs.
Use Ctrl+C to stop the foreground service or both services under the combined
launcher. Occupied ports are reported rather than silently changed.

Open `http://127.0.0.1:4280/api/system/capabilities` to check models.
The browser should stay on the frontend origin for API calls. The backend
rejects direct cross-origin or opaque-origin requests such as pages opened
with `file://`. There is no unrestricted CORS policy.

## Troubleshooting

- **`The isolated environment is missing`** — run `.\Setup.ps1`.
- **`FFmpeg and FFprobe must be available`** — install a full build, e.g.
  `winget install --id Gyan.FFmpeg -e`, then open a new shell.
- **Visual search has no CLIP cache** — download or copy the three required
  snapshots under `models/clip`, or set `VIDEO_CLIP_CACHE`.
- **Speech disabled** — set `VIDEO_WHISPER_DIR` to a snapshot containing
  `model.bin`, `config.json` and `tokenizer.json`.
- **`workspace is already served`** — one backend per database; use another
  catalog or stop the other instance.
- **Frontend unavailable** — start Vite with `.\Start-Frontend.ps1`. If you
  selected `-Preview`, build first with `npm run build` in `frontend/`.
