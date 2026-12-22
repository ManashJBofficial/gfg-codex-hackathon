# Setup

## Windows desktop release

Download an available x64 release from [GitHub Releases](https://github.com/ManashJBofficial/gfg-codex-hackathon/releases). For version 0.1.1, run `AskYourFootage-Setup-0.1.1-cuda.exe` for NVIDIA GPUs or `AskYourFootage-Setup-0.1.1-vulkan.exe` for AMD Radeon and other Vulkan-capable GPUs. Each installs per-user with Start menu and optional desktop shortcuts and uses its own app folder while sharing the per-user application data location and workspace lock. There is no separate CPU installer in 0.1.1; both installers include automatic CPU fallback. Local release builds also produce portable ZIPs (`-Cuda` / `-Vulkan`); keep an extracted folder complete and open `AskYourFootage.exe` inside it. Python, Node, npm and FFmpeg are included in the desktop build. Windows 10/11 and Microsoft Edge WebView2 are the target runtime. If WebView2 fails, the app offers a browser fallback with a dialog that keeps the local backend running until dismissed. Install the [WebView2 Evergreen Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) for native-window operation if needed.

The first-run wizard shows detected GPU, speech engine, model sizes, live download progress, retry controls and an offline import option. The recommended download is approximately 2.3 GB for the CUDA build or 1.3 GB for the Vulkan build (required CLIP/MiniLM models plus the recommended speech model). With an internet connection, download it from the wizard. With an existing AskYourFootage `models` folder or Hugging Face `hub` cache, choose **Use an existing model folder**, enter its absolute local path, and select the desired model. The app copies the pinned, verified snapshots into its managed cache. The source cache is read-only. Allow enough free disk space for the copied or downloaded files and temporary staging. Models persist across app updates. Local indexing and search run offline after the models are available.

The installed executables are separate from mutable state. `%LOCALAPPDATA%\AskYourFootage` contains `workspaces`, `models`, `settings`, `credentials` (Windows DPAPI-encrypted provider credentials), `cache`, `media` and `logs`. Originals remain at their registered locations. `ASKYOURFOOTAGE_DATA_DIR` can select another absolute local data folder outside the install directory, particularly for test instances. Back up a stopped workspace with the existing documented backup procedure before migration or update. The installer and uninstaller operate on the app directory and leave user data and models in place. The portable ZIP also shares this per-user data location. Existing source-development catalogs are not silently migrated. Copy a verified backup into the desktop data workspace only after reviewing the catalog paths and backup integrity.

The app binds a dynamically selected port on `127.0.0.1` and serves the frontend, OpenAPI and API from that same origin. It stops the backend when the desktop window closes. A second launch using the same data directory displays an already-running message. The bundled `AskYourFootage-MCP.exe` is the optional stdio bridge; obtain its current scoped configuration from Settings while the desktop app is running. Cloud disclosure remains opt-in.

The 0.1.1 public release provides two GPU-targeted installers: `AskYourFootage-Setup-0.1.1-cuda.exe` (approximately 609 MB) and `AskYourFootage-Setup-0.1.1-vulkan.exe` (approximately 166 MB). There is no universal CPU installer in 0.1.1. Local release builds also produce `AskYourFootage-<version>-win64-cuda-portable.zip` (approximately 782 MB, 1.33 GB extracted), `AskYourFootage-<version>-win64-vulkan-portable.zip` (approximately 243 MB), and the base CPU developer package. The CUDA package includes the pinned CUDA 12 cuBLAS and cuBLASLt DLLs required by the tested Faster Whisper configuration. The CUDA edition installs in `%LOCALAPPDATA%\Programs\AskYourFootage CUDA` with its own shortcuts and uninstaller; all editions share the per-user application data location and workspace lock. The destination PC needs a compatible NVIDIA driver for CUDA acceleration or a current Vulkan-capable GPU driver for the Vulkan edition. NVIDIA lists Windows driver 576.57 for CUDA 12.9 Update 1 ([release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html)). Python, a CUDA Toolkit and a virtual environment are unnecessary. The CUDA package uses the existing GPU admission check (at least 2,304 MiB free VRAM) and retries CPU on CUDA initialization or inference failure. CLIP and video decoding use CPU in both desktop builds. Model downloads are separate. Keep each extracted application's complete folder together.

### Build the desktop release (developer machine)

Use Windows x64 with Python 3.14, Node 20.19+/22.12+ and npm. From the repository root:

```powershell
.\scripts\build_windows.ps1
# If the project venv and frontend dependencies are already installed:
.\scripts\build_windows.ps1 -SkipDependencyInstall
```

The script installs the repository runtime and `requirements-build.txt` when needed, builds Vite, stages the SHA-256-pinned FFmpeg 9.1 essentials archive, packages the CPU runtime with PyInstaller onedir, runs the packaged headless smoke in an isolated data folder, and writes a portable ZIP, `SHA256SUMS.txt`, `build-verification.json` and a release-notes template under `runtime/packaging/releases/`. It compiles `AskYourFootage-Setup-<version>.exe` if Inno Setup's `ISCC.exe` is on PATH or given via `-IsccPath`. The build prints the exact ISCC command if the compiler is absent. The default version comes from `frontend/package.json`; use `-Version 0.1.0` to set it explicitly. Each build has a separate output folder.

Build the separate CUDA release with:

```powershell
.\scripts\build_windows.ps1 -Cuda
```

The CUDA build checks the installed cuBLAS version against `requirements-gpu.txt` and installs the pinned runtime packages if needed. It copies `cublas64_12.dll`, `cublasLt64_12.dll` and the cuBLAS license. Actual frozen CTranslate2 4.9.2 Large-v3-Turbo transcription succeeded on an RTX 2050 with the other 13 NVIDIA DLLs absent, and omitting either cuBLAS DLL caused CPU fallback. The minimal runtime is specific to this validated configuration; repeat the audit if CTranslate2 or its CUDA dependencies change. When a local Whisper snapshot is available under `models/whisper`, the build generates spoken test audio and transcribes it twice through the packaged speech processor, first with normal GPU admission and then with `CUDA_VISIBLE_DEVICES=-1`. The receipt in `build-verification.json` records actual device, transcript, evidence device, mapped CUDA library paths and admission. Use `-CudaSmokeModel <absolute-model-directory>` to supply a different existing snapshot. Without a local model, the receipt records that transcription was skipped. A machine without sufficient VRAM verifies the CPU path; perform an additional CUDA transcription check before publishing. The CUDA output has its own release directory, ZIP and installer names. Inno Setup uses solid LZMA2 compression for both installers.

### Vulkan speech release

Build with the Windows x64 C++ Build Tools for Visual Studio 2022, CMake on PATH, and a recent Vulkan SDK containing `glslc`, Vulkan headers/library and SPIRV-Headers (`VULKAN_SDK` must point to the SDK). The build script downloads the pinned official whisper.cpp v1.9.5 source archive, verifies its SHA-256, and stages only the worker, dynamic CPU/Vulkan backends, and license/source notices under `runtime/packaging/inputs/whisper-vulkan`. The SDK, CMake and compiler are build-time tools. The packaged app needs a current Vulkan-capable GPU driver, Windows x64 with AVX2, and WebView2. Python, Node, FFmpeg and the CUDA Toolkit are unnecessary on a destination PC.

```powershell
.\scripts\build_windows.ps1 -Vulkan
```

The build produces `AskYourFootage-Setup-<version>-vulkan.exe` and `AskYourFootage-<version>-win64-vulkan-portable.zip` in a new release folder when the build and verification complete and Inno Setup is installed. CPU and CUDA packages retain their existing names. Vulkan shaders are embedded in the native backend DLL. The GPU driver's Vulkan loader is used from Windows. The bundle audit rejects CUDA libraries, GGML model weights and recording/catalog files.

On first launch of the Vulkan variant, choose **Download recommended models** to obtain the required CLIP/MiniLM models and the pinned `ggml-large-v3-turbo-q5_0.bin` (574,041,195 bytes) from the [official GGML model repository](https://huggingface.co/ggerganov/whisper.cpp/commit/98aa99a0a9db05ae2342309f5096248665f7cba3). Offline import accepts a model folder or the matching Hugging Face cache. The app verifies the model's byte size and SHA-256 before use. The Vulkan model preference is stored separately from the CPU/CUDA model preference. Existing Faster Whisper models can be selected in Settings for CPU transcription.

The Vulkan worker loads the model once per active transcription job. Admission checks the Vulkan driver and available devices. Successful GPU initialization must be confirmed by whisper.cpp before the app reports **Speech on Vulkan GPU**. If initialization or inference fails, the job retries on CPU with the GGML model. If that worker cannot run, an installed compatible Faster Whisper model can be used. Missing GGML uses an existing Faster Whisper snapshot if available. Each completed track window records the actual backend, device and model; resumed work retains prior checkpoints, including windows produced with a different speech engine. Whisper.cpp token-derived word timings are approximate and require human evaluation for alignment-sensitive use.

For a source checkout or a separate Vulkan desktop instance, set the following environment overrides before launch as needed.

| Setting | Values and default |
| --- | --- |
| `VIDEO_SPEECH_BACKEND` | `auto`, `faster_whisper`, `whisper_cpp` (Vulkan package defaults to `whisper_cpp`) |
| `VIDEO_AUDIO_DEVICE` | `auto`, `cpu`, `cuda`, `vulkan` (Vulkan package defaults to `vulkan`) |
| `VIDEO_SPEECH_CPU_THREADS` | Positive integer up to available logical CPUs; default half the logical cores, capped at 8, minimum 1 |
| `VIDEO_SPEECH_CPU_BEAM_SIZE` | 1–5; default 5, use 1 for an opt-in faster CPU profile with possible accuracy loss |
| `VIDEO_WHISPER_CPP_SERVER` | Optional absolute path to a compatible pinned whisper-server executable for development |

The default Faster Whisper beam and word timestamps stay unchanged. Silero VAD continues to run separately; recognized windows are mapped to the original source clock. GPU Faster Whisper retains two host threads. The processing queue counts 30-second **track windows**, so a recording with 282 time windows and four tracks has 1,128 track windows before duplicate, silent and mix decisions.

#### RX 6600 acceptance status and benchmark procedure

The AMD Radeon RX 6600 has been manually checked on Windows 11 with driver 32.0.21045.5002 for Vulkan detection (`vulkan_probe: ok`), **Speech on Vulkan GPU** selection, and MKV/HEVC 10-bit preview playback. Elapsed-time benchmarking on the RX 6600 has not yet been recorded, so no AMD speedup claim is made. To benchmark it, use a separate test data folder and an authorized local test recording. Download or import the GGML model. Expand the recording on the Recording Status page and confirm **Speech on Vulkan GPU** during speech processing. Inspect Technical details for actual device and any fallback reason. Pause and resume partway through; confirm completed track windows and playable timestamped transcripts are retained. Close the app and check that `whisper-server.exe` exits.

The packaged smoke uses a synthetic spoken WAV and writes `logs/vulkan-smoke.json` to the test data directory. Supply the exact GGML weight file and a short local WAV, or use the build's `-VulkanSmokeModel` option for automatic normal and forced-CPU smoke. The builder also verifies the missing-GGML fallback when it finds an existing Faster Whisper snapshot. Without a GGML model, real Vulkan transcription is recorded as skipped. The following commands run the installed executable in new test data directories, first with the GPU and then on forced CPU.

```powershell
$app = 'C:\path\to\AskYourFootage.exe'
$model = 'C:\path\to\ggml-large-v3-turbo-q5_0.bin'
$wav = 'C:\path\to\short-test-speech.wav'
$env:ASKYOURFOOTAGE_DATA_DIR = Join-Path $env:LOCALAPPDATA 'AskYourFootage-vulkan-smoke'
$env:VIDEO_SPEECH_BACKEND = 'whisper_cpp'
$env:VIDEO_AUDIO_DEVICE = 'vulkan'
Start-Process -FilePath $app -ArgumentList '--vulkan-smoke', '--smoke-model', ('"' + $model + '"'), '--smoke-audio', ('"' + $wav + '"') -Wait
$env:ASKYOURFOOTAGE_DATA_DIR = Join-Path $env:LOCALAPPDATA 'AskYourFootage-vulkan-cpu-smoke'
$env:VIDEO_AUDIO_DEVICE = 'cpu'
Start-Process -FilePath $app -ArgumentList '--vulkan-smoke', '--smoke-model', ('"' + $model + '"'), '--smoke-audio', ('"' + $wav + '"') -Wait
```

Record the GPU driver version, exact model and beam size, actual device, elapsed time, submitted speech seconds and inference seconds from both receipts. For an end-to-end comparison, use the same recording and track selection in independent scratch workspaces and record track windows/minute, total elapsed processing time, skipped/duplicate counts and manually checked transcript/word timing examples. No reindex of existing catalog recordings is necessary. Keep the GPU and CPU measurements separate.

`scripts/stage_ffmpeg.ps1` can also be run separately. The original FFmpeg license, README, archive checksum and corresponding-source reference are bundled. To use separately installed FFmpeg binaries for diagnostics, set `ASKYOURFOOTAGE_FFMPEG_DIR` to their containing folder. The normal developer GPU configuration remains available through `Setup.ps1 -Cuda`.

The application license choice remains pending. Review the included third-party notices and corresponding-source requirements before publishing the FFmpeg distribution. The portable build and installer are unsigned until a signing certificate is configured.

### Clean Windows VM acceptance checklist

1. Start a clean Windows 10/11 x64 VM without Python, Node, npm, Git or FFmpeg. Verify the release ZIP/installer SHA-256 against `SHA256SUMS.txt`.
2. Install as a regular user or extract the complete ZIP to a path containing spaces. Open `AskYourFootage.exe` and verify that the native window loads. On a VM without WebView2, verify the browser fallback and then install the Evergreen Runtime and relaunch.
3. Verify the first-run wizard, successful model download and progress, a deliberately interrupted download/retry, and reuse after restarting. In a fresh test data folder, try the offline model import with a verified local cache.
4. Import an authorized short local recording; verify visual and speech processing, local chat, playable citations and settings. Check that local-only operation works with the network disconnected. Do not enable cloud testing without explicit authorization.
5. Launch a second instance and confirm the message. Close the app and confirm its local HTTP service exits. Restart and check history, playback, model reuse and DPAPI-backed credentials with a synthetic test key.
6. Install an updated version or replace the extracted portable app folder. Confirm data and models are unchanged. Uninstall and verify `%LOCALAPPDATA%\AskYourFootage` remains. The `--headless-smoke` mode is also available with `ASKYOURFOOTAGE_DATA_DIR` set to a new absolute scratch folder; its exit code and `logs/headless-smoke.json` report local service checks.
7. For the CUDA ZIP, repeat transcription on a machine with only a compatible NVIDIA driver installed and confirm CUDA in processing details. Repeat on a Windows machine without NVIDIA hardware or set `CUDA_VISIBLE_DEVICES=-1` in the launch environment to exercise CPU fallback. The `--cuda-smoke --smoke-model <local-snapshot> --smoke-audio <test-wav>` mode writes an actual inference receipt to `logs/cuda-smoke.json` in the selected scratch data directory.

## Source development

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
