<p align="center"><img src="frontend/public/askyourfootage-mark.svg" width="88" height="88" alt="AskYourFootage logo"></p>

# AskYourFootage

AskYourFootage is a local-first video intelligence app for Windows 10/11. It
indexes long recordings into timestamped visual notes and speech transcripts,
then answers questions with evidence-linked citations.

## Download for Windows

On Windows 10/11 x64, choose an available desktop release from [GitHub Releases](https://github.com/ManashJBofficial/gfg-codex-hackathon/releases).

- **Installer:** run `AskYourFootage-Setup-<version>.exe`, then open AskYourFootage from the Start menu or desktop shortcut.
- **Portable ZIP:** extract `AskYourFootage-<version>-win64-portable.zip` to a folder and double-click `AskYourFootage.exe` inside it. Keep the full extracted folder together.
- **Optional NVIDIA CUDA release:** run `AskYourFootage-Setup-<version>-cuda.exe` or extract `AskYourFootage-<version>-win64-cuda-portable.zip` for GPU-accelerated Faster Whisper transcription. The bundled CUDA 12 cuBLAS and cuBLASLt DLLs were verified with CTranslate2 4.9.2 and Large-v3-Turbo on an RTX 2050. Use a current compatible NVIDIA Windows driver (CUDA 12.9 Update 1 recommends 576.57 or newer). The app automatically falls back to CPU when CUDA is unavailable, initialization fails or free GPU memory is insufficient.
- **Experimental Vulkan release:** build or obtain `AskYourFootage-Setup-<version>-vulkan.exe` or `AskYourFootage-<version>-win64-vulkan-portable.zip` for local whisper.cpp speech on a Vulkan-capable AMD, Intel or NVIDIA GPU. Install a current GPU driver. The first-run recommendation is the separate 574 MB GGML Large-v3-Turbo Q5 model. The CPU path is available if Vulkan cannot initialize. The RX 6600 has not yet been benchmarked.

The universal CPU ZIP is approximately 230 MB. The optional CUDA ZIP is approximately 780 MB (1.33 GB extracted). Transcription and retrieval models are separate downloads for both packages.

The desktop release includes Python, the production web interface and FFmpeg. It opens a native WebView2 window. If WebView2 is unavailable, it opens the local app in your browser and displays instructions for closing it. No developer tools are required on the destination computer.

On first launch, the setup wizard offers the required CLIP/MiniLM models (~0.7 GB) and recommended Faster Whisper Large-v3-Turbo (~1.6 GB). Downloads require an internet connection. Choose **Use an existing model folder** to copy verified local snapshots without downloading. After setup, local ingestion and search can operate offline. Cloud reasoning requires explicit consent and a provider configuration.

The desktop app keeps its catalog, settings, credentials, logs and models in `%LOCALAPPDATA%\AskYourFootage`. Recording originals stay at their selected paths. Updating the app or uninstalling its executable preserves this data. Portable releases use the same per-user data folder, so replacing an extracted app folder preserves models and history.

Developers can build the CPU release with `.\scripts\build_windows.ps1`, the CUDA release with `.\scripts\build_windows.ps1 -Cuda`, or the Vulkan release with `.\scripts\build_windows.ps1 -Vulkan` (requires CMake, C++ Build Tools and the Vulkan SDK on the build machine). Each build creates its own release folder and installer when Inno Setup is available. See [Windows build and clean-VM testing](docs/SETUP.md#windows-desktop-release).

CPU speech uses up to eight threads by default (half of the available logical cores, with a minimum of one), with `VIDEO_SPEECH_CPU_THREADS` as an override. The default beam size remains five with word timestamps and the separate Silero speech detection. Set `VIDEO_SPEECH_CPU_BEAM_SIZE=1` before launching to try a faster CPU decoding profile, which can affect accuracy. Faster Whisper Small remains an explicit lightweight model choice.

## Developer quick start (Windows 10/11)

**Windows 10/11 only.**

```powershell
git clone https://github.com/ManashJBofficial/gfg-codex-hackathon.git askyourfootage
cd askyourfootage
.\start.cmd
```

You can also double-click `start.cmd` in File Explorer. `start.cmd` checks Python 3.14, Node.js 20.19+/22.12+ and FFmpeg. If something is missing, it asks before installing it with winget. It prepares the app only when needed, starts the backend and frontend, and opens [http://127.0.0.1:4280](http://127.0.0.1:4280).

The setup wizard covers:
- Required models: CLIP and MiniLM for local indexing (about 0.7 GB).
- Speech transcription: Faster Whisper Large-v3-Turbo, recommended (about 1.6 GB), or Faster Whisper Small as the lightweight option.
- Optional AI provider: DeepSeek or any OpenAI-compatible API. Enter keys in the app; they are stored in Windows secure storage. Stay local if you prefer.

No `.env` file is needed.

### Requirements

- Windows 10/11 only.
- Python 3.14, Node.js 20.19+/22.12+ and FFmpeg. `start.cmd` can install them.
- About 3 GB free disk space for models.
- Optional NVIDIA GPU, detected automatically by `start.cmd`.

Local models: CLIP ViT-B/32 vision and text, MiniLM, and Faster Whisper Large-v3-Turbo (recommended) or Faster Whisper Small (optional lightweight). Model weights are not committed.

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

## Manual setup (advanced)

```powershell
Set-Location <path-to-askyourfootage>
.\Setup.ps1
.\Start.ps1
```

`Setup.ps1` creates an isolated `.venv`, installs Python and frontend dependencies, checks FFmpeg, and builds the frontend. Use `.\Setup.ps1 -Cuda` for optional NVIDIA libraries, `-SkipMcp` or `-SkipFrontend` when needed. Use `.\Setup.ps1 -DownloadModels` to download CLIP/MiniLM and Faster Whisper Large-v3-Turbo into `models/`.

`.\Start.ps1` runs the backend on port 4281 and the frontend on port 4280. Open <http://127.0.0.1:4280>. The backend owns `runtime/workspaces/library.sqlite3`. See the [setup guide](docs/SETUP.md) for separate launchers and catalog import.

## Repository layout

```text
backend/            FastAPI application and flat domain modules
backend/primitives/ Vendored media, clock, speech, store and retrieval primitives
frontend/           React/Vite development frontend; builds to frontend/dist
tests/              Regression tests and synthetic fixtures
scripts/            Setup, startup, operations, acceptance and benchmark tools
packaging/          Windows desktop entry point, build specification and installer
docs/               Architecture, setup, API, testing, MCP, limitations
runtime/            Ignored local state: workspaces, grants, cache, logs, acceptance
models/             Ignored local model caches; checksums are tracked
media/              Ignored local recordings (not required by the repository)
```

The backend entry point remains **`backend.app:app`**. The read-only MCP bridge
remains **`backend/mcp_server.py`**, with `scripts/mcp_stdio.py` as its stdio
entry point. The backend stays flat: this is intentional.

## Configuration

Configure providers in Settings. Choose DeepSeek, or enter the HTTPS endpoint, model and API key for an OpenAI-compatible provider. API keys are stored in Windows secure storage.

`VIDEO_*` environment variables are optional advanced overrides for paths and runtime behavior. See [.env.example](.env.example) for all names and defaults. The backend does not load `.env` automatically.

Some internal identifiers keep historical names for compatibility.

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
