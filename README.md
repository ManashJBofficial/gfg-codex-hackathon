<p align="center"><img src="frontend/public/askyourfootage-mark.svg" width="88" height="88" alt="AskYourFootage logo"></p>

# AskYourFootage

**Ask your footage. Get timestamped answers with visual and spoken evidence - locally on Windows.**

AskYourFootage is a local-first video intelligence desktop app built for the **GFG x OpenAI Codex Build Challenge**. It turns long recordings into searchable visual notes and timestamped speech transcripts, then answers natural-language questions with evidence-linked citations that open the exact moment in the video.

https://github.com/user-attachments/assets/cf391e0e-c8e5-4ba0-832d-53e2c51c4029

<p align="center">
  <a href="https://drive.google.com/file/d/1qhQu_lakayiCsjD3m8ayD593lRBQd4Q8/view?usp=sharing">
    <strong>▶ Watch full quality on Google Drive</strong>
  </a>
</p>

[Submission & judging](#hackathon-submission-and-judging) | [Use cases](#use-cases) | [Origin & feasibility](#origin-and-feasibility) | [Download for Windows](#download-for-windows) | [Evaluator quick start](#evaluator-quick-start) | [Benchmarks and validation](#benchmarks-and-validation) | [How it works](#how-it-works) | [Developer quick start](#developer-quick-start) | [Documentation](#documentation)

---

## Hackathon submission and judging

### What is submitted

| Submission item | Where it is |
|---|---|
| **Public GitHub repo with commit history and `AGENTS.md`** | This repository, including its commit history and [`AGENTS.md`](AGENTS.md) engineering rules |
| **Codex Evidence Pack of stages and models used** | Submitted alongside the repo as `AskYourFootage-Codex-Evidence.zip`: two combined Codex session packs with chronological chats, action timelines, session/reasoning metadata, screenshots, artifacts, manifests, validation and source provenance |
| **Live URL or runnable release** | Runnable Windows release on [GitHub Releases](https://github.com/ManashJBofficial/gfg-codex-hackathon/releases): `AskYourFootage-Setup-0.1.1-cuda.exe` for NVIDIA GPUs and `AskYourFootage-Setup-0.1.1-vulkan.exe` for AMD Radeon/Vulkan GPUs. There is no hosted live web URL because AskYourFootage is a local-first desktop app that serves its UI on `127.0.0.1` only |

### How this project maps to the judging criteria

| Criterion | Weight | How AskYourFootage addresses it |
|---|---:|---|
| **Lifecycle Coverage and Depth** | 30 | Full journey from a real user problem to problem framing, manual feasibility tests, local R&D prototypes, production FastAPI/React/SQLite app, multi-video projects, conversations, MCP, GPU speech, performance tuning, MKV/HEVC preview, Windows packaging, release verification and evidence documentation |
| **Codex Capability Use and Fit** | 25 | Recorded Codex sessions cover code inspection, architecture and planning, implementation, shell/build execution, regression tests, browser and visual inspection, packaging, release checks and documentation. `AGENTS.md`, commit history and the Codex Evidence Pack preserve the working rules, stages, tool actions and recorded model/effort metadata |
| **Model and Reasoning-Effort Discipline** | 20 | Explicit reasoning-effort split in the Codex work (high for architecture/ambiguous feasibility, medium for focused implementation and validation), deterministic local retrieval before any LLM call, quantized local models, token/cost/latency budgets, publication/abstention gates, and cloud reasoning only as explicit opt-in. Evidence: 0 semantic claims auto-published from model output in the feasibility pilots, warm local retrieval in milliseconds, and a $0.06814 approved cloud pilot |
| **Working Result and Engineering Craft** | 15 | Runnable 0.1.1 CUDA and Vulkan Windows installers; 481 collected backend tests; headless smoke, real GPU/CPU/fallback transcription receipts; 1080p HEVC 10-bit HLS preview; DPAPI credentials, consent scopes and read-only MCP; checksums, manifests, release verification and documented limitations |
| **Problem Worth Solving and Originality** | 10 | Starts from a real 2-3 hour gaming-footage editing problem shared by me and my girlfriend; answers visual and spoken questions locally with timestamped, playable evidence instead of unverifiable summaries, and runs on both NVIDIA and AMD hardware |

## Origin and feasibility

### The real problem I started with

AskYourFootage started while my girlfriend and I were editing our gaming footage. Our recordings are typically **2-3 hours long**, and finding the funny moments, key plays, conversations, or clips worth keeping meant scrubbing through long timelines and rewatching large sections of video. Transcripts alone missed what was visible on screen, and generic highlight tools could not show me the exact source moment when I needed to verify a cut.

I started brainstorming around a few concrete questions:

- Can I ask my own footage where something happened instead of manually scrubbing?
- Can every answer show the exact timestamp, frame, and spoken quote so I can verify it?
- Can it understand **silent gameplay** visually, not only speech?
- Can it run locally on a gaming laptop without uploading private recordings?
- Can it work on both NVIDIA and AMD hardware?

That became AskYourFootage: a local-first, evidence-first video intelligence engine that turns long recordings into searchable visual observations and timestamped speech evidence, then lets the user ask questions and jump straight to the supporting footage.

### Feasibility tests I ran before building the full app

Before committing to the desktop application, I tested the core assumptions on real gameplay footage. The recorded feasibility hardware was an RTX 2050 Laptop GPU (4 GB VRAM), Ryzen 5 5500H (4 cores / 8 threads) and about 14 GB RAM; later I also tested the AMD target machine (Intel i5-12400F + Radeon RX 6600 8 GB).

| Feasibility question | Test I ran | Recorded result | Decision it led to |
|---|---|---|---|
| Can a real long gameplay recording be indexed locally? | 31:13, 1080p60 gameplay clip (2.57 GB, four 48 kHz audio tracks): probed streams, extracted frames and transcripts, indexed 1,874 visual samples, 7,496 audio windows, 280 speech segments and 3,075 timed words | Full local pipeline ran on consumer laptop hardware; initial full index 22:31.95, corrected to **3:53.32** (~8x realtime) after fixing source-clock audio resampling; SQLite index 7.47 MiB; later 67 min and 95 min recordings became searchable in 6:58 and 10:23 | Local-first indexing is practical on a gaming laptop; preserve source clock and checkpoints |
| Is GPU speech worth it? | Faster Whisper Small on a 120 s sample, CPU vs CUDA; full two-track CUDA transcription | CPU 26.79 s vs CUDA **4.24 s** inference (14 segments each, ~6.3x faster); full two-track CUDA 147.50 s, 305 segments, 3,142 words | Keep GPU speech with CPU fallback; later add Vulkan for AMD |
| How dense must visual sampling be? | 1 s vs 200 ms sampling on a short silent marker; CLIP visual scan and retrieval | 1 s sampling missed the marker; **200 ms** captured it and retrieved 3/3 synthetic events at budget 4; CPU visual scan 236.08 s for 1,874 samples; CLIP extraction 35.73 s + embedding 7.14 s for 60 frames | Use adaptive visual sampling and independent evidence channels, not 1 s-only sampling |
| Is retrieval fast enough to stay local? | SQLite FTS5 + MiniLM dense search over 280 speech segments; later three-recording dense warm search | Warm FTS5 p95 1.41 ms; MiniLM dense p95 14.58 ms; combined p95 14.69 ms (48 measurements); later dense warm p95 37.09 ms and cached lookup p95 0.98 ms with zero decoder/ASR work | Local deterministic retrieval comes before any LLM; no external vector database needed |
| Can small/local reasoning models be trusted to auto-publish facts? | Controlled 10-packet local-VLM trial; direction-check experiment on known frames; audit of 33 parsed model claims | Compact VLM did not beat quote/abstention; direction experiment made errors on known frames; 33 parsed claims produced **zero** publication-gated facts; some local model outputs made direction or outcome errors | Use models for drafting and assistance only; require evidence validation, citations and explicit abstention |
| Does cloud reasoning help enough to justify privacy/cost? | Approved cloud pilot: 118 HTTP-success calls, 6 comparable windows, synthetic protocol checks; no private data sent without consent | 6 time-coded candidates in **2.98 s** at concurrency 4 vs 9.01 s sequential; total ~$0.06814; one exact quote and **zero** semantic claims passed publication; a free-tier quota blocked the alternate provider comparison | Local-first default; cloud optional under explicit consent and budget, never as an authority |
| Will the target AMD PC be fast enough? | CPU-only run on my i5-12400F + Radeon RX 6600 PC, then built and tested the whisper.cpp Vulkan path | CPU-only estimate shown as ~7 hours for a 2-hour recording; after the Vulkan fix, RX 6600 reported `vulkan_probe: ok`, **Speech on Vulkan GPU** confirmed, and MKV/HEVC preview verified; elapsed-time benchmark not recorded | Ship separate CUDA (NVIDIA) and Vulkan (AMD) installers with CPU fallback |

These checks led to the architecture used in 0.1.1: source-clock evidence in SQLite, independent visual/speech retrieval, timestamped playback, explicit consent, evidence/abstention gates, and GPU speech for both NVIDIA and AMD.

## Why AskYourFootage

- **Search what was seen and what was said.** Ask about visual events, spoken topics, or both in one question.
- **Answers are tied to evidence.** Responses include timestamps, transcript excerpts, visual observations, and stored frame evidence that link back to the original recording.
- **Made for long local recordings.** Resumable 30-second speech windows, sampled visual indexing, multi-video projects, persistent conversations, and exact original-frame extraction.
- **Works across NVIDIA and AMD.** A CUDA installer for NVIDIA GPUs and a Vulkan installer for AMD Radeon GPUs (tested on RX 6600), with automatic CPU fallback in both.
- **Local-first by default.** SQLite workspace, local media, Windows DPAPI credential storage, opt-in cloud sharing, and a read-only MCP bridge. No footage, frames, or transcripts are sent to a cloud reasoning provider until the user explicitly configures and authorizes sharing.
- **Handles modern local media.** On-demand HLS preview for MKV/HEVC/10-bit recordings, generated by bundled FFmpeg without modifying the original file.

## Use cases

AskYourFootage is domain-independent and works with any local footage that has visual and/or spoken evidence:

1. **Gameplay recordings (2–3 hour sessions):** find funny moments, key plays, crafting lessons, or specific timestamps without scrubbing through long timelines.
2. **Podcasts and long conversations:** jump to exact topics, quotes, explanations, and recurring segments with timestamped transcript evidence.
3. **Interviews and roundtables:** locate opinions, stories, reactions, and specific remarks, with playable source intervals for verification.
4. **Tutorials, streams, and creator footage:** search on-screen steps, tools, objects, and highlight candidates, including silent B-roll through visual indexing.
5. **News, lectures, and recorded meetings:** search spoken topics and visible moments locally, with citations and optional read-only MCP access for agent workflows.

## At a glance

| Item | Details |
|---|---|
| Platform | Windows 10/11 x64 desktop app (WebView2; browser fallback if unavailable) |
| Primary interfaces | Native desktop window, local web UI, REST/OpenAPI docs, read-only MCP bridge |
| Local storage | `%LOCALAPPDATA%\AskYourFootage` for workspaces, models, settings, logs, credentials, preview cache |
| Speech engines | Faster Whisper Large-v3-Turbo via CUDA (NVIDIA) or CPU; whisper.cpp Large-v3-Turbo Q5 via Vulkan (AMD/Intel/NVIDIA) or CPU |
| Visual / semantic models | CLIP ViT-B/32 and MiniLM, downloaded on first run (not bundled) |
| Privacy default | Local-only; optional cloud provider requires explicit configuration and per-workspace/source consent |
| Source stack | Python 3.14, FastAPI, SQLite, React/Vite, FFmpeg, PyInstaller, Inno Setup, whisper.cpp for Vulkan |

## Download for Windows

Get the latest installer from **[GitHub Releases](https://github.com/ManashJBofficial/gfg-codex-hackathon/releases)**.

| GPU | Installer asset | Speech engine on first run |
|---|---|---|
| NVIDIA GeForce GTX/RTX | `AskYourFootage-Setup-0.1.1-cuda.exe` (~609 MB) | Faster Whisper Large-v3-Turbo using bundled CUDA 12 cuBLAS/cuBLASLt (requires current NVIDIA driver) |
| AMD Radeon (also Vulkan-capable Intel/NVIDIA) | `AskYourFootage-Setup-0.1.1-vulkan.exe` (~166 MB) | whisper.cpp v1.9.5 with GGML Large-v3-Turbo Q5 (`ggml-large-v3-turbo-q5_0.bin`, 574 MB) |

**There is no separate CPU installer in 0.1.1.** Both installers fall back to CPU automatically when the GPU is unavailable, initialization fails, or free VRAM is insufficient. The Vulkan build can also fall back to an installed Faster Whisper CPU model if the GGML model is missing. The GPU installer you choose determines which engine and model are recommended in the Setup wizard.

> **Evaluator note:** release installers are currently unsigned, so Windows SmartScreen may show a prompt. Confirm you downloaded from the official Releases page and choose **More info -> Run anyway**. Installers are per-user and do not require administrator setup.

What happens on first launch:

1. **Setup wizard** checks the machine and shows the detected GPU, speech engine, and recommended model. It downloads only the required model set with live byte progress, or you can point to an existing model folder for offline import.
   - Required visual/semantic models: CLIP + MiniLM (~0.7 GB).
   - CUDA build adds Faster Whisper Large-v3-Turbo (~1.6 GB).
   - Vulkan build adds the GGML Turbo Q5 model (~574 MB).
2. **Models are verified and cached** under `%LOCALAPPDATA%\AskYourFootage\models` and persist across app updates. Local indexing and search run offline once the models are present.
3. **Import a recording**, let processing finish, then open **Library** and start asking questions.

The installer bundles Python, the production web interface, FFmpeg/FFprobe, and the speech runtime. The destination PC needs no Python, Node.js, FFmpeg, Git, or CUDA Toolkit.

## Evaluator quick start

Recommended evaluation time: **10-15 minutes**.

1. **Install and launch.** Download the installer for your GPU from Releases and open AskYourFootage.
2. **Complete the Setup wizard.** Confirm the **System Check** shows your GPU and the correct speech engine (`CUDA` or `Vulkan`) with the recommended model. Download the models or use an existing verified model folder. Progress shows exported bytes while downloading.
3. **Create a project and import an authorized local recording.** Use any local video you have permission to test (MP4, MKV, MOV, etc.). Open **Recording Status** to watch stages, device details, and progress.
4. **Ask questions from Library / New chat.** In local-only mode, ask grounded questions that return timestamped passages/evidence cards, for example:
   - "What do they teach about wood and crafting?"
   - "What do they say about trees, leaves, and saplings?"
   - "What’s the difference between the four inventory boxes and the crafting table?"
   If you connect an optional provider and choose **Hybrid reasoning**, you can also try visual timestamp and summary questions such as "What is visible in the field at 0:45? Use visual evidence only." and "Summarize the part you are asking about."
5. **Check the evidence loop.** Open an answer's citation or evidence card, play the linked segment, and seek to another moment. For MKV/HEVC/10-bit files, confirm preview switches to the generated HLS playback automatically.
6. **Check local-first behavior.** Without configuring a cloud provider, confirm indexing and local-search questions complete locally. Optional: open **Settings** to connect a provider or manage explicit consent controls.
7. **Optional: verify CPU fallback.** Launch with `VIDEO_AUDIO_DEVICE=cpu` (or let the GPU be unavailable) and confirm processing still completes; Technical details shows the actual device and fallback reason.
8. **Optional: inspect MCP.** The packaged `AskYourFootage-MCP.exe` exposes five read-only tools: `list_projects`, `list_videos`, `search_moments`, `get_evidence`, `get_context`.

### What works

- Local ingestion of recordings with resumable visual indexing and speech transcription.
- Semantic speech search over timestamped transcripts and natural-language visual search over sampled observations.
- Multi-video projects with source-scoped retrieval and persistent conversations.
- Timestamp-linked answers with evidence images and exact original-frame extraction.
- Evidence-linked summaries, Discover/Shorts suggestions, and editorial recommendations for speech-rich recordings.
- CUDA and Vulkan GPU speech with explicit device/engine reporting and automatic CPU fallback.
- MKV/HEVC/10-bit preview via on-demand HLS segments; originals are never modified.
- Read-only MCP tools for agent access with grant checks and source fingerprint validation.
- Explicit, revocable cloud-sharing consent; local-only default.

## Benchmarks and validation

These are **measured engineering and acceptance results** recorded for this project. They are not independent intelligence-accuracy claims; timings vary with CPU/GPU, driver, codec, model load state, and recording content.

| Measurement | Setup | Result |
|---|---|---|
| Packaged CUDA speech smoke (0.1.1) | NVIDIA RTX 2050 4 GB laptop, Faster Whisper Large-v3-Turbo, 6.8 s synthetic speech | **1.18 s inference** after 7.67 s one-time model load (~5.8x realtime excluding load); forced CPU fallback: **18.43 s inference** after 14.17 s load |
| Packaged Vulkan speech smoke (0.1.1) | RTX 2050 build laptop (not AMD), whisper.cpp v1.9.5 + GGML Large-v3-Turbo Q5, 6.8 s synthetic speech | **19.69 s inference** after 1.97 s load; forced CPU: **61.87 s** after 1.18 s load; missing GGML model: 19.34 s Faster Whisper CPU fallback |
| Bounded 90 s pipeline acceptance (earlier migration benchmark) | CPU vs CUDA on the build laptop; 90 s Minecraft HEVC visual excerpt and 90 s Roundtable AV1 speech excerpt | Visual ready: **21.91 s GPU vs 46.83 s CPU** (168 NVDEC frames vs CPU); speech ready: **34.79 s GPU vs 60.4 s CPU**; peak VRAM ~689 MiB |
| AMD Radeon RX 6600 manual validation | My PC (Intel i5-12400F + Radeon RX 6600), driver 32.0.21045.5002 | Vulkan probe returned `ok`; **Speech on Vulkan GPU** confirmed; MKV/HEVC 10-bit preview path verified after the HLS preview fix. **No elapsed-time benchmark was recorded on this PC**, so no AMD speed claim is made. |
| Automated coverage | `tests/` and `frontend/` | 481 backend test cases are currently collected in `tests/`; the full backend suite passed earlier in the 0.1.1 validation cycle, and 51 focused speech/model/GPU/preview tests plus the Vite production build passed after the final onboarding/download changes |

### Packaged release checks (0.1.1)

- **CUDA installer/bundle:** 723 bundled files (1.33 GB), headless smoke passed and bundle files were unchanged during smoke; real CUDA, CPU fallback, FFmpeg decode, DPAPI, VAD, packaged frontend/API, and MCP contract checks passed. Real frozen CTranslate2 inference returned the expected transcript on CUDA and CPU.
- **Vulkan installer/bundle:** 729 bundled files (~608 MB), headless smoke passed and bundle files were unchanged during smoke; packaged Vulkan inference, forced CPU, missing-GGML fallback, and no-CUDA-library bundle inventory passed. My RX 6600 test confirmed `vulkan_probe: ok`, `speech.selected: vulkan`, and **Speech on Vulkan GPU**.
- **Preview validation:** an automated Edge/Playwright test against a 1080p HEVC 10-bit MKV confirmed 1280x720 H.264 playback with non-black frames and working seek.
- **Browser acceptance (earlier validation):** library/project/source selection, indexed queries, timestamp citations, evidence images, media playback and seek, multi-video scope, conversation creation/follow-up, reload recovery, processing status, insufficient-evidence handling, static assets, and same-origin API targeting passed with zero failures.

### Honest scope

- Complex action sequences, subtle scene semantics, humor/sarcasm, and setup/payoff are not exhaustively understood.
- Shorts/editorial suggestions are AI-assisted recommendations, not guarantees of virality or correctness.
- No independent 90% intelligence accuracy claim is made.
- Clean-machine Windows VM installation and code-signing remain release-checklist items.
- See [Limitations](docs/LIMITATIONS.md) for the full list.

## How it works

AskYourFootage is deliberately one local FastAPI process, one React/Vite frontend build, one SQLite database per library/workspace, and one read-only MCP bridge - not a microservice system.

```text
Desktop UI (WebView2) / local web UI / read-only MCP bridge
                         |
                 127.0.0.1 only
                         |
             FastAPI backend (backend.app:app)
             |          |            |           |
        SQLite      FFmpeg/FFprobe  Vision      Speech
        workspace   + HLS preview   CLIP +      Faster Whisper (CUDA/CPU)
        + evidence                  MiniLM      or whisper.cpp (Vulkan/CPU)
        BLOBs
             |
        Optional cloud reasoning (explicit user consent + provider key)
```

Key design points:

- **Desktop packaging:** PyInstaller onedir bundle + Inno Setup per-user installer; the desktop shell starts FastAPI on a free `127.0.0.1` port and stops it when the window closes.
- **Local-first storage:** workspaces, evidence JPEG BLOBs, transcripts, observations, conversations, consent records, provider accounting, preview cache, and models stay local; recording originals are never copied by the app.
- **Resumable indexing:** speech processing counts 30-second per-track windows and checkpoints completed work with actual backend/device/model provenance. GPU failures retry cleanly without corrupting completed windows.
- **GPU speech paths:**
  - **CUDA build:** Faster Whisper Large-v3-Turbo with CTranslate2 and bundled cuBLAS/cuBLASLt DLLs; admits CUDA when enough free VRAM is available.
  - **Vulkan build:** persistent loopback-only whisper.cpp worker using the Vulkan backend; loads the GGML model once per job, confirms GPU initialization, streams 30-second windows, and tears down cleanly.
  - **CPU fallback:** both builds record the actual device and fallback reason in processing details and speech checkpoints.
- **MKV/HEVC/10-bit preview:** compatible MP4/WebM play directly; other recordings are transcoded on demand into four-second H.264/AAC HLS segments by bundled FFmpeg and cached under user data. The original file is untouched.
- **Security and consent:** loopback binding, localhost host/origin checks, DPAPI-encrypted provider credentials, per-workspace/source consent scopes, and separate read-only MCP recipient grants.
- **MCP tools:** `list_projects`, `list_videos`, `search_moments`, `get_evidence`, `get_context`; agent reads re-check project membership and source fingerprints before releasing data.

## Supported inputs and models

- **Recordings:** local video files supported by FFmpeg/FFprobe, including MP4, MKV, MOV, and HEVC/10-bit recordings; multi-track audio is handled as separate 30-second track windows.
- **Optional cloud reasoning:** configure a provider in Settings. The app supports any OpenAI-compatible HTTPS endpoint; API keys are stored in Windows secure storage and cloud sharing requires explicit consent.
- **Models (not committed to Git):**
  - CLIP ViT-B/32 and MiniLM ONNX models (~0.7 GB required).
  - Speech model: CUDA Faster Whisper Large-v3-Turbo (~1.6 GB), Vulkan GGML Large-v3-Turbo Q5 (574 MB), or Faster Whisper Small as an explicit lightweight CPU option.
- **CPU controls:** source/CPU speech uses up to 8 threads by default (half of logical cores, minimum 1). Override with `VIDEO_SPEECH_CPU_THREADS`; optional `VIDEO_SPEECH_CPU_BEAM_SIZE=1` enables a faster opt-in CPU profile with possible accuracy loss (default beam remains 5).
- **Hardware requirements:** Windows 10/11 x64; WebView2 runtime (or browser fallback); current NVIDIA driver for CUDA or current Vulkan-capable GPU driver for the Vulkan build; optional NVIDIA GPU with at least 2,304 MiB free VRAM for CUDA speech admission.

## Developer quick start

**Windows 10/11 only.**

For source development, clone the repository and run:

```powershell
git clone https://github.com/ManashJBofficial/gfg-codex-hackathon.git askyourfootage
cd askyourfootage
.\start.cmd
```

`start.cmd` checks Python 3.14, Node.js 20.19+/22.12+, and FFmpeg; it asks before installing missing tools with winget, prepares the environment only when needed, starts the backend and frontend, and opens [http://127.0.0.1:4280](http://127.0.0.1:4280).

Manual setup:

```powershell
.\Setup.ps1
.\Start.ps1
```

`Setup.ps1` creates `.venv`, installs Python/frontend dependencies, checks FFmpeg, and builds the frontend. Use `-Cuda` for optional NVIDIA libraries, `-SkipMcp` or `-SkipFrontend` when needed, or `-DownloadModels` to fetch CLIP/MiniLM and Faster Whisper Large-v3-Turbo into `models/`. `Start.ps1` runs the backend on port 4281 and Vite on port 4280. See [Setup](docs/SETUP.md) for full developer and release instructions.

### Windows release builds

```powershell
# NVIDIA CUDA release: installer + portable ZIP under runtime/packaging/releases/
.\scripts\build_windows.ps1 -Cuda

# AMD/Intel/NVIDIA Vulkan release: installer + portable ZIP under runtime/packaging/releases/
.\scripts\build_windows.ps1 -Vulkan

# Base CPU developer package (not part of the 0.1.1 public release assets)
.\scripts\build_windows.ps1
```

The CUDA build needs Python 3.14 and Inno Setup for the installer; the Vulkan build additionally needs Visual Studio 2022 C++ Build Tools, CMake, and a Vulkan SDK. Each build gets its own release folder with `SHA256SUMS.txt`, `build-verification.json`, and `RELEASE_NOTES.md`. Portable ZIPs produced by the build are for local/offline use; the public GitHub release assets are the two `.exe` installers.

### Tests

```powershell
$env:PYTHONPATH = (Resolve-Path .\tests).Path
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The backend suite is self-contained for core regression coverage and generates synthetic media with FFmpeg. Private acceptance fixtures are not published. See [Testing](docs/TESTING.md) for focused runs, browser acceptance, packaging smoke checks, and release verification.

## Repository layout

```text
backend/             FastAPI app, flat domain modules, SQLite/retrieval/evidence logic
backend/primitives/  Vendored media, clock, speech, store, hardware and retrieval primitives
frontend/            React/Vite Studio UI; builds to frontend/dist
packaging/           Desktop shell, PyInstaller spec, Inno Setup script, release verification
scripts/             Setup, startup, build, model download, packaging, acceptance and benchmark tools
tests/               Regression tests and synthetic fixtures
docs/                Architecture, setup, testing, API, MCP, frontend contract, limitations, benchmarks
runtime/             Ignored local state: workspaces, cache, logs, releases, validation receipts
models/              Ignored local model caches; checksums tracked
media/               Ignored local recordings (not required by the repository)
```

The backend entry point is **`backend.app:app`**. The read-only MCP bridge is **`backend/mcp_server.py`** with **`scripts/mcp_stdio.py`** as the stdio entry point. Keep the flat backend package layout.

## Configuration

Most users need no configuration: choose models in the Setup wizard and optionally configure a cloud provider in Settings. `VIDEO_*` environment variables are optional advanced overrides for paths and runtime behavior; see [.env.example](.env.example) for all names and defaults. The backend does not load `.env` automatically.

Useful overrides for evaluation:

| Variable | Values / default |
|---|---|
| `ASKYOURFOOTAGE_DATA_DIR` | Absolute scratch data folder for isolated test runs |
| `VIDEO_AUDIO_DEVICE` | `auto`, `cpu`, `cuda`, `vulkan` |
| `VIDEO_SPEECH_BACKEND` | `auto`, `faster_whisper`, `whisper_cpp` |
| `VIDEO_SPEECH_CPU_THREADS` | Positive integer; default half logical cores, capped at 8, minimum 1 |
| `VIDEO_SPEECH_CPU_BEAM_SIZE` | 1-5; default 5 |

## Documentation

- [Setup and Windows release guide](docs/SETUP.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Database architecture](docs/DATABASE_ARCHITECTURE.md)
- [Testing](docs/TESTING.md)
- [API reference](docs/api/BACKEND_API.md) and [OpenAPI](docs/api/openapi.json)
- [Frontend product contract](docs/FRONTEND_PRODUCT_CONTRACT.md)
- [MCP integration](docs/MCP.md)
- [Known limitations](docs/LIMITATIONS.md)

## Repository status and license

This repository is the **hackathon evaluation snapshot** prepared for judging. It is not intended to be the permanent open-source home; a separate open-source repository and license choice will be handled after the hackathon.

Version **0.1.1** provides Windows x64 CUDA and Vulkan desktop installers with bundled Python, frontend, FFmpeg, and GPU speech runtimes. Model weights are downloaded separately on first run. No open-source license is granted by this hackathon snapshot; model weights, FFmpeg, whisper.cpp, and other third-party components retain their own terms and notices.
