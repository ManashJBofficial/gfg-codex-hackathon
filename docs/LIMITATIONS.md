# Known limitations

These limitations are inherited from the application and migration; they are not
claims of migration regressions.

## Platform

- Windows 10/11 x64 is the only validated platform. The code uses `msvcrt`
  workspace locks, Windows path rules and PowerShell OCR helpers.
- Python 3.14 is the validated runtime. Other Python versions may work but are
  not part of the acceptance record.
- Source/development runs require FFmpeg/FFprobe on `PATH`; the Windows desktop release bundles FFmpeg 9.1 and its notices.

## Models and hardware

- CLIP/MiniLM ONNX weights and Faster Whisper weights are not committed. A fresh
  install needs the documented model download or an existing cache.
- The installed ONNX Runtime is CPU-only. CLIP GPU execution requires a reviewed
  `onnxruntime-gpu` replacement; do not install both CPU and GPU wheels.
- NVIDIA NVDEC and CUDA Whisper are optional. The acceptance run verified both:
  the HEVC visual sample used 168 NVDEC frames and CUDA Whisper, and peak VRAM
  stayed below 700 MiB. This requires the optional `requirements-gpu.txt`
  packages and a working CUDA runtime. CPU operation remains fully supported.
- Faster Whisper for the migrated catalogs intentionally remains at the approved
  external snapshot path. Moving or recopying it can change `audio_version` and
  re-key semantic context.

## Catalogs and media

- The copied catalogs reference original recordings at absolute paths. The
  originals remain read-only and were not relocated. If those files disappear,
  playback and original-frame evidence cannot resolve.
- The Roundtable source is outside the repository (`D:\downloads`). It is a
  private external dependency.
- Day 7 and Day 8 were indexed with different visual sampling settings in the
  original workspace. The copied catalogs preserve those stored identities. Do
  not re-register or resume them merely to normalize the sampling.
- Stored `context_version` values cannot be reconstructed exactly from the
  database alone. A future context/semantic pass may re-key observations; test
  on a disposable copy before allowing that on a canonical catalog.
- Native file selection requires an interactive Windows desktop and a matching
  browser origin. The advanced path route remains available when a dialog
  cannot open. Very long paths also depend on Windows and FFprobe support.
- Changed content at a registered path stays separate from historical data.
  Restore or relocate the original for playback, or import the new file under
  a distinct path.

## Intelligence quality

- Complex action sequences, subtle scene semantics, humor/sarcasm and
  setup/payoff are not exhaustively understood.
- Shorts/editorial suggestions are AI-assisted recommendations, not guarantees
  of virality or correctness.
- Long-form episode planning is experimental and is not advertised as reliable.
- The historical exposed development evaluation did not establish an
  independent 90% intelligence accuracy. No such claim is made here.
- Exact answer wording is model-dependent; structural evidence and timestamps
  are the reliable contract.

## Operations

- One backend process per SQLite workspace. The runtime lease rejects a second
  writer.
- The production workspace supports transcript paging and text search. The
  transcript endpoint has no time-window filter, so a seek outside the loaded
  page does not jump the transcript list to the matching entry.
- Recording playback depends on the browser's codec support and access to the
  original file. Processing shows visual coverage and active stages.
- No Windows service, container or automatic supervision is provided.
- Cloud access requires the user's own key, explicit opt-in and consent. No key
  or consent is included.
- Revocation blocks future provider admissions. A request admitted before
  revocation may finish, and revocation cannot withdraw data already sent.
- Provider credentials entered in Settings use Windows DPAPI encryption;
  environment-configured credentials remain supported. A global processing
  queue is deferred.
- License selection for the project source is pending user approval. Model and
  third-party licenses require separate review before redistribution.
