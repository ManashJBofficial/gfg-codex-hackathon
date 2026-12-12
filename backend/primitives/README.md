# Backend primitives

This directory contains the production subset of the earlier `test2/src`
research prototype. The files are copied, not linked, and no production import
reads from the original experimental workspace.

| File | Role |
|---|---|
| `media.py` | FFprobe metadata, SHA-256 asset identity, PCM/frame windows |
| `clock_audio.py` | Source-clock audio decoding and timed windows |
| `clock_video.py` | Source-clock video decode and luma features |
| `hardware_video.py` | Optional NVDEC/NUT sparse sampler |
| `store.py` | Prototype transactional evidence store and lexical search |
| `speech.py` | Faster Whisper wrapper and model revision hashing |
| `retrieval.py` | MiniLM ONNX encoder and prototype retrieval |
| `pipeline.py` | Bounded prefetched indexing pipeline |

The `src` package name is preserved because production modules import
`src.clock_video`, `src.media`, `src.speech`, `src.retrieval`, `src.store`,
`src.pipeline` and `src.hardware_video`. `backend.config.load_research()` adds
this directory to `sys.path` by default and verifies that the imported `src`
package actually originates here.

Safety changes made for relocation:

- `store.connect()` still refuses paths outside the configured runtime root; the
  root is now `VIDEO_DATA_DIR`/`runtime` instead of the old `test2` tree.
- `hardware_video.py` writes temporary NUT diagnostics under
  `runtime/cache/primitives` or `VIDEO_PRIMITIVES_TEMP`.

These are production primitives only. Do not merge the rest of the research
prototype into this repository without a new dependency and provenance review.
