"""Download the public model caches into the repository models directory.

This is an explicit, opt-in setup helper. It never downloads during normal
startup and never writes to an existing external Hugging Face cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CLIP_REPOS = (
    "Qdrant/clip-ViT-B-32-vision",
    "Qdrant/clip-ViT-B-32-text",
    "Qdrant/all-MiniLM-L6-v2-onnx",
)


def download_clip(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for repo in CLIP_REPOS:
        print(f"Downloading {repo} -> {target}")
        snapshot_download(repo_id=repo, cache_dir=str(target))


def download_whisper(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Systran/faster-whisper-small -> {target}")
    snapshot_download(
        repo_id="Systran/faster-whisper-small",
        local_dir=str(target),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="Download CLIP vision/text and MiniLM caches.")
    parser.add_argument("--whisper", action="store_true", help="Download Faster Whisper Small.")
    parser.add_argument("--all", action="store_true", help="Download both model groups.")
    args = parser.parse_args()
    if not (args.clip or args.whisper or args.all):
        parser.error("Choose --clip, --whisper or --all.")
    if args.clip or args.all:
        download_clip(ROOT / "models" / "clip")
    if args.whisper or args.all:
        download_whisper(ROOT / "models" / "whisper")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
