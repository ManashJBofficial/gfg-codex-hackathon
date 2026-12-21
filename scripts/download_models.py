"""Download public model caches into the repository models directory."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from uuid import uuid4

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import speech_models

CLIP_MODELS = (
    ("Qdrant/clip-ViT-B-32-vision", "e0c24ed0fa57fa3e4f97f30de74c51d944036ace"),
    ("Qdrant/clip-ViT-B-32-text", "48ca1db27cb4063eb311ec2aa7f087a808112876"),
    ("Qdrant/all-MiniLM-L6-v2-onnx", "d13954661f83248295ba75c1ed411eef3b7b936e"),
)
CLIP_REPOS = tuple(repo for repo, _ in CLIP_MODELS)


def download_clip(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for repo, revision in CLIP_MODELS:
        print(f"Downloading {repo}@{revision} -> {target}")
        snapshot_download(repo_id=repo, revision=revision, cache_dir=str(target))


def download_whisper(target: Path) -> None:
    spec = speech_models.CATALOG["large-v3-turbo"]
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec['repo']}@{spec['revision']} -> {target}")
    snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(target))


def download_whisper_small(target: Path) -> None:
    spec = speech_models.CATALOG["small"]
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec['repo']}@{spec['revision']} -> {target}")
    snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(target))


def download_whisper_vulkan(target: Path) -> None:
    from filelock import FileLock

    spec = speech_models.CATALOG[speech_models.VULKAN_MODEL]
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name("." + target.name + ".partial")
    with FileLock(str(target.parent / ("." + target.name + ".lock"))):
        if speech_models.verified(target, spec):
            return
        if target.is_symlink() or target.is_junction() or staging.is_symlink() or staging.is_junction():
            raise ValueError("Cannot download into a linked model directory.")
        snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(staging),
                          allow_patterns=list(spec["files"]))
        if not speech_models.verified(staging, spec):
            raise ValueError("The GGML model failed size or SHA-256 verification.")
        backup = None
        if target.exists():
            backup = target.with_name(".previous-" + target.name + "-" + uuid4().hex)
            target.rename(backup)
        try:
            staging.rename(target)
        except OSError:
            if backup is not None:
                backup.rename(target)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="Download CLIP vision/text and MiniLM caches.")
    parser.add_argument("--whisper", action="store_true", help="Download Faster Whisper Large-v3-Turbo.")
    parser.add_argument("--whisper-small", action="store_true", help="Download Faster Whisper Small (legacy layout).")
    parser.add_argument("--whisper-vulkan", action="store_true", help="Download the verified GGML Turbo Q5 model.")
    parser.add_argument("--all", action="store_true", help="Download CLIP, MiniLM and Faster Whisper Large-v3-Turbo.")
    args = parser.parse_args()
    if not (args.clip or args.whisper or args.whisper_small or args.whisper_vulkan or args.all):
        parser.error("Choose --clip, --whisper, --whisper-small, --whisper-vulkan or --all.")
    if args.clip or args.all:
        download_clip(ROOT / "models" / "clip")
    if args.whisper or args.all:
        download_whisper(ROOT / "models" / "whisper" / "large-v3-turbo")
    if args.whisper_small:
        download_whisper_small(ROOT / "models" / "whisper")
    if args.whisper_vulkan:
        download_whisper_vulkan(ROOT / "models" / "whisper" / speech_models.VULKAN_MODEL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
