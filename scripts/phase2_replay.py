"""Validate or replay a private captured verifier request using the configured provider."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from backend.config import DATA_ROOT, ROOT, Settings
from backend.reasoner import Reasoner
from backend.store import Store

DATA = DATA_ROOT / "phase2"


def prepare(path):
    path = path.resolve(strict=True)
    if not path.is_relative_to(DATA) or path.name != "packet.json":
        raise ValueError("Use an exact captured packet manifest inside runtime//phase2.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["kind"] not in {
        "baseline-verification", "baseline-corroboration", "state-verification",
        "state-corroboration", "transition-proposal", "transition-corroboration"
    }:
        raise ValueError("Only captured verification calls can be replayed.")
    images = {}
    for evidence in manifest["images"]:
        target = (path.parent / evidence["file"]).resolve(strict=True)
        if target.parent != path.parent:
            raise ValueError("Captured images must be next to the manifest.")
        jpeg = target.read_bytes()
        if sha256(jpeg).hexdigest() != evidence["jpeg_sha256"]:
            raise ValueError("Captured evidence bytes changed.")
        images[evidence["file"]] = "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")
    payload = manifest["request"]
    seen = []
    transcripts = False
    for message in payload["messages"]:
        if not isinstance(message["content"], list):
            continue
        for index, part in enumerate(message["content"]):
            if part["type"] == "text":
                _, sep, speech = part["text"].partition("Speech excerpts:")
                transcripts |= bool(sep and speech.strip() != "[]")
                continue
            if part["type"] != "image_ref" or part["file"] not in images:
                raise ValueError("A packet contains an undeclared image.")
            seen.append(part["file"])
            message["content"][index] = {"type": "image_url", "image_url": {"url": images[part["file"]]}}
    if seen != list(images) or not images:
        raise ValueError("The ordered evidence does not match the capture manifest.")
    return manifest, payload, {"context", "frames", *(("transcripts",) if transcripts else ())}


def main(args):
    manifest, payload, modalities = prepare(Path(args.packet))
    if not args.send:
        print(json.dumps(dict(mode="local dry run", images=len(manifest["images"]),
                              modalities=sorted(modalities), digests=[image["jpeg_sha256"]
                              for image in manifest["images"]]), indent=2))
        return
    settings = Settings.environment()
    if not settings.cloud:
        raise ValueError("Send mode requires the explicitly configured HTTPS cloud comparison adapter.")
    output = Path(args.output).resolve()
    if not output.is_relative_to(DATA):
        raise ValueError("Cloud comparison results must remain under runtime//phase2.")
    store = Store(settings.database)
    frame_ids = list(dict.fromkeys(image["frame_id"] for image in manifest["images"]))
    parameters = ",".join("?" for _ in frame_ids)
    with store.connect() as db:
        rows = db.execute(f"SELECT id,source FROM frame WHERE id IN ({parameters})", frame_ids).fetchall()
    source_ids = {row["source"] for row in rows}
    if len(rows) != len(frame_ids) or len(source_ids) != 1:
        raise ValueError("All captured evidence must be registered to the same source in the configured database.")
    source = store.source(source_ids.pop())
    adapter = Reasoner(settings, store)
    try:
        result = adapter.replay(source, payload, modalities)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        adapter.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet")
    parser.add_argument("--send", action="store_true", help="Send only after explicit source and provider authorization.")
    parser.add_argument("--output", default=DATA / "cloud-comparison.json")
    main(parser.parse_args())
