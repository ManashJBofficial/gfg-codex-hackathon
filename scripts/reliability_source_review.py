"""Extract small local review excerpts from the original, independent of the index."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess

from backend.config import DATA_ROOT, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("label")
    p.add_argument("--frames", nargs="*", type=float, default=[])
    p.add_argument("--audio", nargs=2, type=float)
    p.add_argument("--cuts-from", type=Path, help="Export the exact suggested cuts from one saved HTTP response.")
    p.add_argument("--case", help="Select the case in the saved HTTP responses.")
    p.add_argument("--matching-source", action="store_true",
                   help="Export only cuts of the supplied source when reviewing a multi-source answer.")
    args = p.parse_args()
    if not args.label.isalnum() or len(args.frames) > 24:
        p.error("Use an alphanumeric label and at most 24 frames.")
    root = DATA_ROOT / "video-reliability/source-audit"
    root.mkdir(parents=True, exist_ok=True)
    path = str(args.source.resolve(strict=True))
    cuts = []
    if args.cuts_from:
        run = args.cuts_from.resolve(strict=True)
        if not run.is_relative_to(root.parent) or not args.case:
            p.error("Use an isolated reliability responses.jsonl path and supply --case.")
        results = [entry for line in run.read_text(encoding="utf-8").splitlines()
                   if (entry := json.loads(line))["case"] == args.case]
        if len(results) != 1:
            p.error("Select a saved single-turn case.")
        response = results[0]["response"]
        proposals = response["contract"].get("suggested_cuts", [])
        if not 0 < len(proposals) <= 8:
            p.error("Expected one to eight suggested cuts.")
        database = Path(json.loads((run.parent / "runtime.json").read_text(encoding="utf-8"))["database"])
        database = database.resolve(strict=True)
        if not database.is_relative_to(root.parent):
            p.error("Use a database in the isolated reliability workspace.")
        with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True)) as db:
            sources = {row[0]: row[1:] for row in db.execute("SELECT id,path,duration,fingerprint FROM source")}
        selected = [cut for cut in proposals if cut["source_id"] in sources
                    and Path(sources[cut["source_id"]][0]).resolve() == Path(path)]
        if not selected or (not args.matching_source and len(selected) != len(proposals)):
            p.error("The supplied source does not match the isolated response cuts.")
        proposals = selected
        findings = (response.get("assistant") or response).get("findings", [])
        for n, cut in enumerate(proposals):
            start, end = cut["start"], cut["end"]
            _, duration, fingerprint = sources[cut["source_id"]]
            if not 0 <= start < end <= duration or end-start > 60_000_000:
                p.error("Cut must have valid bounds and be at most 60 seconds.")
            destination = root / f"{args.label}-{n+1:02d}.mp4"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-ss",str(start/1e6),"-i",path,
                            "-t",str((end-start)/1e6),"-map","0:v:0","-map","0:a:0?","-vf","scale=720:-2",
                            "-c:v","libx264","-preset","veryfast","-c:a","aac",str(destination)],
                           timeout=45, check=True)
            concept = next((row for row in findings if (
                (choice := row.get("recommended_clip")) and choice["video_id"] == cut["source_id"]
                and choice["start"] == start and choice["end"] == end)), {})
            cuts.append(dict(file=str(destination), source_id=cut["source_id"], fingerprint=fingerprint,
                start_us=start, end_us=end, title=concept.get("title"), description=concept.get("answer"),
                hook=concept.get("hook"), rationale=concept.get("why"),
                support=concept.get("citations", []), independent_review="pending"))
    for n, at in enumerate(args.frames):
        destination = root / f"{args.label}-{n:02d}.jpg"
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-ss",str(at),"-i",path,
                        "-frames:v","1","-vf","scale=720:-2",str(destination)],
                       timeout=12, check=True)
    if args.audio:
        start, length = args.audio
        if not 0 < length <= 45:
            p.error("Audio review length must be 0–45 seconds.")
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-ss",str(start),"-i",path,
                        "-t",str(length),"-map","0:a:0","-ac","1","-ar","16000",str(root/f"{args.label}.wav")],
                       timeout=15, check=True)
    (root / f"{args.label}.json").write_text(json.dumps(dict(source=path, frames_seconds=args.frames,
        audio_start_length=args.audio, cuts=cuts, checklist=[
            "The setup is understandable.", "The promised moment or payoff is present.",
            "The in/out points and audiovisual continuity are usable.", "The title and hook match the footage.",
            "The cut would be useful for the stated purpose.",
        ] if cuts else []), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
