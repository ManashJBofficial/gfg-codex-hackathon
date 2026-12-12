"""Manual, local-only A/B/C benchmark of exact original-frame extraction."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
import sys
from time import perf_counter, process_time
from unittest.mock import patch

from backend import media
from backend.config import US
from backend.store import db_asset
from scripts.video_reliability_http import WORK, process_metrics
from src import clock_video


class Cancelled(RuntimeError):
    pass


def check(cancelled):
    if cancelled():
        raise Cancelled("Extraction cancelled")


def groups(refs, *, gap_us, span_us, limit=8):
    batch = []
    for ref in sorted(refs, key=lambda record: record["time"]):
        if batch and (len(batch) == limit or ref["time"] - batch[-1]["time"] > gap_us
                      or ref["time"] - batch[0]["time"] > span_us):
            yield batch
            batch = []
        batch.append(ref)
    if batch:
        yield batch


def cache_key(source, ref, output):
    return (source["id"], source["fingerprint"], source["path"], source["size"], source["mtime_ns"],
            source["video_stream"], source["origin"], ref["id"], ref["time"], ref["pts"],
            ref["time_base"], ref.get("image"), ref.get("flags"), output)


@dataclass(frozen=True)
class Output:
    time: int
    pts: int
    time_base: str
    size: tuple[int, int]
    data: bytes

    def audit(self):
        return dict(time=self.time, pts=self.pts, time_base=self.time_base, dimensions=self.size,
                    pixel_sha256=sha256(self.data).hexdigest())


def output_record(ref, value, output, actual_time):
    from PIL import Image

    if output == "jpeg960-q88":
        with Image.open(BytesIO(value)) as image:
            pixels = image.convert("RGB")
    else:
        pixels = value.convert("RGB")
    return Output(actual_time, ref["pts"], ref["time_base"], pixels.size, pixels.tobytes())


class FrameCache:
    def __init__(self, byte_limit, entry_limit=24):
        self.limit = byte_limit
        self.entry_limit = entry_limit
        self.bytes = self.peak = self.evictions = 0
        self.items = OrderedDict()

    def get(self, key):
        result = self.items.pop(key, None)
        if result is not None:
            self.items[key] = result
        return result

    def put(self, key, frame):
        size = len(frame.data)
        if size > self.limit or not self.entry_limit:
            return
        prior = self.items.pop(key, None)
        if prior:
            self.bytes -= len(prior.data)
        while self.items and (self.bytes + size > self.limit or len(self.items) >= self.entry_limit):
            _, expired = self.items.popitem(last=False)
            self.bytes -= len(expired.data)
            self.evictions += 1
        self.items[key] = frame
        self.bytes += size
        self.peak = max(self.peak, self.bytes)


def extract_group(source, refs, output):
    if output == "native-rgb":
        return media.original_evidence_batch(source, refs)
    # Same production PTS and encoded-identity checks as the native batch.
    asset = db_asset(source)
    pending = {(ref["pts"], ref["time_base"]): ref for ref in refs}
    start = max(0, refs[0]["time"] - 5_000)
    end = min(asset.duration, refs[-1]["time"] + 5_001)
    result = {}
    with closing(media.frames(asset, start, end, source["video_stream"], threads=2)) as decoded:
        for stamp, frame in decoded:
            ref = pending.pop((frame.pts, str(frame.time_base)), None)
            if ref:
                record = media.checked_original_frame(asset, stamp, frame, ref)
                result[ref["id"]] = record.jpeg
                if not pending:
                    break
    return result


def extract_request(source, refs, route, method, cache, cancelled, *, gap_us=US, span_us=4 * US):
    """Return exact indexed frames. Never use an index thumbnail or a nearest-frame fallback."""
    from av.error import FFmpegError

    check(cancelled)
    media.assert_original(source)
    output = "jpeg960-q88" if route == "single" else "native-rgb"
    counter = Counter()
    decoded_times = {}
    frames_call = media.frames
    timed = clock_video.timed

    def counted(profile, name, func, *args, **kwargs):
        check(cancelled)
        value = timed(profile, name, func, *args, **kwargs)
        if name != "video_decode" or value is not None:
            counter[name] += 1
            if name == "video_decode" and value.key_frame:
                counter["decoded_keyframes"] += 1
        return value

    def tracked(*args, **kwargs):
        with closing(frames_call(*args, **kwargs)) as stream:
            for stamp, frame in stream:
                decoded_times[(frame.pts, str(frame.time_base))] = stamp
                yield stamp, frame

    def single(ref):
        return media.original_evidence(source, ref, native=output == "native-rgb")

    requested = {ref["id"]: ref for ref in refs}
    result, missing = {}, []
    for ref in requested.values():
        value = cache.get(cache_key(source, ref, output)) if cache is not None else None
        if value is None:
            missing.append(ref)
        else:
            result[ref["id"]] = value
            counter["cache_hits"] += 1
    counter["cache_misses"] = len(missing) if cache is not None else 0
    with patch.object(clock_video, "timed", counted), patch.object(media, "frames", tracked):
        if method == "A" and route == "editorial" and len(missing) == 2 and abs(
                missing[0]["time"] - missing[1]["time"]) <= 4 * US:
            # Match the existing editorial close-pair branch, including a missing member.
            batches = [missing]
        elif method == "A":
            batches = [[ref] for ref in missing]
        else:
            batches = groups(missing, gap_us=gap_us, span_us=span_us)
        for batch in batches:
            check(cancelled)
            values = {}
            if len(batch) > 1:
                try:
                    values = extract_group(source, batch, output)
                except (OSError, FFmpegError):
                    if method == "A":
                        raise
                    counter["group_decode_errors"] += 1
            for ref in batch:
                value = values.get(ref["id"])
                if value is None:
                    if len(batch) > 1 and method == "A":
                        continue
                    if len(batch) > 1:
                        counter["exact_seek_fallbacks"] += 1
                    value = single(ref)
                stamp = decoded_times[(ref["pts"], ref["time_base"])]
                result[ref["id"]] = output_record(ref, value, output, stamp)
    check(cancelled)
    media.assert_original(source)
    if cache is not None:
        for ref in missing:
            if ref["id"] in result:
                cache.put(cache_key(source, ref, output), result[ref["id"]])
    counter["requested_frames"] = len(refs)
    counter["duplicate_requests"] = len(refs) - len(requested)
    counter["returned_frames"] = sum(ref["id"] in result for ref in refs)
    return [result.get(ref["id"]) for ref in refs], dict(counter)


def source_rows(db, sid, ids):
    return {row["id"]: dict(row) for row in db.execute(
        "SELECT id,time,pts,time_base,image,flags FROM frame WHERE source=? AND id IN (SELECT value FROM json_each(?))",
        (sid, json.dumps(ids)))}


def selected_workloads(db, source, center, pair, exact_packet):
    sid = source["id"]
    nearby = [row[0] for row in db.execute(
        "SELECT id FROM frame WHERE source=? AND time BETWEEN ? AND ? ORDER BY abs(time-?),time LIMIT 4",
        (sid, max(0, center - 2 * US), center + 2 * US, center))]
    split = []
    for fraction in (.1, .55, .88):
        at = int(source["duration"] * fraction)
        row = db.execute("SELECT id FROM frame WHERE source=? AND time>=? ORDER BY time LIMIT 1",
                         (sid, at)).fetchone()
        if row:
            split.append(row[0])
    if len(nearby) < 2 or len(split) != 3:
        raise ValueError("The snapshot lacks nearby or widely spaced indexed anchors")
    return {
        "nearby": ("single", nearby[:2], "reconstructed from indexed neighbors near saved citation"),
        "cluster": ("single", nearby, "reconstructed from indexed neighbors near saved citation"),
        "wide": ("single", split, "constructed from three source-relative regions"),
        "repeated": ("single", nearby[:2] + nearby[:2], "constructed repeated requests, including within-packet duplicates"),
        "editorial": ("editorial", pair or nearby[:2], "reconstructed from published evidence or nearby indexed frames"),
        **({"captured": ("single", exact_packet, "exact observed provider frame IDs; output format benchmarked independently")}
           if exact_packet else {}),
    }


def load_workloads():
    catalog = (("round", ("roundtable",)), ("series", ("day7", "day8")))
    sources, workloads = {}, []
    for suffix, names in catalog:
        folder = WORK / f"phase2-frozen-{suffix}"
        snapshot = Path(json.loads((folder / "runtime.json").read_bytes())["database"]).resolve(strict=True)
        if not snapshot.is_relative_to(WORK.resolve()):
            raise ValueError("Use the isolated frozen snapshot")
        replies = [json.loads(line) for line in (folder / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
        with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            for name in names:
                prefix = "actress roundtable" if name == "roundtable" else name
                matches = [dict(row) for row in db.execute("SELECT * FROM source")
                           if Path(row["path"]).name.casefold().startswith(prefix)]
                if len(matches) != 1:
                    raise ValueError(f"Expected one saved {name} source")
                source, = matches
                sid = source["id"]
                sources[sid] = source
                pairs, exact_packet = [], []
                for reply in replies:
                    for item in reply["citations"]:
                        refs = [ref for ref in item["resolved"] if ref["kind"] == "frame" and ref["source_id"] == sid]
                        if refs:
                            pairs.append(refs[:2])
                    for call in (reply["response"].get("assistant", reply["response"]).get("provider_usage") or {}).get("model_calls", []):
                        ids = [ref["id"] for ref in call.get("frame_references", [])]
                        if ids and len(ids) <= 8 and len(source_rows(db, sid, ids)) == len(set(ids)) and not exact_packet:
                            exact_packet = ids
                pair = next((refs for refs in pairs if len(refs) == 2 and abs(
                    refs[1]["time"] - refs[0]["time"]) <= 4 * US), [])
                center = (pair or (pairs[0] if pairs else [{"time": source["duration"] // 2}]))[0]["time"]
                for kind, (route, ids, basis) in selected_workloads(db, source, center,
                        [ref["id"] for ref in pair], exact_packet).items():
                    refs = source_rows(db, sid, ids)
                    workloads.append({"name": f"{name}-{kind}", "basis": basis,
                                      "requests": [(sid, route, [refs[ref] for ref in ids])]})
                    if kind == "repeated":
                        workloads.append({"name": f"{name}-immediate-repeat", "basis": basis,
                                          "requests": [(sid, route, [refs[ref] for ref in ids])]})
    cross = [next(w["requests"][0] for w in workloads if w["name"] == f"{name}-nearby")
             for name in ("roundtable", "day7", "day8")]
    workloads.append({"name": "cross-source", "basis": "constructed from the same three nearby pairs",
                      "requests": cross})
    return sources, workloads


def summarize(rows):
    result = {}
    for phase in ("first_pass", "repeat"):
        attempted = [row for row in rows if row["phase"] == phase]
        chosen = [row for row in attempted if not row["error"]]
        walls = sorted(row["wall_ms"] for row in chosen)
        counts = Counter()
        for row in chosen:
            counts.update(row["counts"])
        result[phase] = {
            "attempted": len(attempted), "requests": len(chosen), "median_ms": median(walls) if walls else None,
            "p95_ms": walls[ceil(.95 * len(walls)) - 1] if walls else None,
            "total_ms": sum(walls), "cpu_ms": sum(row["cpu_ms"] for row in chosen),
            "counts": dict(counts), "errors": len(attempted) - len(chosen),
            "cache_hit_rate": (counts["cache_hits"] / (counts["cache_hits"] + counts["cache_misses"])
                               if counts["cache_hits"] + counts["cache_misses"] else None),
        }
    return result


def atomic_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def worker(args, folder):
    import os
    from av.error import FFmpegError

    sources, workload = load_workloads()
    cache = FrameCache(args.cache_mib * 1024 * 1024) if args.worker == "C" else None
    rows = []
    deadline = args.deadline_at
    stop_reason = None
    output = folder / "rows.json"
    with process_metrics(os.getpid(), folder):
        for repeat in range(args.repeats):
            if stop_reason:
                break
            for case in workload:
                if perf_counter() >= deadline:
                    stop_reason = "cooperative_deadline"
                    break
                phase = "first_pass" if not repeat else "repeat"
                counts, results = Counter(), []
                cpu_ms, wall_ms = 0, 0
                error = None
                try:
                    for sid, route, refs in case["requests"]:
                        cpu, wall = process_time(), perf_counter()
                        try:
                            frames, observed = extract_request(
                                sources[sid], refs, route, args.worker, cache, lambda: perf_counter() >= deadline,
                                gap_us=args.gap_ms * 1000, span_us=args.span_ms * 1000)
                        finally:
                            wall_ms += (perf_counter() - wall) * 1000
                            cpu_ms += (process_time() - cpu) * 1000
                        counts.update(observed)
                        results.extend({"source_id": sid, "id": ref["id"], "requested_us": ref["time"],
                                        "requested_pts": ref["pts"], "requested_time_base": ref["time_base"],
                                        "result": frame.audit() if frame else None,
                                        "timestamp_error_us": frame.time - ref["time"] if frame else None}
                                       for ref, frame in zip(refs, frames))
                except (Cancelled, OSError, RuntimeError, ValueError, FFmpegError) as exc:
                    # Keep file paths and source contents out of the benchmark report.
                    error = type(exc).__name__
                rows.append({"case": case["name"], "basis": case["basis"], "pass": repeat,
                             "phase": phase, "wall_ms": wall_ms,
                             "cpu_ms": cpu_ms, "counts": dict(counts),
                             "frames": results, "error": error})
                atomic_json(output, rows)
                if error == "Cancelled":
                    stop_reason = "cooperative_deadline"
                    break
    atomic_json(folder / "summary.json", {"results": summarize(rows),
                "stop_reason": stop_reason,
                "cache": {"entries": len(cache.items), "bytes": cache.bytes, "peak_payload_bytes": cache.peak,
                          "evictions": cache.evictions} if cache else None})
    return 2 if stop_reason else 0


def valid_frames(row):
    return bool(row["frames"]) and all(
        frame["result"] is not None and frame["timestamp_error_us"] == 0
        and frame["result"]["pts"] == frame["requested_pts"]
        and frame["result"]["time_base"] == frame["requested_time_base"] for frame in row["frames"])


def audit_comparisons(arms, expected_keys):
    """Only compare completed native-frame outputs. Keep earlier passes supplementary."""
    indexed = {arm: {(row["case"], row["pass"]): row for row in rows} for arm, rows in arms.items()}
    valid = {arm: {} for arm in arms}
    failures, missing_rows, regressions, missing_comparisons, earlier = [], [], [], [], []
    for arm, rows in indexed.items():
        for key in sorted(expected_keys - rows.keys()):
            missing_rows.append([arm, *key])
        for key, row in rows.items():
            if row["error"]:
                failures.append([arm, *key, row["error"]])
            elif not valid_frames(row):
                regressions.append([arm, *key, "missing_or_inexact_native_frame"])
            else:
                valid[arm][key] = row

    baseline = valid["A"]
    matched = set(expected_keys)
    for arm in ("B", "C"):
        equal = set()
        for (case, pass_number), row in valid[arm].items():
            key = case, pass_number
            reference = baseline.get(key)
            if reference is None:
                prior = next((baseline[(case, n)] for n in range(pass_number - 1, -1, -1)
                              if (case, n) in baseline), None)
                missing_comparisons.append([arm, *key, "same_pass_baseline_unavailable"])
                if prior is not None:
                    earlier.append({"arm": arm, "case": case, "pass": pass_number, "baseline_pass": prior["pass"],
                                    "equivalent": row["frames"] == prior["frames"]})
            elif row["frames"] != reference["frames"]:
                regressions.append([arm, *key, "different_evidence_or_pixels"])
            else:
                equal.add(key)
        matched &= equal
    matched_rows = {arm: [rows[key] for key in sorted(matched)] for arm, rows in valid.items()}
    totals = {arm: sum(row["wall_ms"] for row in rows) for arm, rows in matched_rows.items()}
    return {
        "execution_failures": failures, "unexecuted_requests": missing_rows,
        "regressions": regressions, "unavailable_same_pass_comparisons": missing_comparisons,
        "supplementary_earlier_pass_comparisons": earlier,
        "matched_workload": {
            "requests_per_arm": len(matched),
            "same_pass_keys": sorted(matched),
            "total_ms": totals,
            "reduction_pct_from_a": {arm: 100 * (1 - totals[arm] / totals["A"]) if totals["A"] else None
                                     for arm in ("B", "C")},
            "latency": {arm: summarize(rows) for arm, rows in matched_rows.items()},
            "nearby_and_clustered": nearby_latency(matched_rows),
        },
    }


def nearby_latency(arms):
    return {arm: {source: {shape: summarize([row for row in rows if row["case"] == f"{source}-{shape}"])
                           for shape in ("nearby", "cluster")} for source in ("roundtable", "day7", "day8")}
            for arm, rows in arms.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON output under runtime/video-reliability")
    parser.add_argument("--repeats", type=int, default=3, help="First pass plus repeat passes (2–5)")
    parser.add_argument("--timeout", type=int, default=65, help="Hard timeout in seconds for each isolated arm (15–120)")
    parser.add_argument("--gap-ms", type=int, default=1200, help="Maximum time between grouped requests")
    parser.add_argument("--span-ms", type=int, default=4000, help="Maximum combined timeline span in a group")
    parser.add_argument("--cache-mib", type=int, default=64)
    parser.add_argument("--probe-gpu", action="store_true", help="Sample available GPU VRAM before the CPU-only run")
    parser.add_argument("--worker", choices=("A", "B", "C"), help=argparse.SUPPRESS)
    parser.add_argument("--deadline-at", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (2 <= args.repeats <= 5 and 15 <= args.timeout <= 120
            and 1 <= args.gap_ms <= args.span_ms <= 8000 and 1 <= args.cache_mib <= 128):
        parser.error("Use bounded repeats, timeout, grouping and cache settings")
    destination = args.output.resolve()
    if not destination.is_relative_to(WORK.resolve()) or destination.suffix != ".json":
        parser.error("Write the report under runtime/video-reliability with a .json suffix")
    if args.worker:
        if args.deadline_at is None:
            parser.error("A worker requires the parent process deadline")
        return worker(args, destination.parent)
    if destination.exists():
        parser.error("Choose a new output name")
    folder = destination.with_suffix("")
    folder.mkdir()
    _, workload = load_workloads()
    expected_keys = {(case["name"], repeat) for case in workload for repeat in range(args.repeats)}
    expected = len(expected_keys)
    gpu_probe = None
    if args.probe_gpu:
        from backend.ingestion_resources import probe_gpu

        gpu_probe = asdict(probe_gpu())
    arms, statuses, resources = {}, {}, {}
    for method in ("A", "B", "C"):
        directory = folder / method
        directory.mkdir()
        print(f"{method}: {len(workload)} requests per pass", flush=True)
        deadline = perf_counter() + args.timeout
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", method,
               "--deadline-at", str(deadline - 3),
               "--output", str(directory / "worker.json"), "--repeats", str(args.repeats),
               "--timeout", str(args.timeout), "--gap-ms", str(args.gap_ms), "--span-ms", str(args.span_ms),
               "--cache-mib", str(args.cache_mib)]
        try:
            statuses[method] = subprocess.run(cmd, timeout=max(0, deadline - perf_counter()), check=False).returncode
        except subprocess.TimeoutExpired:
            statuses[method] = "timeout"
        path = directory / "rows.json"
        arms[method] = json.loads(path.read_bytes()) if path.exists() else []
        resources[method] = {}
        for artifact in ("summary", "process-metrics"):
            path = directory / f"{artifact}.json"
            if path.exists():
                resources[method][artifact] = json.loads(path.read_bytes())
    comparisons = audit_comparisons(arms, expected_keys)
    complete = all(statuses[arm] == 0 and len(arms[arm]) == expected and
                   {(row["case"], row["pass"]) for row in arms[arm]} == expected_keys
                   for arm in arms) and not comparisons["execution_failures"]
    accepted = complete and not comparisons["regressions"] and not comparisons["unavailable_same_pass_comparisons"]
    source_latency = {arm: {name: summarize([row for row in rows if row["case"].startswith(name + "-")])
                            for name in ("roundtable", "day7", "day8", "cross")}
                      for arm, rows in arms.items()}
    atomic_json(destination, {
        "complete": complete, "correctness_gate_passed": accepted,
        "expected_requests_per_arm": expected, "statuses": statuses, **comparisons,
        "latency": {arm: summarize(rows) for arm, rows in arms.items()},
        "latency_by_source": source_latency, "nearby_and_clustered": nearby_latency(arms),
        "resources": resources, "rows": arms,
        "settings": {"gap_ms": args.gap_ms, "span_ms": args.span_ms, "cache_mib": args.cache_mib,
                     "repeats": args.repeats, "decoder": "PyAV software, 2 threads",
                     "hard_timeout_s": args.timeout, "reporting_reserve_s": 3},
        "gpu_availability": {"probe_before": gpu_probe, "used_for_decoding": False},
        "notes": ["First pass is process-cold, not an OS page-cache flush.",
                  "Matched-workload totals use strictly equivalent, successful same-pass requests across all arms.",
                  "Earlier-pass comparisons are supplementary and never count toward the correctness gate.",
                  "Repeat passes preserve C's bounded cache. B closes each grouped decoder.",
                  "Decoded counts are returned AVFrames including preroll; FFmpeg internal packet work is not measured.",
                  "Pixel equality is tested on delivered RGB; text legibility cannot regress with identical pixels.",
                  "Optional GPU probe reports device-wide available memory only, not decoder usage. No persistent cache was used."],
    })
    print(f"{'complete' if complete else 'incomplete'}; {len(comparisons['regressions'])} correctness flags; "
          f"{comparisons['matched_workload']['requests_per_arm']} matched same-pass requests: {destination}")
    return int(not accepted)


if __name__ == "__main__":
    raise SystemExit(main())
