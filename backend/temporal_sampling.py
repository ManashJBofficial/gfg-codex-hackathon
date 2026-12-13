"""Select indexed observation frames and recover missing pixels in one pass."""
from bisect import bisect_left
from contextlib import closing
import logging

from .media import ANCHOR, CHANGE, US, Frame, assert_original, frame_record, frames, marks, timed_packet
from .store import db_asset
from .telemetry import progress, stage


def targets_for(rows, start, end, count):
    regular = marks(start, end, count - 2)
    changes = [row["time"] for row in rows if row["flags"] & CHANGE]
    if not changes:
        return marks(start, end, count)
    return sorted(set(regular + [changes[len(changes) // 3], changes[len(changes) * 2 // 3]]))


def indexed_selection(rows, start, end, count):
    times = [row["time"] for row in rows]
    indices = (bisect_left(times, at) for at in targets_for(rows, start, end, count))
    return [rows[index] for index in sorted({i for i in indices if i < len(rows)})]


def _recover(asset, stream, selected, end, backend, stats):
    progress("frames")
    pending = {(row["pts"], row["time_base"]): row for row in selected}
    result = {}
    start = max(0, selected[0]["time"] - 2)
    if backend != "cpu":
        import av
        from .hardware import samples

        try:
            with stage("nvdec_open_seek_decode"), closing(samples(
                asset, start, end, stream, US, exact_pts=[row["pts"] for row in selected],
            )) as decoded:
                stats["nvdec_passes"] = stats.get("nvdec_passes", 0) + 1
                for at, raw in decoded:
                    row = pending.pop((raw.pts, str(raw.time_base)), None)
                    if row:
                        stats["nvdec_selected"] = stats.get("nvdec_selected", 0) + 1
                        with stage("frame_jpeg_encoding"):
                            result[row["id"]] = frame_record(asset, at, raw)
                    if not pending:
                        break
        except (OSError, ValueError, RuntimeError, av.error.FFmpegError) as error:
            logging.getLogger(__name__).info("Using software evidence decoding: %s", error)
            stats["nvdec_fallback"] = True
    if pending:
        start = max(0, min(row["time"] for row in pending.values()) - 2)
        with closing(frames(asset, start, end, stream, threads=2, profile=stats)) as decoded:
            for at, raw in decoded:
                row = pending.pop((raw.pts, str(raw.time_base)), None)
                if row:
                    with stage("frame_jpeg_encoding"):
                        result[row["id"]] = frame_record(asset, at, raw)
                if not pending:
                    break
    if pending or any(record.id != frame_id for frame_id, record in result.items()):
        raise ValueError("Could not recover every selected original frame at its native presentation timestamp.")
    return result


def observation_frames(store, source, start, end, count, *, pixels=448, backend="auto",
                       decoder_profile=None, baseline=False):
    assert_original(source)
    stats = decoder_profile if decoder_profile is not None else {}
    with stage("indexed_frame_selection"), store.connect() as db:
        rows = db.execute("""SELECT id,time,pts,time_base,image,flags FROM frame
                             WHERE source=? AND time>=? AND time<? AND flags & ? ORDER BY time""",
                          (source["id"], start, end, ANCHOR | CHANGE)).fetchall()
        selected = [] if baseline else indexed_selection(rows, start, end, count)
    asset = db_asset(source)
    if not selected:
        return timed_packet(asset, source["video_stream"], start, end, targets_for(rows, start, end, count),
                            decoder_profile=stats)

    keyed = {row["id"]: row for row in selected}
    stream = next(row for row in asset.streams if row["index"] == source["video_stream"])
    use_thumbnail = pixels <= 320 or max(stream["width"], stream["height"]) <= 320
    with stage("evidence_cache_read"), store.connect() as db:
        placeholders = ",".join("?" for _ in keyed)
        jpeg_by_id = {
            row["id"]: row["jpeg"] for row in db.execute(
                f"""SELECT f.id, COALESCE(c.jpeg, i.jpeg) AS jpeg FROM frame f
                    JOIN image i ON i.hash=f.image LEFT JOIN semantic_evidence c ON c.frame=f.id
                    WHERE f.id IN ({placeholders})
                      AND (c.frame IS NOT NULL OR i.is_thumbnail=0 OR ?)""",
                (*keyed, use_thumbnail),
            )
        }
    stats["stored_frame_hits"] = len(jpeg_by_id)
    missing = [row for row in selected if row["id"] not in jpeg_by_id]
    if missing:
        decoded = _recover(asset, source["video_stream"], missing, end, backend, stats)
        jpeg_by_id.update((frame_id, record.jpeg) for frame_id, record in decoded.items())
    assert_original(source)
    return [Frame(row["id"], row["time"], row["pts"], row["time_base"], row["image"],
                  jpeg_by_id[row["id"]], 0) for row in selected]
