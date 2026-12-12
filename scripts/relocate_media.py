"""Verify and repair registered local paths without re-registering media."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing
from hashlib import file_digest
import json
from os import fsync
from pathlib import Path, PureWindowsPath
import re
import sqlite3
from time import monotonic

from backend.config import ConfigurationError, ROOT
from backend.runtime import workspace_owner


CATALOGS = {
    "series": ROOT / "runtime/workspaces/series.sqlite3",
    "roundtable": ROOT / "runtime/workspaces/roundtable.sqlite3",
}


def open_db(path, mode):
    db = sqlite3.connect(path.resolve(strict=True).as_uri() + f"?mode={mode}", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    return db


def registry(db):
    return {row["id"]: dict(row) for row in db.execute(
        "SELECT id,path,fingerprint,size,mtime_ns FROM source ORDER BY id")}


def ensure_local(path):
    if not path.is_absolute() or path.anchor.startswith(("\\\\", "//")):
        raise ValueError("Provide an absolute local drive path.")
    return path


def stat_key(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verified_file(path, row):
    if not re.fullmatch("[0-9a-f]{64}", row["fingerprint"]):
        raise ValueError("The registered fingerprint is not a SHA-256 digest.")
    if not path.is_file():
        raise ValueError("Destination is missing or is not a regular file.")
    before = path.stat()
    if before.st_size != row["size"]:
        raise ValueError("Destination size differs from the registered size.")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if stat_key(before) != stat_key(after):
        raise ValueError("Destination changed during verification.")
    if digest != row["fingerprint"]:
        raise ValueError("Destination SHA-256 does not match the registered fingerprint.")
    return after


def inspect_paths(rows, old_root, new_root):
    report, changes, stamps = [], [], {}
    for sid, row in rows.items():
        registered = Path(row["path"])
        windows = PureWindowsPath(row["path"])
        suffix = windows.relative_to(old_root) if windows.is_relative_to(old_root) else None
        if suffix is not None:
            candidate = new_root.joinpath(*suffix.parts)
        else:
            candidate = registered
            try:
                stat = registered.stat()
                current = registered.is_file() and (stat.st_size, stat.st_mtime_ns) == (row["size"], row["mtime_ns"])
            except OSError:
                current = False
            if current:
                report.append(dict(source_id=sid, path=row["path"], state="current_metadata"))
                continue
            if not windows.is_relative_to(PureWindowsPath(new_root)):
                report.append(dict(source_id=sid, path=row["path"], state="unmapped_stale"))
                continue
        entry = dict(source_id=sid, path=row["path"], destination=str(candidate))
        try:
            destination = ensure_local(candidate.resolve(strict=True))
            if not destination.is_relative_to(new_root):
                raise ValueError("Resolved destination is outside the new workspace root.")
            stat = verified_file(destination, row)
            after = row | {"path": str(destination), "mtime_ns": stat.st_mtime_ns}
        except (OSError, ValueError) as error:
            report.append(entry | dict(state="blocked", reason=str(error)))
            continue
        report.append(entry | dict(state="ready" if row != after else "verified_current"))
        if row != after:
            changes.append(dict(before=row, after=after))
            stamps[destination] = stat_key(stat)
    return report, changes, stamps


def backup_database(database, backup):
    # The caller holds the runtime lease and a write reservation. Read through a
    # separate connection so SQLite can copy the committed WAL snapshot.
    with backup.open("xb"):
        pass
    deadline = monotonic() + 120

    def progress(_status, _remaining, _total):
        if monotonic() >= deadline:
            raise TimeoutError("SQLite backup exceeded its 120-second deadline.")

    with (closing(open_db(database, "ro")) as source,
          closing(open_db(backup, "rw")) as copy):
        source.backup(copy, pages=256, progress=progress, sleep=.05)
        if [row[0] for row in copy.execute("PRAGMA quick_check")] != ["ok"]:
            raise ValueError("Backup failed SQLite quick_check.")


def apply_rows(db, changes, *, reverse=False):
    current = registry(db)
    source, target = ("after", "before") if reverse else ("before", "after")
    for change in changes:
        previous, updated = change[source], change[target]
        sid = previous["id"]
        if current.get(sid) == updated:
            continue
        if current.get(sid) != previous:
            raise ValueError(f"Source {sid} changed since the relocation snapshot. No updates committed.")
        db.execute("UPDATE source SET path=?,mtime_ns=? WHERE id=?",
                   (updated["path"], updated["mtime_ns"], sid))


def rollback(db, database, backup, manifest):
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    if receipt["database"] != str(database) or receipt["version"] != 1:
        raise ValueError("This relocation receipt belongs to a different database.")
    with closing(open_db(backup, "ro")) as original:
        before = registry(original)
    for change in receipt["changes"]:
        old, new = change["before"], change["after"]
        if before.get(old["id"]) != old or any(old[name] != new[name] for name in ("id", "size", "fingerprint")):
            raise ValueError("The receipt does not match the original backup or preserve media identity.")
    apply_rows(db, receipt["changes"], reverse=True)
    return {"state": "rolled_back", "sources": len(receipt["changes"]), "backup": str(backup),
            "note": "Previous path metadata restored. Playback requires media at those paths."}


def run(args):
    database = CATALOGS[args.catalog].resolve(strict=True)
    if args.action == "inspect":
        with closing(open_db(database, "ro")) as db:
            report, _, _ = inspect_paths(registry(db), args.old_root, args.new_root)
        return {"state": "inspection", "database": str(database), "paths": report}

    backup = args.backup.resolve()
    manifest = backup.with_suffix(backup.suffix + ".relocation.json")
    if backup == database or not backup.is_relative_to((ROOT / "runtime/relocation").resolve()):
        raise ValueError("Choose a distinct backup file inside runtime/relocation.")
    with workspace_owner(database), closing(open_db(database, "rw")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if args.action == "rollback":
            return rollback(db, database, backup, manifest)
        report, changes, stamps = inspect_paths(registry(db), args.old_root, args.new_root)
        result = {"database": str(database), "paths": report}
        if any(item["state"] == "blocked" for item in report):
            return result | {"state": "blocked"}
        if not changes:
            return result | {"state": "no_changes"}
        backup.parent.mkdir(parents=True, exist_ok=True)
        if manifest.exists():
            raise ValueError("Choose an unused backup filename.")
        backup_database(database, backup)
        receipt = dict(version=1, database=str(database), changes=changes)
        with manifest.open("x", encoding="utf-8") as out:
            json.dump(receipt, out, ensure_ascii=False, indent=2)
            out.flush()
            fsync(out.fileno())
        if any(stat_key(path.stat()) != expected for path, expected in stamps.items()):
            raise ValueError("A destination changed before commit. No updates committed.")
        apply_rows(db, changes)
        return result | {"state": "applied", "updated_sources": len(changes),
                         "backup": str(backup), "receipt": str(manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "apply", "rollback"))
    parser.add_argument("catalog", choices=CATALOGS)
    parser.add_argument("--old-root", type=PureWindowsPath, required=True)
    parser.add_argument("--new-root", type=Path, default=ROOT / "media")
    parser.add_argument("--backup", type=Path, help="Unique SQLite file under runtime/relocation; required for writes.")
    args = parser.parse_args()
    if args.action != "inspect" and args.backup is None:
        parser.error("--backup is required for apply and rollback")
    if not args.old_root.is_absolute() or args.old_root.anchor.startswith(("\\\\", "//")):
        parser.error("--old-root must be an absolute local Windows path")
    try:
        if args.action != "rollback":
            args.new_root = ensure_local(ensure_local(args.new_root).resolve(strict=True))
            if not args.new_root.is_dir() or PureWindowsPath(args.new_root) == args.old_root:
                raise ValueError("The new workspace must be a different existing directory.")
        result = run(args)
    except (ConfigurationError, OSError, ValueError, sqlite3.Error, KeyError) as error:
        parser.exit(1, f"Relocation did not complete: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["state"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
