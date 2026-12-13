"""Run both Windows development services in separate, supervised console groups."""
import argparse
from pathlib import Path
import signal
import subprocess
from time import sleep


ROOT = Path(__file__).resolve().parents[1]


def stop(processes):
    for process in processes:
        if process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
            except OSError:
                pass
    for process in processes:
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                           check=False, capture_output=True, timeout=6)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend_port")
    cli.add_argument("frontend_port")
    cli.add_argument("database")
    cli.add_argument("--reload", action="store_true")
    cli.add_argument("--preview", action="store_true")
    args = cli.parse_args()
    prefix = ["powershell.exe", "-NoProfile", "-File"]
    commands = [
        prefix + [str(ROOT / "Start-Backend.ps1"), "-Port", args.backend_port, "-Database", args.database]
        + (["-Reload"] if args.reload else []),
        prefix + [str(ROOT / "Start-Frontend.ps1"), "-Port", args.frontend_port, "-BackendPort", args.backend_port]
        + (["-Preview"] if args.preview else []),
    ]
    processes = []
    try:
        for command in commands:
            processes.append(subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP))
        print("Press Ctrl+C to stop both services.", flush=True)
        while all(process.poll() is None for process in processes):
            sleep(.2)
        return next(process.returncode or 1 for process in processes if process.returncode is not None)
    except KeyboardInterrupt:
        return 0
    finally:
        stop(processes)


if __name__ == "__main__":
    raise SystemExit(main())
