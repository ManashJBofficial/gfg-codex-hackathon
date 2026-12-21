"""Windows desktop entry point for both source previews and PyInstaller."""
from __future__ import annotations

import argparse
import ctypes
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import tempfile
import time
import webbrowser


if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True


def dialog(message, *, error=False):
    if os.name == "nt":
        ctypes.windll.user32.MessageBoxW(None, message, "AskYourFootage", 0x10 if error else 0x40)


def open_window(url, data, *, smoke=False):
    try:
        import webview
        from webview.guilib import initialize

        gui = initialize("edgechromium")
        if getattr(gui, "renderer", None) != "edgechromium":
            raise RuntimeError("Microsoft Edge WebView2 Runtime is unavailable")
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        window = webview.create_window("AskYourFootage", url, width=1440, height=900, min_size=(1000, 640))
        result = []

        def check_window():
            try:
                if not window.events.loaded.wait(30):
                    raise RuntimeError("The native window did not load")
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if window.evaluate_js("Boolean(document.getElementById('root')?.children.length)"):
                        result.append(True)
                        break
                    time.sleep(.25)
            finally:
                window.destroy()

        webview.start(func=check_window if smoke else None, gui="edgechromium", debug=False,
                      private_mode=True, storage_path=str(data / "cache" / "webview"))
        if smoke:
            if not result:
                raise RuntimeError("WebView2 did not render the Studio")
            (data / "logs" / "gui-smoke.txt").write_text("WebView2 rendered Studio and closed successfully.\n", encoding="utf-8")
    except Exception:
        logging.exception("Native desktop shell could not start")
        if smoke:
            raise
        if not webbrowser.open(url):
            raise RuntimeError("Neither WebView2 nor the default browser could start.") from None
        # The dialog owns the browser fallback's lifetime. The API remains alive
        # while the user works in the browser and closes when they dismiss it.
        dialog("The native window could not start. AskYourFootage is open in your browser.\n\n"
               "Install the Microsoft Edge WebView2 Runtime for the native window. "
               "Keep this dialog open while using the app. Click OK when finished to stop AskYourFootage.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="AskYourFootage Windows desktop")
    parser.add_argument("--headless-smoke", action="store_true", help="Verify the packaged local service and exit")
    parser.add_argument("--gui-smoke", action="store_true", help="Open and automatically close a test WebView2 window")
    parser.add_argument("--cuda-smoke", action="store_true", help="Check CUDA admission and optionally transcribe test audio")
    parser.add_argument("--vulkan-smoke", action="store_true", help="Check Vulkan admission and optionally transcribe test audio")
    parser.add_argument("--smoke-model", type=Path)
    parser.add_argument("--smoke-audio", type=Path)
    parser.add_argument("--smoke-fallback-model", type=Path, help="Existing Faster Whisper snapshot for Vulkan fallback smoke")
    parser.add_argument("--mcp-stdio", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cuda_smoke and args.vulkan_smoke:
        parser.error("Choose one speech smoke mode")
    if (bool(args.smoke_model or args.smoke_fallback_model) != bool(args.smoke_audio) or
            args.smoke_model and not (args.cuda_smoke or args.vulkan_smoke) or
            args.smoke_fallback_model and not args.vulkan_smoke):
        parser.error("Supply a local smoke model and audio together with --cuda-smoke or --vulkan-smoke")
    if args.smoke_model:
        args.smoke_model = args.smoke_model.resolve(strict=True)
    if args.smoke_fallback_model:
        args.smoke_fallback_model = args.smoke_fallback_model.resolve(strict=True)
    if args.smoke_audio:
        args.smoke_audio = args.smoke_audio.resolve(strict=True)
    smoke = args.headless_smoke or args.gui_smoke or args.cuda_smoke or args.vulkan_smoke
    if args.mcp_stdio:
        from backend.mcp_server import server
        server().run(transport="stdio")
        return 0

    log_path = None
    try:
        from backend.desktop_runtime import (local_backend, prepare_environment, configure_media_tools, smoke_checks,
                                             cuda_smoke_checks, vulkan_smoke_checks)
        from backend.paths import data_root
        from filelock import FileLock, Timeout

        # Windowed PyInstaller processes have no console streams. Give libraries
        # that expect them a harmless sink rather than capturing arbitrary output.
        for name in ("stdout", "stderr"):
            if getattr(sys, name) is None:
                setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
        data = prepare_environment(check_ffmpeg=False)
        tempfile.tempdir = str(data / "temp")
        log_path = data / "logs" / "desktop.log"
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                            handlers=[RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=2, encoding="utf-8")])
        configure_media_tools()
        # All relative working-directory outputs from libraries land in user data.
        os.chdir(data)
        try:
            lock = FileLock(str(data_root() / ".desktop.lock"), timeout=0)
            with lock:
                from backend.app import create_app

                with local_backend(create_app()) as url:
                    if args.cuda_smoke:
                        cuda_smoke_checks(url, data, args.smoke_model, args.smoke_audio)
                    elif args.vulkan_smoke:
                        vulkan_smoke_checks(url, data, args.smoke_model, args.smoke_audio, args.smoke_fallback_model)
                    elif args.headless_smoke:
                        smoke_checks(url, data)
                    else:
                        open_window(url, data, smoke=args.gui_smoke)
        except Timeout:
            logging.info("Another desktop instance is already running")
            if not smoke:
                dialog("AskYourFootage is already running for this data folder. Switch to the open window.")
            return 2
        return 0
    except Exception as error:
        # Do not log arbitrary provider credentials or request bodies. Startup
        # errors are confined to initialization; provider exceptions are handled by the API.
        logging.exception("Desktop startup or shutdown failed")
        if not smoke:
            detail = f"\n\nLog: {log_path}" if log_path else ""
            dialog(f"AskYourFootage could not start.\n{str(error)[:500]}{detail}", error=True)
        return 1


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
