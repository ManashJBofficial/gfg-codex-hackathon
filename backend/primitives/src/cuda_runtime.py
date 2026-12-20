"""Register Windows CUDA runtime directories for the lifetime of the process."""
import logging
import os
from pathlib import Path
import site
import sys
from threading import Lock


_lock = Lock()
_handles = {}


def configure_cuda_libraries():
    if os.name != "nt":
        return ()
    with _lock:
        if getattr(sys, "frozen", False):
            bundle = Path(sys._MEIPASS) / "resources" / "cuda"
            folders = [str(bundle)] if bundle.is_dir() else []
        else:
            roots = {*site.getsitepackages(), site.getusersitepackages(),
                     str(Path(sys.base_prefix) / "Lib" / "site-packages")}
            folders = sorted({str(path.parent) for root in roots
                              for path in (Path(root) / "nvidia").rglob("*.dll")})
        for folder in folders:
            if folder not in _handles:
                try:
                    _handles[folder] = os.add_dll_directory(folder)
                except OSError as error:
                    logging.warning("Could not register CUDA DLL directory %s: %s", folder, error)
        # CTranslate2 resolves some CUDA dependencies via the platform loader.
        registered = [folder for folder in folders if folder in _handles]
        path = os.environ.get("PATH", "").split(os.pathsep)
        os.environ["PATH"] = os.pathsep.join(registered + [entry for entry in path if entry not in registered])
        return tuple(registered)
