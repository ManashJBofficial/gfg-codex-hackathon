"""Select the NVIDIA runtime needed by the pinned CTranslate2 Whisper build."""
from importlib.metadata import distribution
from pathlib import Path


RUNTIME_DLLS = {
    # CTranslate2 4.9.2 was exercised with the frozen Large-v3-Turbo model on
    # RTX 2050 using only these two DLLs. Keep the developer GPU environment's
    # broader requirements separate from this desktop distribution.
    "nvidia-cublas-cu12": {"cublas64_12.dll", "cublasLt64_12.dll"},
}


def cuda_data_files(root):
    pins = dict(line.split("==", 1) for line in (root / "requirements-gpu.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#"))
    result = []
    for name, expected in RUNTIME_DLLS.items():
        package = distribution(name)
        if package.version != pins[name]:
            raise RuntimeError(f"{name} {pins[name]} is required; found {package.version}")
        selected = {file.name: package.locate_file(file) for file in package.files
                    if file.name in expected and file.parent.name == "bin"}
        if selected.keys() != expected or not all(path.is_file() for path in selected.values()):
            raise RuntimeError(f"Incomplete NVIDIA runtime in {name}; reinstall requirements-gpu.txt")
        # These dynamically loaded DLLs are copied verbatim. PyInstaller must
        # not recursively collect dependencies from the developer's driver/toolkit.
        result.extend((str(path), "resources/cuda") for path in selected.values())
        result.extend((str(package.locate_file(file)), f"release-docs/cuda/{name}")
                      for file in package.files if "licenses" in file.parts)
    return result


if __name__ == "__main__":
    files = cuda_data_files(Path(__file__).resolve().parents[2])
    print(f"Verified {sum(Path(path).suffix.lower() == '.dll' for path, _ in files)} pinned NVIDIA runtime DLLs.")
