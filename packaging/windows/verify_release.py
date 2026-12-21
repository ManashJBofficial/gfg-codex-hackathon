"""Audit the onedir bundle, run its real headless smoke, and create the portable ZIP."""
import argparse
import asyncio
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

from cuda_libraries import RUNTIME_DLLS

VULKAN_RUNTIME = {"whisper-server.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll",
                  "ggml-vulkan.dll", "LICENSE", "SOURCE.txt", "SHA256SUMS.txt"}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(bundle):
    result = {}
    forbidden = {".venv", "node_modules", "codex-evidence", "secrets", "credentials", "tests", "test", "__pycache__",
                 "evidence", "recordings", "workspaces", "grants"}
    for path in sorted(bundle.rglob("*")):
        relative = path.relative_to(bundle)
        parts = {part.casefold() for part in relative.parts}
        if forbidden & parts or path.name.casefold().startswith(".env"):
            raise RuntimeError(f"Unexpected source or private files in the bundle: {relative}")
        if not path.resolve().is_relative_to(bundle.resolve()):
            raise RuntimeError(f"A bundled path points outside the application: {relative}")
        if path.is_file():
            # Faster Whisper's bundled VAD inference asset is part of the library,
            # unlike the user-downloaded transcription and retrieval weights.
            vad_asset = relative.as_posix() == "_internal/faster_whisper/assets/silero_vad_v6.onnx"
            if not vad_asset and (path.name.casefold() in {"model.bin", "pytorch_model.bin"} or
                    path.name.casefold().startswith("ggml-") and path.suffix.casefold() == ".bin" or
                    path.suffix.casefold() in {".onnx", ".gguf", ".safetensors", ".sqlite", ".sqlite3", ".db",
                                               ".mp4", ".mkv", ".mov", ".avi", ".webm", ".wav", ".mp3", ".flac"}):
                raise RuntimeError(f"Unexpected model, recording or database: {relative}")
            result[relative.as_posix()] = {"size": path.stat().st_size, "sha256": sha256(path)}
    for name in ("runtime", "models", "media", "evidence", "_internal/runtime", "_internal/models", "_internal/media"):
        if (bundle / name).exists():
            raise RuntimeError(f"Unexpected application data in the bundle: {name}")
    return result


def validate_cuda_inventory(files, cuda):
    """Reject unselected NVIDIA libraries, duplicate copies and bundled drivers."""
    expected = set().union(*RUNTIME_DLLS.values()) if cuda else set()
    directory = "_internal/resources/cuda"
    found = {Path(name).relative_to(directory).as_posix() for name in files if Path(name).is_relative_to(directory)}
    if found != expected:
        raise RuntimeError(f"Unexpected bundled CUDA runtime inventory: {sorted(found)}")
    allowed = {f"{directory}/{dll}" for dll in expected}
    for name in files:
        filename = Path(name).name.casefold()
        if filename.endswith(".dll") and filename.startswith(("cublas", "cudnn", "cudart", "nvrtc", "nvblas", "nvcuda")):
            if name == "_internal/ctranslate2/cudnn64_9.dll" and not cuda:
                continue  # Preserve the CPU wheel's original small loader.
            if name not in allowed:
                raise RuntimeError(f"Unexpected NVIDIA runtime DLL: {name}")


def validate_vulkan_inventory(files, vulkan):
    directory = "_internal/resources/whisper-vulkan"
    found = {Path(name).relative_to(directory).as_posix() for name in files if Path(name).is_relative_to(directory)}
    if found != (VULKAN_RUNTIME if vulkan else set()):
        raise RuntimeError(f"Unexpected bundled whisper.cpp runtime inventory: {sorted(found)}")
    if vulkan:
        for name in files:
            filename = Path(name).name.casefold()
            if filename.endswith(".dll") and filename.startswith(("cublas", "cudnn", "cudart", "nvrtc", "nvblas", "nvcuda", "ggml-cuda", "vulkan-1")):
                raise RuntimeError(f"Unexpected GPU runtime DLL in Vulkan bundle: {name}")


def validate_vulkan_hashes(bundle):
    runtime = bundle / "_internal/resources/whisper-vulkan"
    expected = {f"{sha256(runtime / name)}  {name}" for name in VULKAN_RUNTIME - {"SHA256SUMS.txt"}}
    found = set((runtime / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines())
    if expected != found:
        raise RuntimeError("Bundled whisper.cpp runtime differs from the staged SHA-256 manifest")


def validate_cuda_mappings(libraries, bundle):
    system = (Path(os.environ["SystemRoot"]) / "System32").resolve()
    runtime = (bundle / "_internal/resources/cuda").resolve()
    for dll, path in libraries.items():
        mapped = Path(path).resolve()
        if dll.casefold().startswith("nvcuda") and mapped.is_relative_to(system):
            # The NVIDIA driver can map its implementation from DriverStore.
            continue
        if not mapped.is_relative_to(runtime):
            raise RuntimeError(f"CUDA smoke loaded an external runtime DLL: {path}")


def smoke_environment(data):
    environment = dict(os.environ, ASKYOURFOOTAGE_DATA_DIR=str(data), VIDEO_CLOUD_ENABLED="0",
                       VIDEO_AUTO_INDEX="0", VIDEO_INGEST_REASONING="0", VIDEO_AUDIO_BATCH="0",
                       DEEPSEEK_API_KEY="", VIDEO_MODEL_API_KEY="")
    environment.pop("ASKYOURFOOTAGE_FFMPEG_DIR", None)
    # Exclude developer tooling from PATH for this smoke. The bundle must find its
    # own executables, Python DLLs and libraries with the system directories alone.
    system = Path(os.environ["SystemRoot"])
    environment["PATH"] = os.pathsep.join(map(str, (system / "System32", system, system / "System32" / "WindowsPowerShell" / "v1.0")))
    environment["HF_HUB_OFFLINE"] = "1"
    return environment


def smoke(bundle, data):
    environment = smoke_environment(data)
    completed = subprocess.run([str(bundle / "AskYourFootage.exe"), "--headless-smoke"],
                               cwd=bundle, env=environment, timeout=240,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if completed.returncode:
        raise RuntimeError(f"Packaged smoke failed (exit {completed.returncode}). See {data / 'logs' / 'desktop.log'}")
    receipt = json.loads((data / "logs" / "headless-smoke.json").read_text(encoding="utf-8"))
    if not receipt["frozen"] or Path(receipt["data_dir"]).resolve() != data.resolve():
        raise RuntimeError("Smoke did not use the requested frozen data root")
    for name in ("ffmpeg.exe", "ffprobe.exe"):
        if not Path(receipt["checks"][name]["path"]).is_relative_to(bundle):
            raise RuntimeError(f"Smoke resolved {name} outside the bundle")
    if not (data / "workspaces" / "library.sqlite3").is_file():
        raise RuntimeError("Smoke did not create its isolated workspace")
    # Initialization and listing require no granted recordings or HTTP calls.
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def bridge():
        parameters = StdioServerParameters(command=str(bundle / "AskYourFootage-MCP.exe"), args=["--mcp-stdio"],
                                          cwd=str(data), env={"ASKYOURFOOTAGE_DATA_DIR": str(data),
                                          "VIDEO_MCP_URL": "http://127.0.0.1:9/api", "VIDEO_MCP_RECIPIENT": "",
                                          "VIDEO_MCP_GRANT": str(data / "grants" / "nonexistent.json"),
                                          "PATH": environment["PATH"]})
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                return sorted(tool.name for tool in (await session.list_tools()).tools)

    tools = asyncio.run(asyncio.wait_for(bridge(), 30))
    if tools != ["get_context", "get_evidence", "list_projects", "list_videos", "search_moments"]:
        raise RuntimeError("Packaged MCP bridge has an unexpected tool contract")
    receipt["checks"]["packaged_mcp_stdio"] = tools
    return receipt


def synthetic_speech(data):
    audio = data / "synthetic speech.wav"
    environment = dict(smoke_environment(data), AYF_SMOKE_WAV=str(audio))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$s.SetOutputToWaveFile($env:AYF_SMOKE_WAV); "
                    "$s.Speak('The quick brown fox jumps over the lazy dog. This is a local transcription test.'); "
                    "$s.Dispose()"], env=environment, check=True, timeout=60)
    if not audio.is_file():
        raise RuntimeError("Could not generate synthetic speech for validation")
    return audio


def cuda_smoke(bundle, data, model):
    """Use a disposable spoken fixture and the packaged app in two fresh processes."""
    if model is not None:
        if not all((model / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json")):
            raise RuntimeError(f"Incomplete CUDA smoke model: {model}")
        audio = synthetic_speech(data)

    results = {}
    for name in ("normal", "gpu_disabled"):
        target = data / ("CUDA " + name)
        environment = smoke_environment(target)
        if name == "gpu_disabled":
            environment["CUDA_VISIBLE_DEVICES"] = "-1"
        command = [str(bundle / "AskYourFootage.exe"), "--cuda-smoke"]
        if model is not None:
            command += ["--smoke-model", str(model), "--smoke-audio", str(audio)]
        completed = subprocess.run(command, cwd=bundle, env=environment, timeout=600,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if completed.returncode:
            raise RuntimeError(f"CUDA smoke {name} failed ({completed.returncode}); see {target / 'logs' / 'desktop.log'}")
        receipt = json.loads((target / "logs" / "cuda-smoke.json").read_text(encoding="utf-8"))
        if not receipt["frozen"] or Path(receipt["data_dir"]).resolve() != target.resolve():
            raise RuntimeError("CUDA smoke did not run the frozen app in the isolated data root")
        admitted = receipt["admission"]["audio_device"] == "auto"
        expected = "cuda" if name == "normal" and admitted and receipt["cuda_device_count"] else "cpu"
        if name == "gpu_disabled" and (admitted or receipt["cuda_device_count"]):
            raise RuntimeError("GPU-disabled process did not hide CUDA")
        actual = receipt["transcription"]
        if actual is not None:
            if (actual["metrics"]["device"] != expected or actual["ctranslate2_device"] != expected
                    or actual["evidence_devices"] != [expected] or not actual["text"].strip()):
                raise RuntimeError(f"CUDA smoke {name} expected {expected}; actual result: {actual}")
            expected_text = "the quick brown fox jumps over the lazy dog this is a local transcription test"
            if " ".join(re.findall(r"\w+", actual["text"].casefold())) != expected_text:
                raise RuntimeError(f"CUDA smoke {name} incorrectly transcribed the spoken fixture: {actual['text']}")
        validate_cuda_mappings(receipt["loaded_libraries"], bundle)
        if expected == "cuda" and actual is not None:
            if not {"cublas64_12.dll", "cublasLt64_12.dll"} <= receipt["loaded_libraries"].keys():
                raise RuntimeError("CUDA smoke could not confirm bundled cuBLAS and cuBLASLt were loaded")
        receipt["expected_device"] = expected
        print(f"CUDA smoke {name}: " + (f"{actual['ctranslate2_device']} transcription passed" if actual else "transcription skipped (no smoke model)"), flush=True)
        results[name] = receipt
    return results


def vulkan_smoke(bundle, data, model, fallback_model):
    audio = synthetic_speech(data) if model or fallback_model else None
    cases = [("normal", model, None), ("cpu", model, None)]
    if fallback_model:
        cases.append(("missing-model", None, fallback_model))
    results = {}
    for name, ggml, fallback in cases:
        target = data / ("Vulkan " + name)
        environment = smoke_environment(target)
        environment.pop("VIDEO_WHISPER_CPP_SERVER", None)
        environment["VIDEO_SPEECH_BACKEND"] = "whisper_cpp"
        environment["VIDEO_AUDIO_DEVICE"] = "cpu" if name == "cpu" else "vulkan"
        command = [str(bundle / "AskYourFootage.exe"), "--vulkan-smoke"]
        if ggml:
            command += ["--smoke-model", str(ggml), "--smoke-audio", str(audio)]
        elif fallback:
            command += ["--smoke-fallback-model", str(fallback), "--smoke-audio", str(audio)]
        completed = subprocess.run(command, cwd=bundle, env=environment, timeout=900,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if completed.returncode:
            raise RuntimeError(f"Vulkan smoke {name} failed ({completed.returncode}); see {target / 'logs' / 'desktop.log'}")
        receipt = json.loads((target / "logs" / "vulkan-smoke.json").read_text(encoding="utf-8"))
        if not receipt["frozen"] or Path(receipt["data_dir"]).resolve() != target.resolve():
            raise RuntimeError("Vulkan smoke did not run the frozen app in the isolated data root")
        if not Path(receipt["worker"]).is_relative_to(bundle):
            raise RuntimeError("Vulkan smoke resolved an external whisper.cpp worker")
        actual = receipt["transcription"]
        if actual:
            device = actual["metrics"]["device"]
            if device not in {"cpu", "vulkan"} or actual["evidence_devices"] != [device] or not actual["words"]:
                raise RuntimeError(f"Vulkan smoke returned invalid speech evidence: {actual}")
            if name != "normal" and device != "cpu":
                raise RuntimeError(f"Vulkan smoke {name} did not use CPU")
            if name == "normal" and device == "cpu" and receipt["admission"]["audio_device"] == "vulkan" and not actual["metrics"]["speech_initialization_fallback"]:
                raise RuntimeError("Vulkan GPU fallback was missing an initialization reason")
            normalized = " ".join(re.findall(r"\w+", actual["text"].casefold()))
            if "quick brown fox" not in normalized or "local transcription test" not in normalized:
                raise RuntimeError(f"Vulkan smoke incorrectly transcribed the spoken fixture: {actual['text']}")
        print(f"Vulkan smoke {name}: " + (f"{device} transcription passed" if actual else "transcription skipped (no smoke model)"), flush=True)
        results[name] = receipt
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--cuda-model", type=Path)
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--vulkan-model", type=Path)
    parser.add_argument("--vulkan-fallback-model", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    data = args.data.resolve()
    before = inventory(bundle)
    validate_cuda_inventory(before, args.cuda)
    validate_vulkan_inventory(before, args.vulkan)
    if args.vulkan:
        validate_vulkan_hashes(bundle)
    receipt = smoke(bundle, data)
    print("Frozen headless smoke passed.", flush=True)
    if args.cuda:
        receipt["cuda_smoke"] = cuda_smoke(bundle, data, args.cuda_model.resolve() if args.cuda_model else None)
    if args.vulkan:
        receipt["vulkan_smoke"] = vulkan_smoke(bundle, data,
                                               args.vulkan_model.resolve() if args.vulkan_model else None,
                                               args.vulkan_fallback_model.resolve() if args.vulkan_fallback_model else None)
    after = inventory(bundle)
    if before != after:
        changed = sorted({*before, *after} - {key for key in before.keys() & after.keys() if before[key] == after[key]})
        raise RuntimeError(f"The installation was modified during smoke: {changed[:20]}")
    print(f"Verified {len(after)} bundled files, unchanged during smoke.", flush=True)
    suffix = "-cuda" if args.cuda else "-vulkan" if args.vulkan else ""
    archive = bundle.parent / f"AskYourFootage-{args.version}-win64{suffix}-portable.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as output:
        for relative in after:
            output.write(bundle / relative, f"{bundle.name}/{relative}")
    report = {"bundle_files": len(after), "bundle_bytes": sum(item["size"] for item in after.values()),
              "unchanged_during_smoke": True, "smoke": receipt,
              "portable_zip": {"name": archive.name, "size": archive.stat().st_size, "sha256": sha256(archive)}}
    (bundle.parent / "build-verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["portable_zip"], indent=2), flush=True)


if __name__ == "__main__":
    main()
