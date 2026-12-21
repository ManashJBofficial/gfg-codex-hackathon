# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import os
import runpy
from importlib.util import find_spec
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

root = Path(SPECPATH).resolve().parents[1]
inputs = root / 'runtime' / 'packaging' / 'inputs'
frontend = root / 'frontend' / 'dist'
ffmpeg = inputs / 'ffmpeg'
docs = inputs / 'api-docs'
for path in (frontend / 'index.html', ffmpeg / 'ffmpeg.exe', ffmpeg / 'ffprobe.exe',
             ffmpeg / 'LICENSE', ffmpeg / 'SOURCE.txt', docs / 'swagger-ui-bundle.js',
             inputs / 'app.ico', inputs / 'version.txt'):
    if not path.is_file():
        raise SystemExit(f'Missing build input: {path}. Run scripts/build_windows.ps1.')

datas = [(str(frontend / 'index.html'), 'frontend/dist'), (str(frontend / 'assets'), 'frontend/dist/assets'),
         (str(frontend / 'askyourfootage-mark.svg'), 'frontend/dist'), (str(root / 'backend' / 'schema.sql'), 'backend'),
         (str(root / 'scripts' / 'select_recordings.ps1'), 'scripts'),
         (str(root / 'scripts' / 'windows_ocr_pipe.ps1'), 'scripts'),
         (str(docs), 'resources/api-docs'),
         (str(ffmpeg / 'LICENSE'), 'resources/ffmpeg'), (str(ffmpeg / 'README.txt'), 'resources/ffmpeg'),
         (str(ffmpeg / 'SOURCE.txt'), 'resources/ffmpeg'),
         (str(inputs / 'FRONTEND-LICENSES.txt'), 'release-docs'),
         (str(root / 'README.md'), 'release-docs'),
         (str(root / 'packaging' / 'windows' / 'THIRD_PARTY_NOTICES.md'), 'release-docs')]
binaries = []
cuda = os.environ.get('ASKYOURFOOTAGE_BUILD_VARIANT') == 'cuda'
vulkan = os.environ.get('ASKYOURFOOTAGE_BUILD_VARIANT') == 'vulkan'
if cuda:
    cuda_data_files = runpy.run_path(str(root / 'packaging' / 'windows' / 'cuda_libraries.py'))['cuda_data_files']
    cuda_files = cuda_data_files(root)
# These are independently executed static programs, so copy them as data. This
# avoids PyInstaller attempting to treat their internal libraries as Python DLLs.
datas += [(str(ffmpeg / name), 'resources/ffmpeg') for name in ('ffmpeg.exe', 'ffprobe.exe')]
hidden = ['uvicorn.loops.asyncio', 'uvicorn.protocols.http.h11_impl', 'uvicorn.lifespan.on',
          'webview.platforms.winforms', 'webview.platforms.edgechromium', 'clr',
          'src.clock_audio', 'src.clock_video', 'src.hardware_video', 'src.media', 'src.pipeline',
          'src.retrieval', 'src.speech', 'src.store']

def runtime_module(name):
    parts = name.split('.')
    if any(part in {'tests', 'test', 'testing', 'examples', 'benchmarks', 'cli', '__pyinstaller'} for part in parts):
        return False
    if name.startswith('webview.platforms.') and parts[2] not in {'winforms', 'edgechromium', 'mshtml'}:
        return False
    return not name.startswith('huggingface_hub.inference._mcp')

for package in ('fastembed', 'huggingface_hub', 'faster_whisper', 'tokenizers', 'ctranslate2', 'hf_xet', 'webview'):
    if find_spec(package):
        hidden += collect_submodules(package, filter=runtime_module, on_error='warn once')
        datas += collect_data_files(package, excludes=['**/tests/**', '**/test/**', '**/examples/**'])
for package in ('onnxruntime', 'ctranslate2', 'av', 'tokenizers', 'hf_xet', 'webview', 'pythonnet', 'clr_loader'):
    if find_spec(package):
        binaries += collect_dynamic_libs(package)
        if package in ('pythonnet', 'clr_loader'):
            datas += collect_data_files(package)
for distribution in ('fastembed', 'faster-whisper', 'huggingface-hub', 'onnxruntime', 'av', 'numpy',
                     'tokenizers', 'ctranslate2', 'pywebview', 'fastapi', 'uvicorn', 'mcp', 'filelock'):
    datas += copy_metadata(distribution, recursive=True)

a = Analysis([str(root / 'packaging' / 'desktop.py')],
             pathex=[str(root), str(root / 'backend' / 'primitives')],
             binaries=binaries, datas=datas, hiddenimports=hidden,
             excludes=['tests', 'pytest', 'unittest', 'IPython', 'torch', 'tensorflow', 'nvidia',
                       'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'gi', 'cefpython3'],
             module_collection_mode={'src': 'py'}, noarchive=False)

# Hooks can collect bytecode caches sitting alongside a dependency's licenses.
# Keep only runtime files and license texts; never ship those development caches.
def shipped(entry):
    destination = Path(entry[0])
    return not any(part.casefold() in {'__pycache__', 'tests', 'test', 'node_modules', '.venv'} for part in destination.parts)

a.datas = [entry for entry in a.datas if shipped(entry)]
a.binaries = [entry for entry in a.binaries if shipped(entry)]
if cuda:
    # CTranslate2's wheel eagerly loads its cuDNN loader. The validated CUDA
    # Whisper path uses cuBLAS/cuBLASLt and does not require cuDNN.
    a.binaries = [entry for entry in a.binaries
                  if Path(entry[0]).as_posix() != 'ctranslate2/cudnn64_9.dll']
    a.datas = [entry for entry in a.datas
               if Path(entry[0]).as_posix() != 'ctranslate2/cudnn64_9.dll']
    # Append after Analysis to prevent binary reclassification from searching
    # the build machine for CUDA dependencies and copying duplicate DLLs.
    a.datas += [(str(Path(directory) / Path(source).name), source, 'DATA')
                for source, directory in cuda_files]
if vulkan:
    # The native worker and its dynamic backends are loaded independently of Python.
    # Omit the unused cuDNN loader as well as CUDA libraries from this variant.
    a.binaries = [entry for entry in a.binaries if Path(entry[0]).as_posix() != 'ctranslate2/cudnn64_9.dll']
    a.datas = [entry for entry in a.datas if Path(entry[0]).as_posix() != 'ctranslate2/cudnn64_9.dll']
    runtime = inputs / 'whisper-vulkan'
    for name in ('whisper-server.exe', 'whisper.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll',
                 'ggml-vulkan.dll', 'LICENSE', 'SOURCE.txt', 'SHA256SUMS.txt'):
        file = runtime / name
        if not file.is_file():
            raise SystemExit(f'Missing Vulkan runtime input: {file}')
        a.datas.append((f'resources/whisper-vulkan/{name}', str(file), 'DATA'))

# Only the vendored runtime primitives require physical Python sources for their
# existing import provenance and content hashes. The application itself is frozen.
pyz = PYZ(a.pure)
desktop = EXE(pyz, a.scripts, [], exclude_binaries=True, name='AskYourFootage',
              console=False, icon=str(inputs / 'app.ico'), version=str(inputs / 'version.txt'), upx=False)
mcp = EXE(pyz, a.scripts, [], exclude_binaries=True, name='AskYourFootage-MCP',
          console=True, icon=str(inputs / 'app.ico'), version=str(inputs / 'version.txt'), upx=False)
coll = COLLECT(desktop, mcp, a.binaries, a.datas, strip=False, upx=False,
               name='AskYourFootage CUDA' if cuda else 'AskYourFootage Vulkan' if vulkan else 'AskYourFootage')
