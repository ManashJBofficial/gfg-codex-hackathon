[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$inputs = Join-Path $root 'runtime/packaging/inputs'
$revision = 'd1be6fde11ac6e0407606b4e42fe72d34add8037'
$archiveHash = '6be93b881acb415c5a25d0ef85bb6a488099de0296e072e22a66d50f20ec40b9'
$url = "https://codeload.github.com/ggml-org/whisper.cpp/zip/$revision"
$archive = Join-Path $inputs "whisper.cpp-$revision.zip"
$target = Join-Path $inputs 'whisper-vulkan'
$required = @('whisper-server.exe', 'whisper.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-vulkan.dll', 'LICENSE', 'SOURCE.txt')

if ((Test-Path -LiteralPath (Join-Path $target 'SOURCE.txt')) -and
    ((Get-Content -LiteralPath (Join-Path $target 'SOURCE.txt') -Raw).Contains($revision)) -and
    -not @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $target $_) -PathType Leaf) }).Count -and
    (Test-Path -LiteralPath (Join-Path $target 'SHA256SUMS.txt') -PathType Leaf)) {
    $actual = @($required | ForEach-Object { (Get-FileHash -LiteralPath (Join-Path $target $_) -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $_ })
    $expected = @(Get-Content -LiteralPath (Join-Path $target 'SHA256SUMS.txt'))
    if (Compare-Object $actual $expected) { throw "Staged whisper.cpp runtime failed SHA-256 verification: $target" }
    Write-Host "Using staged whisper.cpp Vulkan runtime: $target"
    return
}

$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
if (-not $cmake) { throw 'Vulkan build requires CMake 3.x, Visual Studio 2022 C++ Build Tools and a Vulkan SDK with glslc and SPIRV-Headers.' }
if (-not $env:VULKAN_SDK -or -not (Test-Path -LiteralPath (Join-Path $env:VULKAN_SDK 'Bin/glslc.exe'))) {
    throw 'Vulkan build requires a Vulkan SDK with glslc, headers, import library and SPIRV-Headers. Set VULKAN_SDK.'
}

# Build with Ninja in a short temporary directory. The Visual Studio generator's
# nested vulkan-shaders-gen ExternalProject forwards CMAKE_GENERATOR_INSTANCE
# without quoting paths containing spaces (for example Program Files (x86)),
# and Ninja also keeps object paths below the Windows path-length limit.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$visualStudio = if (Test-Path -LiteralPath $vswhere) {
    & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
        Select-Object -First 1
}
if (-not $visualStudio) { throw 'Vulkan build requires Visual Studio 2022 Build Tools with the x64 C++ compiler.' }
$vcvars = Join-Path $visualStudio 'VC/Auxiliary/Build/vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvars -PathType Leaf)) { throw "Visual Studio x64 build environment was not found: $vcvars" }
$ninja = Join-Path $visualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
if (-not (Test-Path -LiteralPath $ninja -PathType Leaf)) {
    $ninjaCommand = Get-Command ninja.exe -ErrorAction SilentlyContinue
    if (-not $ninjaCommand) { throw 'Vulkan build requires Ninja (normally included with Visual Studio C++ Build Tools).' }
    $ninja = $ninjaCommand.Source
}

New-Item -ItemType Directory -Force $inputs | Out-Null
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
    $partial = "$archive.partial-$([guid]::NewGuid().ToString('N'))"
    Invoke-WebRequest -Uri $url -OutFile $partial
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant() -ne $archiveHash) {
        throw 'Pinned whisper.cpp source download failed SHA-256 verification.'
    }
    Move-Item -LiteralPath $partial -Destination $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $archiveHash) {
    throw "Pinned whisper.cpp source archive failed SHA-256 verification: $archive"
}

if (Test-Path -LiteralPath $target) {
    throw "An incomplete or incompatible staged runtime already exists at $target. Preserve or move it before retrying."
}
$shortRoot = Join-Path $env:LOCALAPPDATA 'Temp'
if (-not (Test-Path -LiteralPath $shortRoot -PathType Container)) { $shortRoot = $env:TEMP }
$work = Join-Path $shortRoot ("wv-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force $work | Out-Null
try {
    Expand-Archive -LiteralPath $archive -DestinationPath $work
    $source = Join-Path $work "whisper.cpp-$revision"
    $build = Join-Path $work 'b'
    $batch = Join-Path $work 'build.cmd'
    $ninjaPath = $ninja -replace '\\', '/'
    @"
@echo off
call "$vcvars"
if errorlevel 1 exit /b 1
set "VULKAN_SDK=$env:VULKAN_SDK"
"$($cmake.Source)" -S "$source" -B "$build" -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninjaPath" -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_IS_DEV=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_SERVER=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF "-DCMAKE_PREFIX_PATH=$env:VULKAN_SDK"
if errorlevel 1 exit /b 1
"$($cmake.Source)" --build "$build" --parallel 4 --target whisper-server ggml-vulkan ggml-cpu
"@ | Set-Content -LiteralPath $batch -Encoding ASCII
    & cmd.exe /d /c "`"$batch`""
    if ($LASTEXITCODE -ne 0) { throw "Vulkan whisper.cpp build failed with exit code $LASTEXITCODE. Work folder: $work" }
    $bin = Join-Path $build 'bin'
    $staged = Join-Path $work 'staged'
    New-Item -ItemType Directory -Force $staged | Out-Null
    foreach ($file in $required | Where-Object { $_ -notin 'LICENSE', 'SOURCE.txt' }) {
        Copy-Item -LiteralPath (Join-Path $bin $file) -Destination $staged
    }
    Copy-Item -LiteralPath (Join-Path $source 'LICENSE') -Destination $staged
    $additionalCopyright = @"

The MIT license above also applies to the following components bundled with the worker:
cpp-httplib 0.20.0: Copyright (c) 2025 Yuji Hirose. All rights reserved.
JSON for Modern C++ 3.11.2: Copyright (c) 2013-2022 Niels Lohmann.
The upstream stb and miniaudio components are available under their public domain terms.
"@
    Add-Content -LiteralPath (Join-Path $staged 'LICENSE') -Value $additionalCopyright -Encoding UTF8
    @"
whisper.cpp v1.9.5 (MIT)
Source: $url
Commit: $revision
Source archive SHA-256: $archiveHash
Windows x64 Release, GGML Vulkan and CPU dynamic backends, AVX2, CUDA disabled.
Vulkan compute shaders are compiled into ggml-vulkan.dll. The Vulkan loader is supplied by the GPU driver.
"@ | Set-Content -LiteralPath (Join-Path $staged 'SOURCE.txt') -Encoding UTF8
    $required | ForEach-Object { (Get-FileHash -LiteralPath (Join-Path $staged $_) -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $_ } |
        Set-Content -LiteralPath (Join-Path $staged 'SHA256SUMS.txt') -Encoding ASCII
    Move-Item -LiteralPath $staged -Destination $target
} finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
}
Write-Host "Staged whisper.cpp Vulkan runtime: $target"
