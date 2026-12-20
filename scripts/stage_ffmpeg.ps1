[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$inputs = Join-Path $root 'runtime/packaging/inputs'
$archive = Join-Path $inputs 'ffmpeg-9.1-essentials_build.zip'
$checksum = 'b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd'
$url = 'https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip'
New-Item -ItemType Directory -Force $inputs | Out-Null
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
    & curl.exe --fail --location --retry 2 --output "$archive.partial" $url
    if ($LASTEXITCODE -ne 0) { throw 'FFmpeg download failed. Retry stage_ffmpeg.ps1.' }
    Move-Item -LiteralPath "$archive.partial" -Destination $archive
}
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checksum) {
    throw "FFmpeg archive SHA-256 mismatch: $archive. Replace it with the verified archive before continuing."
}
$stage = Join-Path $inputs 'ffmpeg'
New-Item -ItemType Directory -Force $stage | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($archive)
try {
    foreach ($name in @('ffmpeg.exe', 'ffprobe.exe', 'LICENSE', 'README.txt')) {
        $matches = @($zip.Entries | Where-Object { $_.Name -eq $name })
        if ($matches.Count -ne 1) { throw "Expected exactly one $name in the archive." }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($matches[0], (Join-Path $stage $name), $true)
    }
} finally { $zip.Dispose() }
@"
FFmpeg 9.1 Windows x64 essentials static build by Gyan Doshi.
Binary archive: $url
SHA-256: $checksum
Corresponding FFmpeg revision: https://github.com/FFmpeg/FFmpeg/commit/74e4393595
Build information and linked libraries: https://www.gyan.dev/ffmpeg/builds/#libraries
Release: https://github.com/GyanD/codexffmpeg/releases/tag/9.1
License information: https://ffmpeg.org/legal.html
The original distributor's LICENSE and README are included. When distributing the binaries, provide the corresponding source and applicable notices for the FFmpeg build and linked components.
"@ | Set-Content -LiteralPath (Join-Path $stage 'SOURCE.txt') -Encoding UTF8
$version = & (Join-Path $stage 'ffmpeg.exe') -version
if ($LASTEXITCODE -ne 0) { throw 'Staged ffmpeg could not run.' }
$version | Select-Object -First 1
$version = & (Join-Path $stage 'ffprobe.exe') -version
if ($LASTEXITCODE -ne 0) { throw 'Staged ffprobe could not run.' }
$version | Select-Object -First 1
Write-Host "Verified FFmpeg staged in $stage"
