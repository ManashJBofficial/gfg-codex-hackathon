param(
    [ValidateRange(1024, 65535)][int]$Port = 8000,
    [string]$Database,
    [switch]$Reload
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    if (-not (Test-Path $python -PathType Leaf)) {
        throw "The isolated environment is missing. Run .\Setup.ps1 first."
    }
    if ($Database) {
        $resolved = if ([IO.Path]::IsPathRooted($Database)) { $Database } else { Join-Path $root $Database }
        $env:VIDEO_DB = [IO.Path]::GetFullPath($resolved)
    }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    if (-not $env:VIDEO_RESEARCH_DIR) {
        $env:VIDEO_RESEARCH_DIR = Join-Path $root 'backend/primitives'
    }
    if (-not $env:VIDEO_CLIP_CACHE -and (Test-Path (Join-Path $root 'models/clip'))) {
        $env:VIDEO_CLIP_CACHE = Join-Path $root 'models/clip'
    }
    if (-not $env:VIDEO_WHISPER_DIR -and (Test-Path (Join-Path $root 'models/whisper/model.bin'))) {
        $env:VIDEO_WHISPER_DIR = Join-Path $root 'models/whisper'
    }
    if (-not $env:VIDEO_WHISPER_DIR) {
        $approved = Join-Path $env:USERPROFILE '.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120'
        if (Test-Path (Join-Path $approved 'model.bin')) {
            $env:VIDEO_WHISPER_DIR = $approved
        }
    }
    if (-not $env:VIDEO_WHISPER_DIR -and (Test-Path (Join-Path $root 'models/whisper/large-v3-turbo/model.bin'))) {
        $env:VIDEO_WHISPER_DIR = Join-Path $root 'models/whisper/large-v3-turbo'
    }
    $server = @('-B', '-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', $Port)
    if ($Reload) { $server += @('--reload', '--reload-dir', (Join-Path $root 'backend')) }
    & $python @server
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
