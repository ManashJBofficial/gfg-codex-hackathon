param(
    [ValidateRange(1024, 65535)][int]$Port = 8000,
    [ValidateSet('library', 'series', 'roundtable')][string]$Catalog = 'library',
    [string]$Database
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    if (-not (Test-Path $python -PathType Leaf)) {
        throw 'Run .\Setup.ps1 before starting AskYourFootage.'
    }
    $dist = if ($env:VIDEO_DIST_DIR) { $env:VIDEO_DIST_DIR } else { Join-Path $root 'frontend/dist' }
    if (-not (Test-Path (Join-Path $dist 'index.html'))) {
        throw 'The frontend is not built. Run .\Setup.ps1 (or npm ci; npm run build in frontend).'
    }
    if (-not $Database) {
        $Database = Join-Path $root "runtime/workspaces/$Catalog.sqlite3"
    }
    if (-not [IO.Path]::IsPathRooted($Database)) {
        $Database = Join-Path $root $Database
    }
    $env:VIDEO_DB = [IO.Path]::GetFullPath($Database)
    if (-not $env:VIDEO_RESEARCH_DIR) {
        $env:VIDEO_RESEARCH_DIR = Join-Path $root 'backend/primitives'
    }
    if (-not $env:VIDEO_DIST_DIR) {
        $env:VIDEO_DIST_DIR = $dist
    }
    if (-not $env:VIDEO_CLIP_CACHE -and (Test-Path (Join-Path $root 'models/clip'))) {
        $env:VIDEO_CLIP_CACHE = Join-Path $root 'models/clip'
    }
    if (-not $env:VIDEO_WHISPER_DIR -and (Test-Path (Join-Path $root 'models/whisper/model.bin'))) {
        $env:VIDEO_WHISPER_DIR = Join-Path $root 'models/whisper'
    }
    Write-Host "Starting AskYourFootage on http://127.0.0.1:$Port"
    Write-Host "Database: $env:VIDEO_DB"
    & (Join-Path $PSScriptRoot 'scripts/backend.ps1') -Port $Port -Database $env:VIDEO_DB
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
