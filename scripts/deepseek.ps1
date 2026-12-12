param(
    [ValidateRange(1024, 65535)][int]$Port = 8000,
    [string]$Database,
    [switch]$AutoIndex,
    [switch]$EnableCloud
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if ($EnableCloud) {
        $env:VIDEO_CLOUD_ENABLED = '1'
        $env:VIDEO_CLOUD_MODALITIES = 'frames,context,transcripts'
        $env:VIDEO_INGEST_REASONING = '1'
    }
    if ($env:VIDEO_CLOUD_ENABLED -eq '1' -and -not $env:DEEPSEEK_API_KEY) {
        $file = Join-Path $root '.env'
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            $entry = Select-String -LiteralPath $file -Pattern '^\s*(?:export\s+)?DEEPSEEK_API_KEY\s*=' |
                Select-Object -First 1
            if ($entry) {
                $env:DEEPSEEK_API_KEY = ($entry.Line -split '=', 2)[1].Trim().Trim([char[]]@('"', "'"))
            }
        }
    }
    if ($env:VIDEO_CLOUD_ENABLED -eq '1' -and -not $env:DEEPSEEK_API_KEY) {
        throw 'Set DEEPSEEK_API_KEY in the environment or the repository .env file.'
    }
    $env:VIDEO_MODEL_PROVIDER = 'deepseek'
    $env:VIDEO_AUTO_INDEX = if ($AutoIndex) { '1' } else { '0' }
    if (-not $AutoIndex) {
        $env:VIDEO_CHANGE_SECONDS = '0.5'
        $env:VIDEO_CHANGE_THRESHOLD = '0.26'
    }
    & (Join-Path $PSScriptRoot 'backend.ps1') -Port $Port -Database $Database
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
