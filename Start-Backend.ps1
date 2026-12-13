param(
    [ValidateRange(1024, 65535)][int]$Port = 4281,
    [string]$Database = 'runtime/workspaces/library.sqlite3',
    [switch]$Reload
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'scripts/startup_ports.ps1')
Assert-LoopbackPortAvailable $Port
$env:VIDEO_SERVE_FRONTEND = '0'
Write-Host "AskYourFootage API: http://127.0.0.1:$Port"
& (Join-Path $PSScriptRoot 'scripts/backend.ps1') -Port $Port -Database $Database -Reload:$Reload
exit $LASTEXITCODE
