param(
    [Alias('Port')][ValidateRange(1024, 65535)][int]$BackendPort = 4281,
    [ValidateRange(1024, 65535)][int]$FrontendPort = 4280,
    [ValidateSet('library', 'series', 'roundtable')][string]$Catalog = 'library',
    [string]$Database,
    [switch]$Reload,
    [switch]$Preview,
    [switch]$BackendOnly
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Database) { $Database = "runtime/workspaces/$Catalog.sqlite3" }
if ($BackendOnly) {
    & (Join-Path $root 'Start-Backend.ps1') -Port $BackendPort -Database $Database -Reload:$Reload
    exit $LASTEXITCODE
}
if ($BackendPort -eq $FrontendPort) { throw 'Frontend and backend ports must differ.' }
. (Join-Path $root 'scripts/startup_ports.ps1')
Assert-LoopbackPortAvailable $BackendPort
Assert-LoopbackPortAvailable $FrontendPort
$python = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Run .\Setup.ps1 before starting AskYourFootage.' }
$options = @('-B', (Join-Path $root 'scripts/start_services.py'), "$BackendPort", "$FrontendPort", $Database)
if ($Reload) { $options += '--reload' }
if ($Preview) { $options += '--preview' }
& $python @options
exit $LASTEXITCODE
