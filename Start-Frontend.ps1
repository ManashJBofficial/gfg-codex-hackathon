param(
    [ValidateRange(1024, 65535)][int]$Port = 4280,
    [ValidateRange(1024, 65535)][int]$BackendPort = 4281,
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
if ($Port -eq $BackendPort) { throw 'Frontend and backend ports must differ.' }
. (Join-Path $PSScriptRoot 'scripts/startup_ports.ps1')
Assert-LoopbackPortAvailable $Port
$frontend = Join-Path $PSScriptRoot 'frontend'
$vite = Join-Path $frontend 'node_modules/vite/bin/vite.js'
if (-not (Test-Path -LiteralPath $vite -PathType Leaf)) { throw 'Frontend dependencies are missing. Run .\Setup.ps1.' }
if ($Preview -and -not (Test-Path -LiteralPath (Join-Path $frontend 'dist/index.html') -PathType Leaf)) {
    throw 'Build the frontend before using -Preview.'
}
$env:ASKYOURFOOTAGE_API_URL = "http://127.0.0.1:$BackendPort"
$argsForVite = @('--port', "$Port", '--strictPort')
if ($Preview) { $argsForVite = @('preview') + $argsForVite }
Push-Location $frontend
try {
    & node $vite @argsForVite
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
