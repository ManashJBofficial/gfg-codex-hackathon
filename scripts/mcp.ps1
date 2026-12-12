$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root '.venv/Scripts/python.exe'
    if (-not (Test-Path $python -PathType Leaf)) {
        throw "The isolated environment is missing. Run .\Setup.ps1 first."
    }
    & $python -B (Join-Path $PSScriptRoot 'mcp_stdio.py')
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
