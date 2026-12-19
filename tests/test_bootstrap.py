import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


ROOT = Path(__file__).resolve().parents[1]


@skipUnless(shutil.which("powershell.exe"), "Windows PowerShell is required")
class BootstrapTests(TestCase):
    def test_setup_hash_tracks_frontend_and_requirement_inputs(self):
        with TemporaryDirectory(prefix="bootstrap path with spaces ") as directory:
            # Load the hash functions by parsing the script. Do not run onboarding.
            result = subprocess.run([
                "powershell.exe", "-NoProfile", "-Command", r"""
$ErrorActionPreference = 'Stop'
$tokens = $null
$errorsFound = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:AYF_BOOTSTRAP_SCRIPT, [ref]$tokens, [ref]$errorsFound)
if ($errorsFound) { throw ($errorsFound | Out-String) }
foreach ($name in @('Get-Sha256Text', 'Get-SetupHash')) {
    $definition = $ast.Find({param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name
    }, $true)
    . ([scriptblock]::Create($definition.Extent.Text))
}
$repo = $env:AYF_BOOTSTRAP_FIXTURE
$hash = Get-SetupHash $repo
if ($hash -notmatch '^v2:[a-f0-9]{64}$') { throw 'Legacy hash format' }
if ((Get-SetupHash $repo) -ne $hash) { throw 'Missing paths produced an unstable hash' }
foreach ($file in @('requirements.txt', 'requirements-mcp.txt', 'requirements-gpu.txt',
        'requirements.lock', 'frontend/package.json', 'frontend/package-lock.json',
        'frontend/vite.config.ts', 'frontend/tsconfig.json', 'frontend/tsconfig.app.json',
        'frontend/index.html', 'frontend/src/nested/App.tsx', 'frontend/public/icon.svg')) {
    $path = Join-Path $repo $file
    New-Item -ItemType Directory -Force (Split-Path -Parent $path) | Out-Null
    $before = Get-SetupHash $repo
    Set-Content -LiteralPath $path -Value 'first'
    $added = Get-SetupHash $repo
    if ($added -eq $before) { throw "Adding $file did not change the hash" }
    if ((Get-SetupHash $repo) -ne $added) { throw "Unstable hash for $file" }
    Set-Content -LiteralPath $path -Value 'second'
    $edited = Get-SetupHash $repo
    if ($edited -eq $added) { throw "Editing $file did not change the hash" }
    Remove-Item -LiteralPath $path
    if ((Get-SetupHash $repo) -ne $before) { throw "Removing $file did not restore the hash" }
}
$root = $repo
$startScript = Join-Path $root 'Start.ps1'
$startCall = $ast.Find({param($node)
    $node -is [System.Management.Automation.Language.CommandAst] -and
    $node.GetCommandName() -eq 'Start-Process' -and $node.Extent.Text -like '*-ArgumentList*'
}, $true)
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, [switch]$NoNewWindow, [switch]$PassThru)
    if ($ArgumentList[4] -ne ('"{0}"' -f $startScript)) { throw 'Start.ps1 path is unquoted' }
}
. ([scriptblock]::Create($startCall.Extent.Text))
"""], cwd=ROOT, env=dict(os.environ,
                                         AYF_BOOTSTRAP_SCRIPT=str(ROOT / "scripts" / "bootstrap.ps1"),
                                         AYF_BOOTSTRAP_FIXTURE=directory),
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
