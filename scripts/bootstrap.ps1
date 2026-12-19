$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = (@($machine, $user) | Where-Object { $_ }) -join ';'
}

function Test-Python314 {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { return $false }
    & py -3.14 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 14) else 1)" 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Test-Node {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) { return $false }
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { return $false }
    $raw = (& node --version 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $raw) { return $false }
    if ($raw -notmatch '^v?(\d+)\.(\d+)') { return $false }
    $major = [int]$matches[1]
    $minor = [int]$matches[2]
    if ($major -eq 20) { return $minor -ge 19 }
    if ($major -eq 22) { return $minor -ge 12 }
    return $major -gt 22
}

function Test-Ffmpeg {
    return [bool](Get-Command ffmpeg -ErrorAction SilentlyContinue) -and [bool](Get-Command ffprobe -ErrorAction SilentlyContinue)
}

function Install-WingetPackage {
    param([string]$Name, [string]$Id, [string]$ManualHint)
    Write-Host "$Name was not found."
    $answer = Read-Host "Install $Name with winget now? [y/N]"
    if ($answer -notmatch '^(?i)y(es)?$') {
        throw "$Name is required. Fix: $ManualHint"
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is not available to install $Name. Fix: $ManualHint"
    }
    Write-Host "Installing $Name with winget ($Id). This can take a few minutes..."
    & winget install --id $Id -e --source winget --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) {
        throw "winget could not install $Name (exit code $LASTEXITCODE). Fix: $ManualHint"
    }
    Update-SessionPath
}

function Get-Sha256Text {
    param([string]$Text)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text)
        return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Get-SetupHash {
    param([string]$RepositoryRoot)
    $prefix = [System.IO.Path]::GetFullPath($RepositoryRoot).TrimEnd('\', '/') + '\'
    $files = @('requirements.txt', 'requirements-mcp.txt', 'requirements-gpu.txt', 'requirements.lock',
        'frontend/package.json', 'frontend/package-lock.json', 'frontend/index.html')
    $frontend = Join-Path $RepositoryRoot 'frontend'
    if (Test-Path -LiteralPath $frontend -PathType Container) {
        $files += @(Get-ChildItem -LiteralPath $frontend -File -Force |
            Where-Object { $_.Name -like 'vite.config.*' -or $_.Name -like 'tsconfig*.json' } |
            ForEach-Object { 'frontend/' + $_.Name })
    }
    foreach ($directory in @('frontend/src', 'frontend/public')) {
        $path = Join-Path $RepositoryRoot $directory
        if (Test-Path -LiteralPath $path -PathType Container) {
            $files += @(Get-ChildItem -LiteralPath $path -File -Recurse -Force |
                ForEach-Object { $_.FullName.Substring($prefix.Length).Replace('\', '/') })
        }
        $files += $directory
    }
    $parts = foreach ($file in $files) {
        $path = Join-Path $RepositoryRoot $file
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        } elseif (Test-Path -LiteralPath $path -PathType Container) {
            $hash = 'directory'
        } else {
            $hash = 'missing'
        }
        $file + ':' + $hash
    }
    return 'v2:' + (Get-Sha256Text (($parts | Sort-Object) -join "`n"))
}

function Test-BackendReady {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:4281/api/system/capabilities' -TimeoutSec 2
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

try {
    Write-Host "AskYourFootage first-time setup" -ForegroundColor Cyan
    Write-Host "Repository: $root"
    Write-Host "[1/4] Checking Python 3.14, Node.js 20.19+/22.12+ and FFmpeg/FFprobe..."

    if (-not (Test-Python314)) {
        Install-WingetPackage -Name 'Python 3.14' -Id 'Python.Python.3.14' `
            -ManualHint 'Install Python 3.14 from https://www.python.org/downloads/ (include the py launcher), then run start.cmd again.'
        Update-SessionPath
        if (-not (Test-Python314)) {
            throw "Python 3.14 is still not available after installation. Fix: close this window, open a new one and run start.cmd again, or install Python 3.14 from https://www.python.org/downloads/."
        }
    }
    Write-Host "Python 3.14 found."

    if (-not (Test-Node)) {
        Install-WingetPackage -Name 'Node.js LTS (20.19+ or 22.12+)' -Id 'OpenJS.NodeJS.LTS' `
            -ManualHint 'Install Node.js 20.19+ or 22.12+ from https://nodejs.org/en/download, then run start.cmd again.'
        Update-SessionPath
        if (-not (Test-Node)) {
            throw "Node.js 20.19+ or 22.12+ is still not available after installation. Fix: close this window, open a new one and run start.cmd again, or install it from https://nodejs.org/en/download."
        }
    }
    Write-Host "Node.js and npm found."

    if (-not (Test-Ffmpeg)) {
        Install-WingetPackage -Name 'FFmpeg and FFprobe' -Id 'Gyan.FFmpeg' `
            -ManualHint 'Install FFmpeg from https://www.gyan.dev/ffmpeg/builds/ and add its bin folder to PATH, or run winget install --id Gyan.FFmpeg -e, then run start.cmd again.'
        Update-SessionPath
        if (-not (Test-Ffmpeg)) {
            throw "FFmpeg and FFprobe are still not available after installation. Fix: close this window, open a new one and run start.cmd again, or add FFmpeg's bin folder to PATH."
        }
    }
    Write-Host "FFmpeg and FFprobe found."

    Write-Host "[2/4] Checking the local Python and frontend environment..."
    $pythonExe = Join-Path $root '.venv/Scripts/python.exe'
    $nodeModules = Join-Path $root 'frontend/node_modules'
    $distIndex = Join-Path $root 'frontend/dist/index.html'
    $hashFile = Join-Path $root 'runtime/setup-requirements.sha256'
    $setupHash = Get-SetupHash $root
    $setupReason = $null
    if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
        $setupReason = 'Python environment is missing'
    } elseif (-not (Test-Path -LiteralPath $nodeModules -PathType Container)) {
        $setupReason = 'frontend dependencies are missing'
    } elseif (-not (Test-Path -LiteralPath $distIndex -PathType Leaf)) {
        $setupReason = 'frontend build is missing'
    } else {
        $storedHash = ''
        if (Test-Path -LiteralPath $hashFile -PathType Leaf) {
            $storedHash = (Get-Content -LiteralPath $hashFile -Raw).Trim()
        }
        if ($storedHash -ne $setupHash) {
            $setupReason = 'setup inputs changed'
        }
    }

    if ($setupReason) {
        Write-Host "Preparing the app ($setupReason). This can take a few minutes on first run..."
        $setupScript = Join-Path $root 'Setup.ps1'
        $global:LASTEXITCODE = 0
        if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
            Write-Host 'NVIDIA GPU detected; enabling optional CUDA dependencies.'
            & $setupScript -Cuda
        } else {
            & $setupScript
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Setup.ps1 failed (exit code $LASTEXITCODE). Fix: check your internet connection and the error above, then run start.cmd again."
        }
        New-Item -ItemType Directory -Force (Split-Path -Parent $hashFile) | Out-Null
        Set-Content -LiteralPath $hashFile -Value $setupHash -NoNewline
        Write-Host 'Environment setup complete.'
    } else {
        Write-Host 'Environment is already ready; skipping setup.'
    }

    Write-Host "[3/4] Starting AskYourFootage..."
    $startScript = Join-Path $root 'Start.ps1'
    $service = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"{0}"' -f $startScript), '-Preview') `
        -WorkingDirectory $root -NoNewWindow -PassThru
    $deadline = (Get-Date).AddSeconds(120)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($service.HasExited) {
            $exitCode = $service.ExitCode
            throw "Start.ps1 stopped before the backend answered (exit code $exitCode). Fix: run .\Start.ps1 -Preview in PowerShell to see the error; make sure ports 4280 and 4281 are free."
        }
        if (Test-BackendReady) {
            $ready = $true
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        try { Stop-Process -Id $service.Id -Force -ErrorAction SilentlyContinue } catch {}
        throw 'The backend did not answer within 120 seconds. Fix: run .\Start.ps1 -Preview in PowerShell to see the startup error; make sure ports 4280 and 4281 are free.'
    }

    Write-Host "[4/4] Workspace is ready. Opening http://127.0.0.1:4280 ..."
    Start-Process 'http://127.0.0.1:4280'
    Write-Host 'Keep this window open while using AskYourFootage. Press Ctrl+C to stop.'
    $service.WaitForExit()
    if ($service.ExitCode -ne 0) {
        throw "Start.ps1 stopped with exit code $($service.ExitCode). Fix: run .\Start.ps1 -Preview in PowerShell to see the error."
    }
    exit 0
} catch {
    Write-Host ''
    Write-Host ("Could not finish onboarding: " + $_.Exception.Message) -ForegroundColor Red
    Write-Host 'Your downloaded files and workspace are kept. Fix the issue above, then run start.cmd again.' -ForegroundColor Yellow
    exit 1
}
