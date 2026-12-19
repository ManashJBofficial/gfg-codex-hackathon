param(
    [switch]$Cuda,
    [switch]$DownloadModels,
    [switch]$SkipMcp,
    [switch]$SkipFrontend
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Push-Location $root
try {
    Write-Host "AskYourFootage setup: $root"

    $cache = Join-Path $root 'runtime/cache'
    foreach ($folder in @('pip','huggingface','npm','temp')) {
        New-Item -ItemType Directory -Force (Join-Path $cache $folder) | Out-Null
    }
    $env:PIP_CACHE_DIR = Join-Path $cache 'pip'
    $env:HF_HOME = Join-Path $cache 'huggingface'
    $env:TEMP = Join-Path $cache 'temp'
    $env:TMP = $env:TEMP

    $python = Join-Path $root '.venv/Scripts/python.exe'
    if (-not (Test-Path $python -PathType Leaf)) {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) { throw 'Python 3.14 is required. Install it from python.org or the Microsoft Store.' }
        Write-Host 'Creating isolated virtual environment (.venv)...'
        & py -3.14 -m venv (Join-Path $root '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.14 virtual environment.' }
    }

    $version = & $python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))"
    if ($version -ne '3.14') {
        Write-Warning "The virtual environment uses Python $version; this repository is validated on Python 3.14."
    }

    Write-Host 'Installing Python dependencies...'
    & $python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }
    & $python -m pip install -r (Join-Path $root 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Core dependency installation failed.' }
    if (-not $SkipMcp) {
        & $python -m pip install -r (Join-Path $root 'requirements-mcp.txt')
        if ($LASTEXITCODE -ne 0) { throw 'MCP dependency installation failed.' }
    }
    if ($Cuda) {
        & $python -m pip install -r (Join-Path $root 'requirements-gpu.txt')
        if ($LASTEXITCODE -ne 0) { throw 'Optional GPU dependency installation failed.' }
    }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'pip reported a dependency conflict.' }

    $ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
    $ffprobe = Get-Command ffprobe -ErrorAction SilentlyContinue
    if (-not $ffmpeg -or -not $ffprobe) {
        throw 'FFmpeg and FFprobe must be available on PATH. Install Gyan.FFmpeg with winget: winget install --id Gyan.FFmpeg -e'
    }
    Write-Host ("FFmpeg: " + (& ffmpeg -version | Select-Object -First 1))

    $nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidia) {
        Write-Host 'NVIDIA GPU detected. GPU acceleration remains optional; install with -Cuda only if required.'
    } else {
        Write-Host 'No NVIDIA GPU probe found. CPU operation is fully supported.'
    }

    foreach ($folder in @('runtime/workspaces','runtime/grants','runtime/cache','runtime/logs','runtime/relocation','runtime/acceptance','models/clip','models/whisper','models/llama','media')) {
        New-Item -ItemType Directory -Force (Join-Path $root $folder) | Out-Null
    }

    if ($DownloadModels) {
        Write-Host 'Downloading public models into the repository cache...'
        & $python -B (Join-Path $root 'scripts/download_models.py') --all
        if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
    } else {
        $clip = Join-Path $root 'models/clip/models--Qdrant--clip-ViT-B-32-vision'
        $turbo = Join-Path $root 'models/whisper/large-v3-turbo/model.bin'
        $whisper = Join-Path $root 'models/whisper/model.bin'
        if (-not (Test-Path $clip)) {
            Write-Warning 'CLIP/MiniLM cache is absent. Run .\Setup.ps1 -DownloadModels or set VIDEO_CLIP_CACHE to an existing offline cache.'
        }
        if (-not (Test-Path $turbo) -and -not (Test-Path $whisper)) {
            $external = Join-Path $env:USERPROFILE '.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots/536b0662742c02347bc0e980a01041f333bce120'
            if (Test-Path (Join-Path $external 'model.bin')) {
                Write-Host 'Approved external Faster Whisper snapshot detected; Start.ps1 will use it without copying.'
            } else {
                Write-Warning 'Faster Whisper model is absent. Use the setup wizard or .\Setup.ps1 -DownloadModels, or set VIDEO_WHISPER_DIR to an existing snapshot.'
            }
        }
    }

    if (-not $SkipFrontend) {
        $npm = Get-Command npm -ErrorAction SilentlyContinue
        if (-not $npm) { throw 'Node.js 20.19+ or 22.12+ and npm are required to build the frontend.' }
        $cache = Join-Path $root 'runtime/cache/npm'
        Push-Location (Join-Path $root 'frontend')
        try {
            Write-Host 'Installing frontend dependencies...'
            & npm ci --cache $cache
            if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
            Write-Host 'Building frontend...'
            & npm run build
            if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
        } finally {
            Pop-Location
        }
    }

    Write-Host ''
    Write-Host 'Setup complete.'
    Write-Host 'Start the backend and built frontend with:'
    Write-Host '  .\Start.ps1'
    Write-Host 'Optional: .\Start.ps1 -Catalog series|roundtable'
    Write-Host 'Cloud access is disabled by default. See .env.example and docs/SETUP.md.'
} finally {
    Pop-Location
}
