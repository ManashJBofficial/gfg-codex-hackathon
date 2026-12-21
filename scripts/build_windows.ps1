[CmdletBinding()]
param(
    [string]$Version,
    [switch]$SkipDependencyInstall,
    [switch]$Cuda,
    [switch]$Vulkan,
    [string]$CudaSmokeModel,
    [string]$VulkanSmokeModel,
    [string]$IsccPath
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$workspace = Join-Path $root 'runtime/packaging'
$inputs = Join-Path $workspace 'inputs'
if (-not $Version) { $Version = (Get-Content -LiteralPath (Join-Path $root 'frontend/package.json') -Raw | ConvertFrom-Json).version }
if ($Version -notmatch '^\d{1,5}\.\d{1,5}\.\d{1,5}$' -or @($Version.Split('.') | Where-Object { [int]$_ -gt 65535 }).Count) {
    throw 'Version must have three numeric components between 0 and 65535.'
}
if ($Cuda -and $Vulkan) { throw 'Choose either CUDA or Vulkan.' }
$variant = if ($Cuda) { 'cuda' } elseif ($Vulkan) { 'vulkan' } else { 'cpu' }
$suffix = if ($Cuda) { '-cuda' } elseif ($Vulkan) { '-vulkan' } else { '' }
$run = "$Version$suffix-$(Get-Date -Format 'yyyyMMdd-HHmmss')-$([guid]::NewGuid().ToString('N').Substring(0,8))"
$release = Join-Path $workspace "releases/$run"
$work = Join-Path $workspace "work/$run"
foreach ($folder in @($inputs, $release, $work, (Join-Path $workspace 'temp'), (Join-Path $workspace 'cache'))) {
    New-Item -ItemType Directory -Force $folder | Out-Null
}
$env:TEMP = Join-Path $workspace 'temp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $workspace 'cache/pip'
$env:npm_config_cache = Join-Path $workspace 'cache/npm'
$env:PYINSTALLER_CONFIG_DIR = Join-Path $workspace 'cache/pyinstaller'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:SCARF_ANALYTICS = 'false'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}

Push-Location $root
try {
    if ($Vulkan) { & (Join-Path $PSScriptRoot 'stage_whisper_vulkan.ps1') }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if ($SkipDependencyInstall) { throw 'The project virtual environment is missing.' }
        Invoke-Checked 'py' @('-3.14', '-m', 'venv', (Join-Path $root '.venv'))
    }
    Invoke-Checked $python @('-B', '-c', "import sys, struct; assert sys.version_info[:2] == (3, 14) and struct.calcsize('P') == 8, 'Windows x64 Python 3.14 is required'")
    if (-not $SkipDependencyInstall) {
        Invoke-Checked $python @('-B', '-m', 'pip', 'install', '-r', 'requirements.txt', '-r', 'requirements-mcp.txt', '-r', 'requirements-build.txt')
    }
    if ($Cuda) {
        & $python -B packaging/windows/cuda_libraries.py
        if ($LASTEXITCODE -ne 0) {
            if ($SkipDependencyInstall) { throw 'CUDA runtime packages are missing or incorrect. Run without -SkipDependencyInstall.' }
            Invoke-Checked $python @('-B', '-m', 'pip', 'install', '-r', 'requirements-gpu.txt')
            Invoke-Checked $python @('-B', 'packaging/windows/cuda_libraries.py')
        }
    }
    Invoke-Checked $python @('-B', '-m', 'pip', 'check')
    Push-Location (Join-Path $root 'frontend')
    try {
        if (-not $SkipDependencyInstall) { Invoke-Checked 'npm.cmd' @('ci') }
        Invoke-Checked 'npm.cmd' @('run', 'build')
    } finally { Pop-Location }

    & (Join-Path $PSScriptRoot 'stage_ffmpeg.ps1')
    foreach ($package in @('swagger-ui-dist@5.36.0', 'redoc@3.4.1')) {
        $file = ($package -replace '@', '-') + '.tgz'
        if (-not (Test-Path -LiteralPath (Join-Path $inputs $file))) {
            Invoke-Checked 'npm.cmd' @('pack', $package, '--ignore-scripts', '--pack-destination', $inputs)
        }
    }
    Invoke-Checked $python @('-B', 'packaging/windows/prepare_assets.py', '--inputs', $inputs, '--version', $Version)
    $oldHf = $env:HF_HUB_OFFLINE
    $oldHfHome = $env:HF_HOME
    $oldHfToken = $env:HF_HUB_DISABLE_IMPLICIT_TOKEN
    $oldVariant = $env:ASKYOURFOOTAGE_BUILD_VARIANT
    try {
        $env:HF_HUB_OFFLINE = '1'
        $env:HF_HOME = Join-Path $workspace 'cache/huggingface'
        $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
        $env:ASKYOURFOOTAGE_BUILD_VARIANT = $variant
        Invoke-Checked $python @('-B', '-m', 'PyInstaller', '--noconfirm', '--distpath', $release, '--workpath', $work,
                                 'packaging/windows/AskYourFootage.spec')
    } finally {
        $env:HF_HUB_OFFLINE = $oldHf
        $env:HF_HOME = $oldHfHome
        $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = $oldHfToken
        $env:ASKYOURFOOTAGE_BUILD_VARIANT = $oldVariant
    }
    $bundle = Join-Path $release $(if ($Cuda) { 'AskYourFootage CUDA' } elseif ($Vulkan) { 'AskYourFootage Vulkan' } else { 'AskYourFootage' })
    Copy-Item -LiteralPath (Join-Path $root 'README.md') -Destination (Join-Path $bundle 'README.md')
    Copy-Item -LiteralPath (Join-Path $root 'packaging/windows/THIRD_PARTY_NOTICES.md') -Destination $bundle
    $docsFolder = Join-Path $bundle 'docs'
    New-Item -ItemType Directory -Force $docsFolder | Out-Null
    Copy-Item -LiteralPath (Join-Path $root 'docs/SETUP.md') -Destination $docsFolder
    $verify = @('-B', 'packaging/windows/verify_release.py', '--bundle', $bundle, '--version', $Version,
                '--data', (Join-Path $work 'smoke data'))
    if ($Cuda) {
        $verify += '--cuda'
        if (-not $CudaSmokeModel) {
            foreach ($candidate in @('models/whisper/large-v3-turbo', 'models/whisper/small', 'models/whisper')) {
                if (Test-Path -LiteralPath (Join-Path $candidate 'model.bin') -PathType Leaf) {
                    $CudaSmokeModel = Join-Path $root $candidate
                    break
                }
            }
        }
        if ($CudaSmokeModel) { $verify += @('--cuda-model', $CudaSmokeModel) }
    }
    if ($Vulkan) {
        $verify += '--vulkan'
        if (-not $VulkanSmokeModel) {
            $candidate = Join-Path $root 'models/whisper/ggml-large-v3-turbo-q5_0/ggml-large-v3-turbo-q5_0.bin'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $VulkanSmokeModel = $candidate }
        }
        if ($VulkanSmokeModel) { $verify += @('--vulkan-model', $VulkanSmokeModel) }
        foreach ($candidate in @('models/whisper/large-v3-turbo', 'models/whisper/small', 'models/whisper')) {
            if (Test-Path -LiteralPath (Join-Path $candidate 'model.bin') -PathType Leaf) {
                $verify += @('--vulkan-fallback-model', (Join-Path $root $candidate))
                break
            }
        }
    }
    Invoke-Checked $python $verify

    if (-not $IsccPath) {
        $compiler = Get-Command ISCC.exe -ErrorAction SilentlyContinue
        if ($compiler) { $IsccPath = $compiler.Source }
        else {
            foreach ($base in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
                if ($base) {
                    $candidate = Join-Path $base 'Inno Setup 6/ISCC.exe'
                    if (Test-Path -LiteralPath $candidate -PathType Leaf) { $IsccPath = $candidate; break }
                }
            }
        }
    }
    $installerArgs = @("/DAppVersion=$Version", "/DBundleDir=$bundle", "/DReleaseDir=$release", "/DIconFile=$(Join-Path $inputs 'app.ico')")
    if ($Cuda) { $installerArgs += '/DCudaBuild=1' }
    if ($Vulkan) { $installerArgs += '/DVulkanBuild=1' }
    $installerArgs += (Join-Path $root 'packaging/windows/AskYourFootage.iss')
    if ($IsccPath) {
        Invoke-Checked $IsccPath $installerArgs
    } else {
        Write-Host 'Inno Setup ISCC.exe was not found. The verified portable ZIP is available.'
        $variantDefine = if ($Cuda) { ' /DCudaBuild=1' } elseif ($Vulkan) { ' /DVulkanBuild=1' } else { '' }
        Write-Host "To compile: ISCC.exe /DAppVersion=$Version$variantDefine `"/DBundleDir=$bundle`" `"/DReleaseDir=$release`" `"/DIconFile=$(Join-Path $inputs 'app.ico')`" packaging\windows\AskYourFootage.iss"
    }
    $artifacts = Get-ChildItem -LiteralPath $release -File | Where-Object { $_.Extension -in '.zip', '.exe' }
    $artifacts | ForEach-Object { (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $_.Name } |
        Set-Content -LiteralPath (Join-Path $release 'SHA256SUMS.txt') -Encoding ASCII
    @"
# AskYourFootage $Version for Windows x64

- Native desktop window with local video intelligence.
- $variant portable ZIP with FFmpeg, Python and the production frontend bundled (installer when compiled).
- First launch may download local models. Data and models remain under `%LOCALAPPDATA%\AskYourFootage`.
- Verified headless smoke; complete the clean Windows VM and GUI acceptance checklist before publishing.
- Confirm application licensing, FFmpeg corresponding-source obligations and third-party notices before release.
"@ | Set-Content -LiteralPath (Join-Path $release 'RELEASE_NOTES.md') -Encoding UTF8
    Write-Host "Release files: $release"
    $artifacts | Select-Object Name, Length | Format-Table -AutoSize
} finally { Pop-Location }
