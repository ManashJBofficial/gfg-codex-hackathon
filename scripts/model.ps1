param(
    [switch]$Cpu,
    [ValidateRange(1024, 65535)][int]$Port = 8081,
    [ValidateRange(32, 1024)][int]$ImageTokens = 384
)
$ErrorActionPreference = 'Stop'
if ($env:VIDEO_MODEL_PROVIDER -eq 'deepseek') {
    Write-Output 'DeepSeek is configured. Start the backend only.'
    return
}
$root = Split-Path -Parent $PSScriptRoot
$release = if ($Cpu) { 'llama-b12864' } else { 'llama-cuda-b12864' }
$llama = if ($env:VIDEO_LLAMA_DIR) { $env:VIDEO_LLAMA_DIR } else { Join-Path $root 'models/llama' }
$server = if ($env:VIDEO_LLAMA_SERVER) { $env:VIDEO_LLAMA_SERVER } else { Join-Path $llama "$release/llama-server.exe" }
$model = if ($env:VIDEO_LLAMA_MODEL) { $env:VIDEO_LLAMA_MODEL } else { Join-Path $llama 'Qwen3VL-2B-Instruct-Q4_K_M.gguf' }
$projector = if ($env:VIDEO_LLAMA_MMPROJ) { $env:VIDEO_LLAMA_MMPROJ } else { Join-Path $llama 'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf' }
foreach ($file in @($server, $model, $projector)) {
    if (-not (Test-Path $file -PathType Leaf)) { throw "Missing optional local runtime or model: $file" }
}
$placement = if ($Cpu) { @('-ngl', '0', '--no-mmproj-offload') } else { @('-ngl', '99') }
Push-Location $root
try {
    & $server -m $model --mmproj $projector --host 127.0.0.1 --port $Port --alias dashboard-qwen -np 1 -t 2 -tb 2 -c 6144 --image-max-tokens $ImageTokens --no-webui --no-ui-mcp-proxy --jinja @placement
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
