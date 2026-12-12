param([Parameter(Mandatory=$true)][string]$Manifest)
$ErrorActionPreference = 'Stop'
$init = [System.Diagnostics.Stopwatch]::StartNew()
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { throw 'No Windows OCR language is installed.' }
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name.StartsWith('IAsyncOperation') } |
    Select-Object -First 1
function Await-Result($operation, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    return $task.GetAwaiter().GetResult()
}
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
@{ init_ms = $init.Elapsed.TotalMilliseconds; language = $engine.RecognizerLanguage.LanguageTag } | ConvertTo-Json -Compress
foreach ($item in (Get-Content -LiteralPath $Manifest -Raw -Encoding UTF8 | ConvertFrom-Json)) {
    $read = [System.Diagnostics.Stopwatch]::StartNew()
    $file = Await-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync($item.path)) ([Windows.Storage.StorageFile])
    $stream = Await-Result ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $decoder = Await-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        try {
            $decodeMs = $read.Elapsed.TotalMilliseconds
            $recognition = [System.Diagnostics.Stopwatch]::StartNew()
            $result = Await-Result ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $ocrMs = $recognition.Elapsed.TotalMilliseconds
            $detail = @($result.Lines | ForEach-Object {
                @{ text=$_.Text; words=@($_.Words | ForEach-Object {
                    $box=$_.BoundingRect
                    @{text=$_.Text; bbox=@($box.X,$box.Y,$box.Width,$box.Height)}
                }) }
            })
            @{ id=$item.id; variant=$item.variant; transform=$item.transform; decode_ms=$decodeMs; ocr_ms=$ocrMs;
               lines=@($detail | ForEach-Object { $_.text }); detail=$detail } | ConvertTo-Json -Compress -Depth 8
        } finally { $bitmap.Dispose() }
    } finally { $stream.Dispose() }
}
