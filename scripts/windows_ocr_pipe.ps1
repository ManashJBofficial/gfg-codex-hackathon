$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name.StartsWith('IAsyncOperation')
} | Select-Object -First 1
function Await-Result($operation, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    return $task.GetAwaiter().GetResult()
}
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
while ($null -ne ($line = [Console]::ReadLine())) {
    try {
        if ($null -eq $engine) { throw 'No Windows OCR language is installed.' }
        $bytes = [Convert]::FromBase64String(($line | ConvertFrom-Json).image)
        $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
        try {
            $writer = [Windows.Storage.Streams.DataWriter]::new($stream)
            try {
                $writer.WriteBytes($bytes)
                $null = Await-Result ($writer.StoreAsync()) ([UInt32])
                $null = $writer.DetachStream()
            } finally { $writer.Dispose() }
            $stream.Seek(0)
            $decoder = Await-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $result = Await-Result ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $detail = @($result.Lines | ForEach-Object {
                    @{text=$_.Text; words=@($_.Words | ForEach-Object {
                        $box=$_.BoundingRect
                        @{text=$_.Text; bbox=@($box.X,$box.Y,$box.Width,$box.Height)}
                    })}
                })
                [Console]::WriteLine((@{lines=$detail} | ConvertTo-Json -Compress -Depth 8))
            } finally { $bitmap.Dispose() }
        } finally { $stream.Dispose() }
    } catch {
        [Console]::WriteLine((@{error=$_.Exception.Message} | ConvertTo-Json -Compress))
    }
}
