param([Parameter(Mandatory=$true)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$target = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
Add-Type -AssemblyName System.Speech
$stages = @(
    @{ color='navy'; label='INITIAL PLAN'; speech='The first approach uses a short cable. We will test whether the two boxes can connect.' },
    @{ color='maroon'; label='FIRST TEST FAILS'; speech='The short cable cannot reach the second box. We will try a longer cable instead.' },
    @{ color='darkgreen'; label='SECOND TEST PASSES'; speech='The longer cable reaches both boxes. We confirm the connection now works.' },
    @{ color='black'; label='REMAINING QUESTION'; speech='The connection worked on the bench. We did not test it outdoors in the rain.' }
)
$parts = @()
for ($i=0;$i -lt $stages.Count;$i++) {
    $stage = $stages[$i]
    $wave = Join-Path $target "stage-$i.wav"
    $clip = Join-Path $target "stage-$i.mp4"
    $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
        $voice.SetOutputToWaveFile($wave)
        $voice.Speak($stage.speech)
    } finally { $voice.Dispose() }
    $draw = "drawtext=fontfile='C\:/Windows/Fonts/arial.ttf':text='$($stage.label)':fontsize=38:fontcolor=white:x=(w-tw)/2:y=(h-th)/2"
    & ffmpeg -nostdin -v error -y -f lavfi -i "color=$($stage.color):s=640x360:r=24:d=12" -i $wave -vf $draw -af apad -t 12 -c:v libx264 -threads 1 -pix_fmt yuv420p -c:a aac -ar 48000 -ac 1 $clip
    if ($LASTEXITCODE -ne 0) { throw 'The synthetic fixture segment could not be generated.' }
    $parts += "file 'stage-$i.mp4'"
}
$list = Join-Path $target 'stages.txt'
[IO.File]::WriteAllLines($list, [string[]]$parts, (New-Object Text.UTF8Encoding($false)))
& ffmpeg -nostdin -v error -y -f concat -safe 1 -i $list -c copy (Join-Path $target 'fresh-cable-demo.mp4')
if ($LASTEXITCODE -ne 0) { throw 'The synthetic fixture could not be assembled.' }
