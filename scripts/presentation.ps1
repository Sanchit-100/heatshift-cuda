param([string]$Voice = "Microsoft Zira Desktop", [int]$Rate = 0)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
& $Python scripts\render_presentation.py slides
if ($LASTEXITCODE -ne 0) { throw "Slide rendering failed." }
Add-Type -AssemblyName System.Speech
$Speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $Speaker.SelectVoice($Voice)
    $Speaker.Rate = $Rate
    $Chapters = Get-Content artifacts\presentation\chapters.json -Raw | ConvertFrom-Json
    $Number = 1
    foreach ($Chapter in $Chapters) {
        $Audio = Join-Path $Root ("artifacts\presentation\audio-{0:D2}.wav" -f $Number)
        $Speaker.SetOutputToWaveFile($Audio)
        $Speaker.Speak($Chapter.narration)
        $Speaker.SetOutputToNull()
        $Number++
    }
} finally {
    $Speaker.Dispose()
}
& $Python scripts\render_presentation.py video
if ($LASTEXITCODE -ne 0) { throw "Presentation video encoding or validation failed." }
