param([int]$Repeats = 5)
$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root -ErrorAction Stop
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Run scripts\setup.ps1 first."
}
& $Python heatshift.py info
if ($LASTEXITCODE -ne 0) { throw "CUDA device check failed." }
& $Python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Tests failed." }
& $Python heatshift.py generate --width 1024 --height 1024 --output data\scene.npz
if ($LASTEXITCODE -ne 0) { throw "Input generation failed." }
& $Python heatshift.py run --input data\scene.npz --output artifacts\demo --repeats $Repeats
if ($LASTEXITCODE -ne 0) { throw "GPU analysis failed." }
& $Python heatshift.py benchmark --sizes 512 1024 2048 4096 --repeats $Repeats
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed." }
