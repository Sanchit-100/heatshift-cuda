param([string]$Python = "py", [string]$Version = "-3.13")
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent) -ErrorAction Stop
if ($Python -eq "py") {
    & $Python $Version -m venv .venv
} else {
    & $Python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw "Python virtual environment creation failed." }
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
& ".\.venv\Scripts\python.exe" heatshift.py info
if ($LASTEXITCODE -ne 0) { throw "CUDA check failed; verify the NVIDIA driver." }
