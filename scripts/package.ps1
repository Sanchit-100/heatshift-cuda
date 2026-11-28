$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Root = Split-Path $PSScriptRoot -Parent
$Output = Join-Path $Root "submission"
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$Source = @("heatshift.py", "processing.py", "kernels.cu", "requirements.txt",
    "requirements-media.txt", "README.md", "Makefile", ".gitignore", "LICENSE")
$Source += Get-ChildItem (Join-Path $Root "scripts"), (Join-Path $Root "tests"),
    (Join-Path $Root "docs") -File | ForEach-Object { $_.FullName.Substring($Root.Length + 1) }
$Evidence = Get-ChildItem (Join-Path $Root "artifacts"), (Join-Path $Root "data") -File -Recurse |
    Where-Object { $_.Extension -notin @(".wav") -and $_.Name -notlike "segment-*" } |
    ForEach-Object { $_.FullName.Substring($Root.Length + 1) }

function Write-Zip([string]$Name, [string[]]$Files) {
    $Path = Join-Path $Output $Name
    if (Test-Path $Path) { Remove-Item $Path }
    $Archive = [System.IO.Compression.ZipFile]::Open($Path, "Create")
    try {
        foreach ($File in $Files) {
            $Resolved = Join-Path $Root $File
            if (-not (Test-Path $Resolved -PathType Leaf)) { throw "Missing required file: $File" }
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $Archive, $Resolved, $File.Replace("\", "/"), "Optimal") | Out-Null
        }
    } finally {
        $Archive.Dispose()
    }
}

Write-Zip "HeatShift-source.zip" $Source
Write-Zip "HeatShift-proof.zip" $Evidence
Get-FileHash (Join-Path $Output "HeatShift-source.zip"), (Join-Path $Output "HeatShift-proof.zip") |
    Select-Object @{Name="File";Expression={Split-Path $_.Path -Leaf}}, Hash |
    ConvertTo-Json | Set-Content (Join-Path $Output "checksums.json") -Encoding utf8
Get-ChildItem $Output -File | Select-Object Name, Length
