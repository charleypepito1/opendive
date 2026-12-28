# Frictionless SHA-256 verified installer for OpenDive on Windows (x64).
# Usage: irm https://raw.githubusercontent.com/charleypepito1/opendive/main/scripts/install.ps1 | iex

[CmdletBinding()]
param(
    [switch]$Portable,
    [string]$Repo = "charleypepito1/opendive"
)

$ErrorActionPreference = "Stop"
$BaseUrl = "https://github.com/$Repo/releases/latest/download"
$Asset = if ($Portable) { "OpenDive-windows-x64.zip" } else { "OpenDive-windows-x64-setup.exe" }
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("opendive-install-" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
    $AssetPath = Join-Path $TmpDir $Asset

    Write-Host "[opendive] Fetching SHA256SUMS.txt..."
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing

    Write-Host "[opendive] Downloading $Asset..."
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $AssetPath -UseBasicParsing

    $Expected = $null
    foreach ($line in Get-Content $SumsPath) {
        if ($line -match "^([0-9a-fA-F]{64})\s+\*?$([Regex]::Escape($Asset))$") {
            $Expected = $Matches[1].ToLowerInvariant()
            break
        }
    }
    if (-not $Expected) {
        throw "Checksum entry for $Asset not found in SHA256SUMS.txt."
    }

    $Actual = (Get-FileHash -Path $AssetPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected) {
        throw "SHA-256 mismatch for $Asset! Expected $Expected, got $Actual."
    }
    Write-Host "[opendive] SHA-256 verified: $Asset"

    if ($Portable) {
        $Dest = Join-Path $env:LOCALAPPDATA "OpenDive"
        $StageDir = Join-Path $TmpDir "stage"
        Expand-Archive -Path $AssetPath -DestinationPath $StageDir -Force
        $StagedApp = Join-Path $StageDir "OpenDive"
        if (-not (Test-Path (Join-Path $StagedApp "OpenDive.exe"))) {
            throw "Extracted archive did not contain OpenDive\OpenDive.exe."
        }
        Get-Process -Name "OpenDive","opendive-overlay" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
        if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
        Move-Item -Path $StagedApp -Destination $Dest -Force
        Write-Host "[opendive] Extracted portable OpenDive to $Dest"
        Write-Host "[opendive] Launching OpenDive.exe..."
        Start-Process -FilePath (Join-Path $Dest "OpenDive.exe")
    } else {
        Write-Host "[opendive] Launching verified OpenDive installer..."
        Write-Host "[opendive] Note: If Windows SmartScreen appears on an unsigned community build, click 'More info' -> 'Run anyway'."
        Start-Process -FilePath $AssetPath -Wait
    }
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
