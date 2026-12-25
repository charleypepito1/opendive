# One-command launcher for the OpenDive desktop app on Windows 11.
# Bootstraps Python (.venv via uv sync), builds the Rust Tauri release binary
# (or full bundle with -Bundle) if needed, and launches OpenDive.

[CmdletBinding()]
param(
    [switch]$Rebuild,
    [switch]$Bundle,
    [switch]$NoAudio,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $CargoBin) -and ($env:Path -notlike "*$CargoBin*")) {
    $env:Path = "$CargoBin;$env:Path"
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TauriRoot = Join-Path $RepoRoot "apps\overlay-tauri"
$TauriSrc = Join-Path $TauriRoot "src-tauri"
$VenvDaemon = Join-Path $RepoRoot ".venv\Scripts\opendive.exe"
$ReleaseBin = Join-Path $TauriSrc "target\release\opendive-overlay.exe"

if ($NoAudio) { $env:OPENDIVE_NO_AUDIO = "1" }
if ($DryRun) { $env:OPENDIVE_DRY_RUN = "1" }

$RunningOverlay = Get-Process -Name "opendive-overlay" -ErrorAction SilentlyContinue
if ($RunningOverlay) {
    Write-Host "[opendive] Stopping running OpenDive instance(s) cleanly..."
    foreach ($proc in $RunningOverlay) {
        try { $null = $proc.CloseMainWindow() } catch {}
    }
    $deadline = (Get-Date).AddMilliseconds(1400)
    while ((Get-Date) -lt $deadline) {
        $still = Get-Process -Name "opendive-overlay" -ErrorAction SilentlyContinue
        if (-not $still) { break }
        Start-Sleep -Milliseconds 100
    }
    $Remaining = Get-Process -Name "opendive-overlay" -ErrorAction SilentlyContinue
    if ($Remaining) {
        $Remaining | Stop-Process -Force -ErrorAction SilentlyContinue
        $Remaining | Wait-Process -Timeout 5 -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 250
}

if (-not (Test-Path $VenvDaemon)) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "Required tool 'uv' not found. Install from https://docs.astral.sh/uv/ and retry."
    }
    Write-Host "[opendive] Bootstrapping Python environment via 'uv sync'..."
    Push-Location $RepoRoot
    try {
        & uv sync
        if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

if ($Rebuild -or $Bundle -or -not (Test-Path $ReleaseBin)) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Required tool 'cargo' not found in PATH or $CargoBin. Install Rust from https://rustup.rs."
    }
    if ($Bundle) {
        Write-Host "[opendive] Building Windows Tauri bundle via 'cargo tauri build'..."
        Push-Location $TauriRoot
        try {
            & cargo tauri build
            if ($LASTEXITCODE -ne 0) { throw "cargo tauri build failed with exit code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[opendive] Building opendive-overlay.exe (release)..."
        Push-Location $TauriSrc
        try {
            & cargo build --release
            if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed with exit code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }
}

if (-not $env:OPENDIVE_DAEMON_BIN) {
    $env:OPENDIVE_DAEMON_BIN = $VenvDaemon
}

Write-Host "[opendive] Launching OpenDive desktop app..."
Start-Process -FilePath $ReleaseBin -WorkingDirectory $RepoRoot
