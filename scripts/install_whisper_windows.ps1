# 1-Click Installer for Switchboard-grade Local Whisper (whisper.cpp + large-v3-turbo-q5_0)
# Installs whisper-cli.exe and ggml-large-v3-turbo-q5_0.bin (~574 MB, MIT license)
# into OpenDive's models folder ($OPENDIVE_CACHE_DIR\models\whisper\ or %USERPROFILE%\.cache\opendive\models\whisper\).

param(
    [string]$CacheDir = ""
)

$ErrorActionPreference = "Stop"

# Resolve OpenDive cache dir (respecting ~/.config/opendive/.env OPENDIVE_CACHE_DIR if set).
if (-not $CacheDir) {
    $envFile = Join-Path $env:USERPROFILE ".config\opendive\.env"
    if (Test-Path $envFile) {
        foreach ($line in Get-Content $envFile) {
            if ($line -match '^\s*OPENDIVE_CACHE_DIR\s*=\s*(.+)$') {
                $CacheDir = $Matches[1].Trim().Trim('"').Trim("'")
            }
        }
    }
}
if (-not $CacheDir) {
    $CacheDir = Join-Path $env:USERPROFILE ".cache\opendive"
}

$whisperDir = Join-Path $CacheDir "models\whisper"
New-Item -ItemType Directory -Force -Path $whisperDir | Out-Null
Write-Host "Installing whisper.cpp (large-v3-turbo) into $whisperDir ..."

# 1. Download whisper-cli.exe + DLLs from latest ggml-org/whisper.cpp GitHub release.
$whisperExe = Join-Path $whisperDir "whisper-cli.exe"
if (-not (Test-Path $whisperExe)) {
    Write-Host "Fetching latest whisper.cpp Windows x64 binary release..."
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=10" -Headers @{ "User-Agent" = "OpenDive" }
    $asset = $null
    foreach ($rel in $releases) {
        $match = $rel.assets | Where-Object { $_.name -eq "whisper-bin-x64.zip" } | Select-Object -First 1
        if ($match) { $asset = $match; break }
    }
    if (-not $asset) {
        throw "Could not find whisper-bin-x64.zip in recent whisper.cpp releases."
    }
    $zip = Join-Path $env:TEMP "opendive-whisper-bin-x64.zip"
    $tmp = Join-Path $env:TEMP ("opendive-whisper-" + [guid]::NewGuid().ToString("N"))
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath $tmp -Force
    Get-ChildItem -Path $tmp -Recurse -Include "whisper-cli.exe", "*.dll" | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $whisperDir $_.Name) -Force
    }
    Remove-Item -Path $zip, $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Installed whisper-cli.exe -> $whisperExe"
} else {
    Write-Host "whisper-cli.exe already installed -> $whisperExe"
}

# 2. Download ggml-large-v3-turbo-q5_0.bin (~574 MB, same model Switchboard uses).
$modelName = "ggml-large-v3-turbo-q5_0.bin"
$modelPath = Join-Path $whisperDir $modelName
if (-not (Test-Path $modelPath)) {
    $url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$modelName"
    Write-Host "Downloading $modelName (~574 MB) from Hugging Face..."
    Invoke-WebRequest -Uri $url -OutFile $modelPath -UseBasicParsing
    Write-Host "Installed model -> $modelPath"
} else {
    Write-Host "Model already installed -> $modelPath"
}

Write-Host ""
Write-Host "Done! Restart OpenDive and it will automatically use whisper.cpp (large-v3-turbo)." -ForegroundColor Green
