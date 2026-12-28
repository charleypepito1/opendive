# 1-Click Installer for High-Accuracy Local Whisper (whisper.cpp + large-v3-turbo-q5_0)
# Probes GPU cascade: CUDA 13 (driver >= 580) -> CUDA 12.6 (sm_75, driver >= 525) -> Vulkan -> CPU
# Installs whisper-server.exe, whisper-cli.exe, runtime DLLs, and ggml-large-v3-turbo-q5_0.bin (~574 MB, MIT)
# into OpenDive's models folder ($OPENDIVE_CACHE_DIR\models\whisper\ or %USERPROFILE%\.cache\opendive\models\whisper\).

param(
    [string]$CacheDir = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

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

$trimmedCache = $CacheDir.TrimEnd('\', '/')
if ((Split-Path -Leaf $trimmedCache).ToLower() -eq "models") {
    $whisperDir = Join-Path $trimmedCache "whisper"
} else {
    $whisperDir = Join-Path $trimmedCache "models\whisper"
}
New-Item -ItemType Directory -Force -Path $whisperDir | Out-Null
Write-Host "Installing whisper.cpp (large-v3-turbo) into $whisperDir ..."

# Probe GPU runtime cascade: CUDA 13 (580+) -> CUDA 12.6 (sm_75, 525+) -> Vulkan -> CPU.
$gpuBackend = "cpu"
$assetPatterns = @("whisper-bin-x64.zip")
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    try {
        $nvLine = (& $nvidiaSmi.Source --query-gpu=driver_version,compute_cap,name --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($nvLine -and $nvLine.Contains(",")) {
            $parts = $nvLine.Split(",") | ForEach-Object { $_.Trim() }
            $driverMajor = [int](($parts[0] -split '\.')[0])
            $computeCap = [double]$parts[1]
            $gpuName = $parts[2]
            $isTuringSm75 = ($computeCap -eq 7.5) -or ($gpuName -match '(?i)(RTX\s*20|GTX\s*16)')
            if ($isTuringSm75) {
                Write-Host "Detected Turing sm_75 GPU ($gpuName, compute $computeCap): using FP16 + q8_0 KV cache (BF16 disabled; requires Ampere sm_80+)." -ForegroundColor Cyan
            }
            if ($computeCap -ge 7.5 -and $driverMajor -ge 580) {
                $gpuBackend = "cuda13"
                $assetPatterns = @("cuda-13", "cublas-13", "cuda-12.4", "cuda-12", "cublas-12", "whisper-bin-x64.zip")
            } elseif ($computeCap -ge 7.5 -and $driverMajor -ge 525) {
                $gpuBackend = "cuda12.6"
                $assetPatterns = @("cuda-12.6", "cuda-12.4", "cublas-12", "cuda-12", "whisper-bin-x64.zip")
            }
        }
    } catch {
        Write-Host "nvidia-smi probe skipped: $($_.Exception.Message)"
    }
}
if ($gpuBackend -eq "cpu" -and (Test-Path (Join-Path $env:SystemRoot "System32\vulkan-1.dll"))) {
    $gpuBackend = "vulkan"
    $assetPatterns = @("vulkan", "whisper-bin-x64.zip")
}
Write-Host "Selected whisper.cpp GPU backend cascade: $gpuBackend"

# 1. Download whisper-server.exe + whisper-cli.exe + runtime DLLs (incl. ggml-cuda.dll / cublas64*.dll / cudart64*.dll).
$whisperServerExe = Join-Path $whisperDir "whisper-server.exe"
$whisperCliExe = Join-Path $whisperDir "whisper-cli.exe"
$hasCudaDll = ($null -ne (Get-ChildItem -Path $whisperDir -Filter "*cuda*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1))
$needsCudaUpgrade = ($gpuBackend -like "cuda*") -and (-not $hasCudaDll)
if ($needsCudaUpgrade -and (Test-Path $whisperServerExe)) {
    Write-Host "CPU-only whisper-server.exe detected on CUDA GPU - upgrading to CUDA 12.4 GPU binary (~6x faster)..." -ForegroundColor Yellow
}
if ($Force -or $needsCudaUpgrade -or (-not ((Test-Path $whisperServerExe) -and (Test-Path $whisperCliExe)))) {
    Get-Process -Name "whisper-server","opendive-overlay" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
    Write-Host "Fetching latest whisper.cpp Windows x64 binary release..."
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=10" -Headers @{ "User-Agent" = "OpenDive" }
    $asset = $null
    foreach ($pat in $assetPatterns) {
        foreach ($rel in $releases) {
            if ($pat -eq "whisper-bin-x64.zip") {
                $match = $rel.assets | Where-Object { $_.name -eq "whisper-bin-x64.zip" } | Select-Object -First 1
            } else {
                $match = $rel.assets | Where-Object {
                    $_.name.ToLower().Contains($pat.ToLower()) -and
                    $_.name.ToLower().EndsWith(".zip") -and
                    (-not $_.name.ToLower().Contains("win32")) -and
                    (-not $_.name.ToLower().Contains("arm64"))
                } | Select-Object -First 1
            }
            if ($match) { $asset = $match; break }
        }
        if ($asset) { break }
    }
    if (-not $asset) {
        throw "Could not find a Windows x64 binary zip (including whisper-bin-x64.zip) in recent whisper.cpp releases."
    }
    Write-Host "Downloading $($asset.name) into $whisperDir (off C: drive) ..."
    $tmpRoot = Join-Path $whisperDir ("_tmp_" + [guid]::NewGuid().ToString("N"))
    $zip = Join-Path $tmpRoot $asset.name
    $tmp = Join-Path $tmpRoot "extracted"
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    try {
        $curlBin = Get-Command "curl.exe" -ErrorAction SilentlyContinue
        if ($curlBin) {
            & $curlBin.Source -fL --progress-bar -o $zip $asset.browser_download_url
            if ($LASTEXITCODE -ne 0) { throw "curl.exe download failed with exit code $LASTEXITCODE" }
        } else {
            Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing
        }
        Write-Host "Extracting $($asset.name) ..."
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        Get-ChildItem -Path $tmp -Recurse -Include "whisper-server.exe", "whisper-cli.exe", "*.dll" | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination (Join-Path $whisperDir $_.Name) -Force
        }
    } finally {
        Remove-Item -Path $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Installed whisper-server.exe & whisper-cli.exe + DLLs -> $whisperDir"
} else {
    Write-Host "whisper-server.exe and whisper-cli.exe already installed -> $whisperDir"
}

# 2. Download ggml-large-v3-turbo-q5_0.bin (~574 MB, fast multilingual Whisper model) with SHA-256 check.
$modelName = "ggml-large-v3-turbo-q5_0.bin"
$expectedModelSha256 = "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"
$modelPath = Join-Path $whisperDir $modelName
if ($Force -or (-not (Test-Path $modelPath))) {
    $url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$modelName"
    $tmpModelPath = Join-Path $whisperDir ("$modelName.tmp." + [guid]::NewGuid().ToString("N"))
    Write-Host "Downloading $modelName (~574 MB) from Hugging Face..."
    try {
        $curlBin = Get-Command "curl.exe" -ErrorAction SilentlyContinue
        if ($curlBin) {
            & $curlBin.Source -fL --progress-bar -o $tmpModelPath $url
            if ($LASTEXITCODE -ne 0) { throw "curl.exe model download failed with exit code $LASTEXITCODE" }
        } else {
            Invoke-WebRequest -Uri $url -OutFile $tmpModelPath -UseBasicParsing
        }
        $actualSha = (Get-FileHash -Path $tmpModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualSha -ne $expectedModelSha256) {
            throw "SHA-256 mismatch for ${modelName}! Expected $expectedModelSha256, got $actualSha."
        }
        Move-Item -Path $tmpModelPath -Destination $modelPath -Force
        Write-Host "Verified SHA-256 and installed model -> $modelPath"
    } catch {
        Remove-Item -Path $tmpModelPath -Force -ErrorAction SilentlyContinue
        throw
    }
} else {
    $existingSha = (Get-FileHash -Path $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($existingSha -ne $expectedModelSha256) {
        throw "Existing $modelPath failed SHA-256 check (got $existingSha). Re-run with -Force to re-download."
    }
    Write-Host "Model already installed and SHA-256 verified -> $modelPath"
}

Write-Host ""
Write-Host "Done! Restart OpenDive and it will automatically use whisper.cpp (large-v3-turbo, backend: $gpuBackend)." -ForegroundColor Green
