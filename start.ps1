$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

# Read optional proxy_url from local config.json (never hardcode a personal proxy port)
$ProxyUrl = ""
$ConfigPath = Join-Path $ProjectRoot "config.json"
if (Test-Path $ConfigPath) {
    try {
        $cfgObj = Get-Content -Path $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($cfgObj.proxy_url) { $ProxyUrl = [string]$cfgObj.proxy_url.Trim() }
    } catch {}
}

# Locate uv executable (PATH or standard install locations)
$UvCmd = $null
$uvInPath = Get-Command uv -ErrorAction SilentlyContinue
if ($uvInPath) {
    $UvCmd = $uvInPath.Source
} else {
    foreach ($cand in @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )) {
        if (Test-Path $cand) { $UvCmd = $cand; break }
    }
}

function Set-BootstrapProxyEnv {
    if ($ProxyUrl) {
        if ($ProxyUrl -match '^https?://') {
            Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue
            Remove-Item Env:all_proxy -ErrorAction SilentlyContinue
            $env:NO_PROXY = "127.0.0.1,localhost"
            $env:HTTP_PROXY = $ProxyUrl
            $env:HTTPS_PROXY = $ProxyUrl
        } else {
            $env:ALL_PROXY = $ProxyUrl
        }
    }
}

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    if (-not $UvCmd) {
        Write-Host "[AI Cover Workflow] 未检测到 uv 包管理器，请先在 PowerShell 中安装：" -ForegroundColor Red
        Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"' -ForegroundColor Yellow
        exit 1
    }
    Write-Host "[AI Cover Workflow] 首次启动，正在用 uv 创建本地虚拟环境..." -ForegroundColor Yellow
    Set-BootstrapProxyEnv
    & $UvCmd venv .venv --python 3.11
    if ($LASTEXITCODE -ne 0) { throw "uv venv 创建虚拟环境失败 (exit=$LASTEXITCODE)" }
}

$DepsReady = $false
$prevErrAction = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $VenvPython -c "import fastapi, uvicorn, multipart, pydantic" 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { $DepsReady = $true }
} catch {
    $DepsReady = $false
} finally {
    $ErrorActionPreference = $prevErrAction
}

if (-not $DepsReady) {
    if (-not $UvCmd) {
        Write-Host "[AI Cover Workflow] 虚拟环境缺少依赖且未检测到 uv 包管理器，请先在 PowerShell 中安装：" -ForegroundColor Red
        Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"' -ForegroundColor Yellow
        exit 1
    }
    Write-Host "[AI Cover Workflow] 检测到虚拟环境依赖未完整安装，正在用 uv 安装后端依赖..." -ForegroundColor Yellow
    Set-BootstrapProxyEnv
    & $UvCmd pip install --python $VenvPython fastapi "uvicorn[standard]" python-multipart pydantic
    if ($LASTEXITCODE -ne 0) { throw "uv pip 安装依赖失败 (exit=$LASTEXITCODE)" }
}

# Auto-bootstrap rclone into bin\rclone.exe if missing
$LocalRclone = Join-Path $ProjectRoot "bin\rclone.exe"
if (-not (Test-Path $LocalRclone) -and -not (Get-Command rclone -ErrorAction SilentlyContinue)) {
    Write-Host "[AI Cover Workflow] 首次运行：未检测到 rclone，正在从官网自动下载到 bin\rclone.exe ..." -ForegroundColor Yellow
    $prevProgress = $ProgressPreference
    $tmpDir = Join-Path ([IO.Path]::GetTempPath()) ("rclone_dl_" + [Guid]::NewGuid().ToString("N"))
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $ProgressPreference = "SilentlyContinue"
        $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "amd64" }
        $zipUrl = "https://downloads.rclone.org/rclone-current-windows-$arch.zip"
        $zipFile = Join-Path $tmpDir "rclone.zip"
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        New-Item -ItemType Directory -Path (Split-Path $LocalRclone) -Force | Out-Null

        $iwrParams = @{ Uri = $zipUrl; OutFile = $zipFile; UseBasicParsing = $true; TimeoutSec = 60 }
        if ($ProxyUrl -and ($ProxyUrl -match '^https?://')) {
            $iwrParams["Proxy"] = $ProxyUrl
        }
        Invoke-WebRequest @iwrParams
        Expand-Archive -Path $zipFile -DestinationPath $tmpDir -Force
        $exe = Get-ChildItem -Path $tmpDir -Filter "rclone.exe" -Recurse | Select-Object -First 1
        if ($exe) {
            Copy-Item -Path $exe.FullName -Destination $LocalRclone -Force
            Write-Host "[AI Cover Workflow] rclone 自动安装完成：$LocalRclone" -ForegroundColor Green
        } else {
            throw "未在压缩包中找到 rclone.exe"
        }
    } catch {
        Write-Host "[提示] 自动下载 rclone 未成功（$($_.Exception.Message)）。" -ForegroundColor Yellow
        Write-Host "       若需代理访问，启动后在页面右上角 ⚙ 设置填写 HTTP 代理，再点顶部【一键下载官方 rclone】即可。" -ForegroundColor Yellow
    } finally {
        $ProgressPreference = $prevProgress
        Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Auto-install google-colab-cli if missing and uv is available
$LocalColab = Join-Path $env:USERPROFILE ".local\bin\colab.exe"
if (-not (Get-Command colab -ErrorAction SilentlyContinue) -and -not (Test-Path $LocalColab)) {
    if ($UvCmd) {
        Write-Host "[AI Cover Workflow] 首次运行：未检测到 colab-cli，正在通过 uv 自动安装 google-colab-cli ..." -ForegroundColor Yellow
        try {
            if ($ProxyUrl -and ($ProxyUrl -match '^https?://')) {
                Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue
                Remove-Item Env:all_proxy -ErrorAction SilentlyContinue
                $env:NO_PROXY = "127.0.0.1,localhost"
                $env:HTTP_PROXY = $ProxyUrl
                $env:HTTPS_PROXY = $ProxyUrl
            }
            & $UvCmd tool install google-colab-cli --with pysocks
            if ($LASTEXITCODE -ne 0) {
                throw "exit=$LASTEXITCODE"
            }
        } catch {
            Write-Host "[提示] 自动安装 colab-cli 失败，可在网页打开后点击顶部【一键安装 colab-cli】或先配置代理。" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[提示] 未检测到 google-colab-cli，请安装 uv 后运行：uv tool install google-colab-cli --with pysocks" -ForegroundColor Yellow
    }
}

$Port = 8765
$pids = @(
    netstat -ano 2>$null | ForEach-Object {
        if ($_ -match "^\s*TCP\s+\S+:$Port\s+\S+\s+LISTENING\s+(\d+)\s*$") { [int]$Matches[1] }
    } | Select-Object -Unique
)
foreach ($procId in $pids) {
    if ($procId -gt 0 -and $procId -ne $PID) {
        Write-Host "[AI Cover Workflow] 检测到旧服务占用端口 $Port (PID=$procId)，正在自动关闭..." -ForegroundColor Yellow
        taskkill /F /T /PID $procId 2>$null | Out-Null
    }
}
if ($pids.Count -gt 0) {
    Start-Sleep -Milliseconds 350
}

$Url = "http://127.0.0.1:$Port"
Write-Host "[AI Cover Workflow] 正在启动本地控制台：$Url" -ForegroundColor Green
$env:AI_COVER_OPEN_BROWSER = "1"
$env:AI_COVER_URL = $Url
$ServerExitCode = 0
try {
    & $VenvPython -m uvicorn backend.server:app --host 127.0.0.1 --port $Port --no-use-colors --timeout-graceful-shutdown 3
    if ($null -ne $LASTEXITCODE) {
        $ServerExitCode = [int]$LASTEXITCODE
    }
} finally {
    $GpuStatePath = Join-Path $ProjectRoot ".gpu_state.json"
    if (Test-Path $GpuStatePath) {
        try {
            $gpuState = Get-Content -Path $GpuStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($gpuState -and ($gpuState.gpu_active -eq $true)) {
                $nowEpoch = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
                $lastReaperTs = 0.0
                if ($null -ne $gpuState.reaper_started_ts) {
                    $lastReaperTs = [double]$gpuState.reaper_started_ts
                }
                if (($lastReaperTs -le 0) -or (($nowEpoch - $lastReaperTs) -gt 35)) {
                    Write-Host "[AI Cover Workflow] 检测到 Colab GPU 仍可能在线，正在执行兜底释放..." -ForegroundColor Yellow
                    & $VenvPython -m backend.gpu_reaper
                }
            }
        } catch {}
    }
}
exit $ServerExitCode