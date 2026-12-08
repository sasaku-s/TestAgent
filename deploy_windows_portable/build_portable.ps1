<#
.SYNOPSIS
    构建 TestAgent Windows 免安装绿色便携包（基于官方 Python Embeddable Package）。
.EXAMPLE
    .\build_portable.ps1
    .\build_portable.ps1 -Interactive
    .\build_portable.ps1 -IncludeLocalModels -LocalModelCacheDir "D:\Path\To\Models"
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.12.10",
    [string]$PipIndexUrl = "https://pypi.org/simple",
    [switch]$IncludeLocalModels,
    [string]$LocalModelCacheDir = "",
    [switch]$IncludeDbDrivers,
    [switch]$SkipZip,
    [switch]$KeepCache,
    [switch]$Interactive
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Remove-PathSafe {
    param([string]$Target)
    if (-not $Target -or -not (Test-Path $Target)) { return }
    for ($i = 0; $i -lt 3; $i++) {
        try {
            Remove-Item -Recurse -Force -ErrorAction Stop $Target
            return
        }
        catch {
            Start-Sleep -Milliseconds 300
        }
    }
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $Target
}

function Invoke-DownloadAtomic {
    param(
        [string]$Uri,
        [string]$DestPath
    )
    $tmpPath = "$DestPath.downloading"
    Remove-PathSafe -Target $tmpPath
    Invoke-WebRequest -Uri $Uri -OutFile $tmpPath
    if (-not (Test-Path $tmpPath) -or (Get-Item $tmpPath).Length -le 0) {
        Remove-PathSafe -Target $tmpPath
        throw "下载文件为空：$Uri"
    }
    Move-Item -Path $tmpPath -Destination $DestPath -Force
}

function Invoke-PipWithFallback {
    param(
        [string]$PythonExe,
        [string[]]$BaseArgs,
        [string]$PrimaryIndex
    )
    $tsinghua = "https://pypi.tuna.tsinghua.edu.cn/simple"
    $official = "https://pypi.org/simple"
    $fallback = if ($PrimaryIndex -like "*pypi.org*") { $tsinghua } else { $official }

    $cmdArgs = $BaseArgs + @("-i", $PrimaryIndex)
    & $PythonExe @cmdArgs
    if ($LASTEXITCODE -eq 0) { return }

    Write-Host "[提示] 主源 $PrimaryIndex 拉取失败，自动切换备选源重试：$fallback" -ForegroundColor Yellow
    $fallbackArgs = $BaseArgs + @("-i", $fallback)
    & $PythonExe @fallbackArgs
    if ($LASTEXITCODE -ne 0) {
        throw "pip 执行失败（主源与备选源均失败，退出码：$LASTEXITCODE）。"
    }
}

if ($Interactive) {
    Write-Host "=================================================="
    Write-Host "  TestAgent Windows 免安装绿色包一键构建工具"
    Write-Host "=================================================="
    Write-Host "  [1] 轻量 API 版 + 生成 .zip 压缩包（推荐，默认）"
    Write-Host "  [2] 轻量 API 版（跳过压缩，适合本机快速自测）"
    Write-Host "  [3] 纯离线完整版（含 PyTorch 与本地模型依赖）"
    Write-Host ""
    $choice = (Read-Host "请输入选项编号 [1/2/3]（直接回车选 1）").Trim()
    if ([string]::IsNullOrEmpty($choice)) { $choice = "1" }

    switch ($choice) {
        "1" { }
        "2" { $SkipZip = $true }
        "3" {
            $IncludeLocalModels = $true
            $DefaultModels = "D:\AntigravityWorkSpace\ClaudeWorkSpace\SelfStudy\note_qa\models"
            if (-not $LocalModelCacheDir -and (Test-Path $DefaultModels)) {
                Write-Host "[提示] 检测到本机模型缓存：$DefaultModels"
                $LocalModelCacheDir = $DefaultModels
            }
        }
        default {
            Write-Host "[错误] 无效选项：$choice" -ForegroundColor Red
            exit 1
        }
    }
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$TemplatesDir = Join-Path $ScriptDir "templates"
$CacheDir = Join-Path $ScriptDir "build_cache"
$DistRoot = Join-Path $ScriptDir "dist"
$PackageDir = Join-Path $DistRoot "TestAgent-Portable"
$RuntimeDir = Join-Path $PackageDir "runtime"
$AppDir = Join-Path $PackageDir "app"
$DocsDir = Join-Path $PackageDir "docs"
$DataDir = Join-Path $PackageDir "data\default"
$ModelsDir = Join-Path $PackageDir "models"
$ZipOut = Join-Path $DistRoot "TestAgent-Portable-win64.zip"

$BuildSucceeded = $false
$CreatedZipInRun = $false
$ExitCode = 0

# 清理 socks 代理变量避免嵌入式 Python 未装 PySocks 崩溃；国内镜像强制直连绕开海外出口 403
foreach ($proxyVar in @("ALL_PROXY", "all_proxy")) {
    $val = [Environment]::GetEnvironmentVariable($proxyVar, "Process")
    if ($val -and $val.Trim().ToLower().StartsWith("socks")) {
        [Environment]::SetEnvironmentVariable($proxyVar, $null, "Process")
    }
}
$extraBypass = ".cn,pypi.tuna.tsinghua.edu.cn,mirrors.aliyun.com"
$curNoProxy = [Environment]::GetEnvironmentVariable("NO_PROXY", "Process")
$mergedNoProxy = if ($curNoProxy) { "$curNoProxy,$extraBypass" } else { $extraBypass }
[Environment]::SetEnvironmentVariable("NO_PROXY", $mergedNoProxy, "Process")
[Environment]::SetEnvironmentVariable("no_proxy", $mergedNoProxy, "Process")

try {
    New-Item -ItemType Directory -Force -Path $CacheDir, $DistRoot | Out-Null

    # 1. 下载（或复用缓存）Python Embeddable Zip 与 get-pip.py
    $EmbedZipName = "python-$PythonVersion-embed-amd64.zip"
    $EmbedZipPath = Join-Path $CacheDir $EmbedZipName
    $EmbedUrl = "https://www.python.org/ftp/python/$PythonVersion/$EmbedZipName"

    if (-not (Test-Path $EmbedZipPath)) {
        Write-Host "[1/6] 正在下载 Python 嵌入式运行时 ($PythonVersion)..."
        Invoke-DownloadAtomic -Uri $EmbedUrl -DestPath $EmbedZipPath
    } else {
        Write-Host "[1/6] 复用缓存的 Python 嵌入式运行时：$EmbedZipName"
    }

    $GetPipPath = Join-Path $CacheDir "get-pip.py"
    if (-not (Test-Path $GetPipPath)) {
        Write-Host "[1/6] 正在下载 get-pip.py..."
        Invoke-DownloadAtomic -Uri "https://bootstrap.pypa.io/get-pip.py" -DestPath $GetPipPath
    }

    # 2. 重建输出目录并解压嵌入式 Python
    Write-Host "[2/6] 初始化绿色包目录并解压 Python 运行时..."
    Remove-PathSafe -Target $PackageDir
    New-Item -ItemType Directory -Force -Path $PackageDir, $RuntimeDir, $AppDir, $DocsDir, $DataDir, $ModelsDir | Out-Null
    Expand-Archive -Path $EmbedZipPath -DestinationPath $RuntimeDir -Force

    # 3. 改造 ._pth 文件（无 BOM ASCII）：启用 site-packages 并挂载 ..\app
    $ZipInRuntime = Get-ChildItem -Path $RuntimeDir -Filter "python*.zip" | Select-Object -First 1
    if (-not $ZipInRuntime) {
        throw "未在 $RuntimeDir 中找到 python*.zip，无法定位 ._pth 文件。"
    }
    $PthFile = Get-ChildItem -Path $RuntimeDir -Filter "python*._pth" | Select-Object -First 1
    if (-not $PthFile) {
        throw "未在 $RuntimeDir 中找到 python*._pth 文件。"
    }

    $PthLines = @(
        $ZipInRuntime.Name
        "."
        "Lib\site-packages"
        "..\app"
        "import site"
    ) -join "`r`n"
    [System.IO.File]::WriteAllText($PthFile.FullName, $PthLines + "`r`n", [System.Text.Encoding]::ASCII)

    # 4. 安装 pip 与分层依赖（支持自动主备源回退）
    $PythonExe = Join-Path $RuntimeDir "python.exe"
    Write-Host "[3/6] 正在向嵌入式运行时安装 pip / setuptools / wheel..."
    Invoke-PipWithFallback -PythonExe $PythonExe -BaseArgs @($GetPipPath, "--no-warn-script-location") -PrimaryIndex $PipIndexUrl
    # 嵌入式 Python 的 ._pth 会屏蔽 PYTHONPATH，导致 PEP 517 隔离构建源码包（如 jieba）时找不到 setuptools，
    # 因此提前装入 setuptools/wheel 并使用 --no-build-isolation。
    Invoke-PipWithFallback -PythonExe $PythonExe -BaseArgs @("-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location", "setuptools", "wheel") -PrimaryIndex $PipIndexUrl

    $ReqFile = if ($IncludeLocalModels) {
        Join-Path $ProjectRoot "requirements-local.txt"
    } else {
        Join-Path $ProjectRoot "requirements.txt"
    }
    Write-Host "[4/6] 正在安装依赖清单：$(Split-Path -Leaf $ReqFile)..."
    Invoke-PipWithFallback -PythonExe $PythonExe -BaseArgs @("-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location", "--no-build-isolation", "-r", $ReqFile) -PrimaryIndex $PipIndexUrl

    if ($IncludeDbDrivers) {
        Write-Host "[4/6] 正在额外安装外部业务库驱动 (pymysql / psycopg)..."
        Invoke-PipWithFallback -PythonExe $PythonExe -BaseArgs @("-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location", "pymysql>=1.1.0", "psycopg[binary]>=3.1.0") -PrimaryIndex $PipIndexUrl
    }

    # 5. 复制 TestAgent 核心代码（过滤 __pycache__ / *.pyc）
    Write-Host "[5/6] 正在复制业务代码、示例文档与启动脚本..."
    foreach ($file in @("agent.py", "config.py", "main.py", "web_ui.py", "launcher.py")) {
        Copy-Item -Path (Join-Path $ProjectRoot $file) -Destination $AppDir -Force
    }

    foreach ($dirName in @("core", "tools", "prompts")) {
        $SrcSub = Join-Path $ProjectRoot $dirName
        $DstSub = Join-Path $AppDir $dirName
        Copy-Item -Path $SrcSub -Destination $DstSub -Recurse -Force
        Get-ChildItem -Path $DstSub -Recurse -Force -Include "__pycache__", "*.pyc", "*.pyo" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }

    $ProjectDocs = Join-Path $ProjectRoot "docs"
    if (Test-Path $ProjectDocs) {
        foreach ($sample in @("sample_project_ledger.csv", "sample_rag_notes.md")) {
            $SamplePath = Join-Path $ProjectDocs $sample
            if (Test-Path $SamplePath) {
                Copy-Item -Path $SamplePath -Destination $DocsDir -Force
            }
        }
    }

    if ($LocalModelCacheDir -and (Test-Path $LocalModelCacheDir)) {
        Write-Host "[5/6] 正在复制本地模型权重：$LocalModelCacheDir..."
        Copy-Item -Path (Join-Path $LocalModelCacheDir "*") -Destination $ModelsDir -Recurse -Force
    }

    Copy-Item -Path (Join-Path $TemplatesDir "start_web.bat") -Destination $PackageDir -Force
    Copy-Item -Path (Join-Path $TemplatesDir "start_cli.bat") -Destination $PackageDir -Force
    Copy-Item -Path (Join-Path $TemplatesDir "使用说明.txt") -Destination $PackageDir -Force
    Copy-Item -Path (Join-Path $TemplatesDir "workspace.portable.yaml") -Destination (Join-Path $PackageDir "workspace.yaml") -Force
    Copy-Item -Path (Join-Path $TemplatesDir ".env.portable.example") -Destination (Join-Path $PackageDir ".env.example") -Force
    Copy-Item -Path (Join-Path $TemplatesDir ".env.portable.example") -Destination (Join-Path $PackageDir ".env") -Force

    # 6. 可选压缩成 zip 分发包
    if (-not $SkipZip) {
        Remove-PathSafe -Target $ZipOut
        $CreatedZipInRun = $true
        Write-Host "[6/6] 正在压缩生成绿色分发包：$ZipOut..."
        Compress-Archive -Path $PackageDir -DestinationPath $ZipOut -CompressionLevel Optimal
        $SizeMB = [math]::Round((Get-Item $ZipOut).Length / 1MB, 2)
        Write-Host "打包完成！压缩包：$ZipOut ($SizeMB MB)"
    } else {
        Write-Host "[6/6] 已跳过压缩（-SkipZip），解压目录位于：$PackageDir"
    }

    $BuildSucceeded = $true
}
catch {
    Write-Host "`n[失败] $($_.Exception.Message)" -ForegroundColor Red
    $ExitCode = 1
}
finally {
    if (-not $BuildSucceeded) {
        Remove-PathSafe -Target $PackageDir
        if ($CreatedZipInRun) {
            Remove-PathSafe -Target $ZipOut
        }
        if (Test-Path $CacheDir) {
            Get-ChildItem -Path $CacheDir -Filter "*.downloading" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        }
        if (-not $KeepCache) {
            Remove-PathSafe -Target $CacheDir
        }
        if ((Test-Path $DistRoot) -and -not (Get-ChildItem -Path $DistRoot -Force -ErrorAction SilentlyContinue)) {
            Remove-PathSafe -Target $DistRoot
        }
        Write-Host "[清理] 已自动清理本次失败产生的临时文件与残留目录。" -ForegroundColor Yellow
    } elseif (-not $KeepCache) {
        Remove-PathSafe -Target $CacheDir
    }
}

if ($ExitCode -ne 0) {
    exit $ExitCode
}

if ($Interactive) {
    Start-Process explorer.exe -ArgumentList $DistRoot
    Read-Host "`n[完成] 打包结束，按回车键关闭窗口" | Out-Null
}
