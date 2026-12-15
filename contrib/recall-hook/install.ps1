<#
.SYNOPSIS
  codemem recall-hook 安装脚本（Windows，v1 保守版）。
.DESCRIPTION
  只拷文件、只打印配置片段、只做只读探针——不修改任何宿主配置文件
  （WorkBuddy settings.json / opencode.jsonc 等一律由人按片段手工合并）。

  拷贝目标（均在 -TargetHome 下，存在且内容不同时先备份为 .bak-<stamp>，绝不覆盖）：
    .codebuddy/hooks/codemem_recall.py
    .config/opencode/plugins/codemem-recall-lite/index.js
    .codemem/hook_regression.json / semantic_regression.json（不存在时才拷）

  -DryRun 只打印计划、不写任何文件、不跑探针。
  语义档（可选）：模型文件 model.onnx+tokenizer.json 放到
  .codemem/onnx/bge-small-zh-v1.5/（Release 的 codemem-bge-model.zip），
  依赖 pip install numpy onnxruntime tokenizers；缺失时 hook 自动降级纯关键词。
.PARAMETER TargetHome
  目标主目录（默认 $HOME；测试可用临时目录）。
.PARAMETER PythonPath
  解释器路径覆盖（默认按 CODEMEM_PYTHON 环境变量 → 常见安装位 → PATH 探测）。
.PARAMETER DryRun
  只打印计划与配置片段，不写文件、不跑探针。
.EXAMPLE
  powershell -File install.ps1 -DryRun
  powershell -File install.ps1
#>
param(
    [string]$TargetHome = $HOME,
    [string]$PythonPath = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Resolve-Python {
    if ($PythonPath) { return $PythonPath }
    if ($env:CODEMEM_PYTHON) { return $env:CODEMEM_PYTHON }
    $cand = Join-Path $TargetHome "AppData\Local\Programs\Python\Python312\python.exe"
    if (Test-Path $cand) { return $cand }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike "*WindowsApps*") { return $cmd.Source }
    $cmd3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($cmd3 -and $cmd3.Source -notlike "*WindowsApps*") { return $cmd3.Source }
    return $null
}

function Copy-WithBackup {
    param([string]$Src, [string]$Dst)
    $parent = Split-Path -Parent $Dst
    if ($DryRun) {
        Write-Host "[dry-run] copy $Src -> $Dst"
        return
    }
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    if (Test-Path $Dst) {
        $same = (Get-FileHash $Src).Hash -eq (Get-FileHash $Dst).Hash
        if ($same) {
            Write-Host "skip (identical): $Dst"
            return
        }
        $bak = "$Dst.bak-$Stamp"
        Copy-Item $Dst $bak
        Write-Host "backup: $Dst -> $bak"
    }
    Copy-Item $Src $Dst -Force
    Write-Host "copied: $Dst"
}

$hookSrc = Join-Path $Here "codemem_recall.py"
$pluginSrc = Join-Path $Here "opencode-plugin\index.js"
$hookDst = Join-Path $TargetHome ".codebuddy\hooks\codemem_recall.py"
$pluginDst = Join-Path $TargetHome ".config\opencode\plugins\codemem-recall-lite\index.js"

Write-Host "== codemem recall-hook install (target: $TargetHome) =="
Copy-WithBackup $hookSrc $hookDst
Copy-WithBackup $pluginSrc $pluginDst
foreach ($name in @("hook_regression.json", "semantic_regression.json")) {
    $src = Join-Path $Here $name
    $dst = Join-Path $TargetHome ".codemem\$name"
    if ((Test-Path $dst) -and -not $DryRun) {
        Write-Host "skip (exists, reference sets are machine-specific): $dst"
    } else {
        Copy-WithBackup $src $dst
    }
}

$modelDir = Join-Path $TargetHome ".codemem\onnx\bge-small-zh-v1.5"
if (Test-Path (Join-Path $modelDir "model.onnx")) {
    Write-Host "semantic model: present ($modelDir)"
} else {
    Write-Host "semantic model: MISSING - download codemem-bge-model.zip from the fork Release"
    Write-Host "  and unzip model.onnx + tokenizer.json into $modelDir"
    Write-Host "  then: pip install numpy onnxruntime tokenizers  (hook degrades to keyword-only until then)"
}

Write-Host "`n== host registration snippets (merge by hand; this script does not edit configs) =="
Write-Host @"
WorkBuddy  (~/.workbuddy/settings.json, merge into existing hooks object):
  "UserPromptSubmit": [
    { "hooks": [
        { "type": "command",
          "command": "\"<python>\" \"<TargetHome>\.codebuddy\hooks\codemem_recall.py\"",
          "timeout": 15, "statusMessage": "Recalling codemem" }
    ]}
  ]

OpenCode  (~/.config/opencode/opencode.jsonc, mcp.servers):
  "codemem": {
    "type": "local",
    "command": ["<node>", "<global-npm>\\codemem\\dist\\index.js", "mcp"]
  }
  Plugin is auto-discovered from ~/.config/opencode/plugins/codemem-recall-lite/ - no plugins[] entry needed.
"@

if ($DryRun) {
    Write-Host "`n[dry-run] no files written, probe skipped."
    return
}

$python = Resolve-Python
if (-not $python) {
    Write-Warning "no usable python found (WindowsApps stub ignored); set CODEMEM_PYTHON or -PythonPath, then probe manually:"
    Write-Warning "  echo '{""prompt"":""codemem 中文检索""}' | & <python> $hookDst --host=plain"
    return
}
Write-Host "`n== probe (python: $python) =="
$payload = '{"prompt":"hooks 配置写在哪个 settings.json 才会被加载"}'
$out = $payload | & $python $hookDst --host=plain 2>$null | Out-String
if ($out -match '#\d+') {
    Write-Host "probe PASS: recall context returned"
} else {
    Write-Warning "probe WARN: no recalled entry in output (empty library? wrong DB?); raw probe output:"
    Write-Warning $out
}
