# OpenCuda · 额度探针（由 automation 的 shell 动作调用）
#
# ⚠️ **automation 的 shell 动作跑在 Windows PowerShell 里**（实测：
#    `pwd` 输出是 PowerShell 的表格格式；`/tmp` 不存在；`~` = C:\Users\22909；
#    工作目录 = 仓库根）。
#    → 这里必须写 **PowerShell 语法**，不能写 POSIX（`2>/dev/null`、
#      `command -v`、`printf` 在 PowerShell 里都不认）。
#    → 本文件也**不能**用 PowerShell 的文本管道写含中文的内容（§见 docs/agents/README.md）。
#
# 用途：每 30 分钟把额度快照追加进 .harness/quota.log（该文件被 .gitignore 的 *.log 挡住）。
# **零模型 token 消耗**（纯 HTTP + 纯 shell）。

$ErrorActionPreference = 'SilentlyContinue'

$repo = 'D:/workspace/github/OpenCuda'
if (-not (Test-Path $repo)) { $repo = (Get-Location).Path }
Set-Location $repo

$ts  = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
$out = & python tools/quota/minimax_quota.py --quiet 2>&1 | Out-String
if (-not $out) { $out = '(quota query produced no output)' }

$line = $ts + '  ' + ($out -replace "`r?`n", ' ').Trim()
Add-Content -Path (Join-Path $repo '.harness/quota.log') -Value $line -Encoding UTF8
