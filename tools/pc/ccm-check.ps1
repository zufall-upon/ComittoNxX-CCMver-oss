<#
ComittoNxX-CCMver を実機で確かめる一式（PC の PowerShell から）。
  1. APK を入れる（-Apk のファイル → 今のフォルダの ComittoNxX-CCMver-debug-arm64.apk → 非公開リポのリリースから gh で取得、の順）
  2. GPU 診断（quick）を adb から動かし、結果ができるまで待つ
  3. 本を開いて数ページめくってもらう（Enter で次へ）
  4. ログを集めて ccm-check-日時-機種\ に置く。-PushLogs なら非公開リポの device-logs ブランチに push
使い方の例:
  powershell -ExecutionPolicy Bypass -File ccm-check.ps1
  powershell -ExecutionPolicy Bypass -File ccm-check.ps1 -Apk .\ComittoNxX-CCMver-debug-arm64.apk -Adb C:\scrcpy\adb.exe -PushLogs
ログには本のファイル名が入るので、非公開リポ以外には出さない。
#>
param(
  [string]$Apk = "",
  [string]$Adb = "adb",
  [string]$Repo = "zufall-upon/ComittoNxX-CCMver",
  [string]$Tag = "",
  [ValidateSet("quick","full")][string]$Mode = "quick",
  [string]$Serial = "",
  [switch]$SkipInstall,
  [switch]$SkipPages,
  [switch]$PushLogs
)
$ErrorActionPreference = "Stop"
$pkg = "com.comicolormate.comittonxx.debug"
$act = "$pkg/src.comitton.fileview.FileSelectActivity"
$remoteDiag = "/sdcard/Android/data/$pkg/cache/ccm-log/gpu-diag-latest.txt"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
function A { if ($Serial) { & $Adb -s $Serial @args } else { & $Adb @args } }

# 端末
$devs = (& $Adb devices) | Select-String "\tdevice$"
if (-not $devs) { throw "端末が見つからない。USBデバッグかワイヤレスデバッグで adb devices に出る状態にして" }
if (-not $Serial -and @($devs).Count -gt 1) { throw "端末が複数。-Serial で選んで: $($devs -join ', ')" }
$model = (A shell getprop ro.product.model).Trim()
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = Join-Path (Get-Location) ("ccm-check-$stamp-" + ($model -replace '[^\w\-]','_'))
New-Item -ItemType Directory -Force $out | Out-Null
Write-Host "端末: $model → $out"

# 1. 入れる
if (-not $SkipInstall) {
  if (-not $Apk -and (Test-Path ".\ComittoNxX-CCMver-debug-arm64.apk")) { $Apk = (Resolve-Path ".\ComittoNxX-CCMver-debug-arm64.apk").Path }
  if (-not $Apk) {
    $dl = Join-Path $env:TEMP "ccm-apk-$stamp"
    New-Item -ItemType Directory -Force $dl | Out-Null
    $tagArgs = @(); if ($Tag) { $tagArgs = @($Tag) }
    gh release download @tagArgs -R $Repo -p "*.apk" -D $dl
    $Apk = (Get-ChildItem $dl -Filter *.apk | Select-Object -First 1).FullName
  }
  Write-Host "入れる: $Apk"
  A install -r $Apk
}

# 2. GPU 診断
A logcat -c
A shell rm -f $remoteDiag | Out-Null
A shell am force-stop $pkg
A shell am start -n $act --es ccm_gpu_diag $Mode | Out-Null
Write-Host "GPU診断($Mode)中… 初回はモデルの展開があるので数分かかる。画面はそのままで待って"
$t0 = Get-Date; $done = $false
while (((Get-Date) - $t0).TotalMinutes -lt 40) {
  Start-Sleep -Seconds 10
  $ls = (A shell "ls $remoteDiag 2>/dev/null")
  if ($ls -match "gpu-diag-latest") { $done = $true; break }
  Write-Host ("  {0:N0}秒" -f ((Get-Date) - $t0).TotalSeconds)
}
if ($done) { A pull $remoteDiag (Join-Path $out "gpu-diag.txt") | Out-Null; Write-Host "診断結果を取った" }
else { Write-Host "40分待っても診断結果ができなかった（ログだけ集める）" }

# 3. 数ページ
if (-not $SkipPages) {
  Write-Host ""
  Write-Host "本を1冊開いて、5ページほどめくって。1ページごとに着色と動きが出るまで待つ。"
  Read-Host "終わったら Enter"
}

# 4. ログ
A logcat -d -v time -s CCM:V AndroidRuntime:E DEBUG:E | Out-File -Encoding utf8 (Join-Path $out "logcat-ccm.txt")
A exec-out run-as $pkg cat files/ccm-diag.txt | Out-File -Encoding utf8 (Join-Path $out "ccm-diag.txt")
@(
  "model=$model",
  "soc=" + (A shell getprop ro.soc.model).Trim(),
  "hardware=" + (A shell getprop ro.hardware).Trim(),
  "android=" + (A shell getprop ro.build.version.release).Trim(),
  "app=" + ((A shell dumpsys package $pkg) | Select-String "versionName" | Select-Object -First 1).ToString().Trim()
) | Set-Content -Encoding UTF8 (Join-Path $out "device.txt")
(A shell cat /proc/meminfo) | Select-Object -First 3 | Add-Content -Encoding UTF8 (Join-Path $out "device.txt")
Write-Host "集めた: $out"

if ($PushLogs) {
  $wk = Join-Path $env:TEMP "ccm-logs-$stamp"
  gh repo clone $Repo $wk -- --depth 1 --no-checkout | Out-Null
  Push-Location $wk
  try {
    git ls-remote --exit-code --heads origin device-logs *> $null
    if ($LASTEXITCODE -eq 0) { git fetch -q --depth 1 origin device-logs; git checkout -q -B device-logs FETCH_HEAD }
    else { git checkout -q --orphan device-logs; git rm -rq --cached . 2>$null }
    $dst = Join-Path $wk ("logs/" + (Split-Path $out -Leaf))
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item (Join-Path $out "*") $dst
    git add logs
    git commit -q -m "device logs $model $stamp"
    git push -q origin device-logs
    Write-Host "device-logs ブランチに push した（非公開リポ）"
  } finally { Pop-Location }
}
