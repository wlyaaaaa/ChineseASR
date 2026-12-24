param(
  [string]$Engine = '',

  [string]$Device = 'cuda:0',

  [switch]$ReceiptOnly
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-NoProxy.ps1')

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
  throw 'Virtual environment not found. Run scripts\install-torch-cu128-direct.ps1 and scripts\setup-core.ps1 first.'
}

$CacheDir = Join-Path $Root 'models\modelscope'
$env:MODELSCOPE_CACHE = $CacheDir
$QwenRevision = 'a04930dbe5419bfee073f7cade734f572689a3a8'

if ($ReceiptOnly -and $Engine -ne 'qwen3-asr-1.7b') {
  throw '-ReceiptOnly currently requires -Engine qwen3-asr-1.7b.'
}

if ($Engine -eq 'qwen3-asr-1.7b') {
  $QwenDir = Join-Path $CacheDir 'Qwen\Qwen3-ASR-1.7B'
  $env:ZH_ASR_QWEN_DIR = $QwenDir
  $env:ZH_ASR_QWEN_REVISION = $QwenRevision
  if (-not (Test-Path -LiteralPath $QwenDir -PathType Container)) {
    if ($ReceiptOnly) {
      throw "Existing Qwen cache not found for receipt-only migration: $QwenDir"
    }
    Invoke-NoProxyCommand -FilePath $Python -ArgumentList @('-c', "import os; from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', revision=os.environ['ZH_ASR_QWEN_REVISION'], local_dir=os.environ['ZH_ASR_QWEN_DIR'], max_workers=8)")
    if ($LASTEXITCODE -ne 0) {
      throw "ModelScope prefetch failed for Qwen/Qwen3-ASR-1.7B@$QwenRevision."
    }
  }

  $ReceiptArgs = @(
    '-m', 'zh_asr.qwen_identity',
    'write-receipt',
    '--model-dir', $QwenDir,
    '--repository', 'Qwen/Qwen3-ASR-1.7B',
    '--revision', $QwenRevision
  )
  Invoke-NoProxyCommand -FilePath $Python -ArgumentList $ReceiptArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Qwen pinned model receipt verification failed for $QwenDir."
  }
  Write-Host "Qwen3-ASR-1.7B weights verified at pinned revision $QwenRevision`: $QwenDir"
  Write-Host "SHA-256 receipt: $(Join-Path $QwenDir 'MODEL_RECEIPT.json')"
  if ($ReceiptOnly) {
    exit 0
  }
}

$Args = @('-m', 'zh_asr', 'warmup', '--device', $Device, '--cache-dir', $CacheDir)
if (-not [string]::IsNullOrWhiteSpace($Engine)) {
  $Args += @('--engine', $Engine)
}
Invoke-NoProxyCommand -FilePath $Python -ArgumentList $Args
if ($LASTEXITCODE -ne 0) {
  throw "Warmup failed for engine '$Engine'."
}
