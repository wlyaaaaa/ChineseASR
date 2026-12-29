param(
  [string]$Engine = '',

  [string]$Device = 'cuda:0',

  [switch]$ReceiptOnly
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-NoProxy.ps1')

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($Engine -eq 'caption' -and -not $ReceiptOnly) {
  $Model = 'sense-voice-zh-en-ja-ko-yue-2024-07-17'
  $Dir = Join-Path $Root "models\sherpa-onnx\$Model"
  $Url = "https://huggingface.co/csukuangfj/sherpa-onnx-$Model/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07"
  $Hashes = @{
    'model.int8.onnx' = 'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'
    'tokens.txt' = 'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc'
  }
  New-Item -ItemType Directory -Force -Path $Dir | Out-Null
  foreach ($Name in $Hashes.Keys) {
    $Path = Join-Path $Dir $Name
    if ((Test-Path -LiteralPath $Path -PathType Leaf) -and
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Hashes[$Name]) {
      continue
    }
    $Temp = "$Path.$PID.part"
    try {
      Invoke-NoProxyCommand -FilePath 'curl.exe' -ArgumentList @('-fsSL', "$Url/$Name", '-o', $Temp)
      if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $Temp -Algorithm SHA256).Hash -ne $Hashes[$Name]) {
        throw "Caption model download or SHA-256 verification failed: $Name"
      }
      Move-Item -LiteralPath $Temp -Destination $Path -Force
    } finally {
      if (Test-Path -LiteralPath $Temp) { Remove-Item -LiteralPath $Temp }
    }
  }
  Write-Host "Caption model verified: $Dir"
  return
}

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
