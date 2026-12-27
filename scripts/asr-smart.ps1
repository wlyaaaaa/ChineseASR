param(
  [Parameter(Mandatory = $true)]
  [string]$Audio,
  [ValidateSet('strict', 'quick', 'long-strict')]
  [string]$Mode = 'strict',
  [string]$Engine = '',
  [string]$PrimaryEngine = '',
  [string]$SecondaryEngine = '',
  [string]$Profile = '',
  [Nullable[int]]$ChannelIndex = $null,
  [switch]$Important,
  [string]$Device = 'cuda:0',
  [string]$OutRoot = '',
  [string]$CacheDir = '',
  [ValidateSet('127.0.0.1')]
  [string]$HostName = '127.0.0.1',
  [int]$Port = 18666,
  [int]$WaitSec = 15,
  [int]$StartupTimeoutSec = 30,
  [int]$PollIntervalSec = 2,
  [int]$ChunkSec = 300,
  [int]$OverlapSec = 1,
  [switch]$AllowGpuConflicts,
  [switch]$Force,
  [switch]$Json,
  [string]$ExpectedAudioSha256 = ''
)

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-NoProxy.ps1')
$PreviousProxyEnvironment = @(
  'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy', 'NO_PROXY', 'no_proxy' | ForEach-Object {
    [pscustomobject]@{ Name = $_; Value = [Environment]::GetEnvironmentVariable($_, 'Process') }
  }
)
try {
Clear-ProxyEnv

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
  $Python = 'python'
}

$AudioPath = (Resolve-Path -LiteralPath $Audio).Path
$StateDir = Join-Path $Root 'outputs\api'
$BaseUrl = "http://$HostName`:$Port"

function Invoke-AsrApi {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Method,
    [Parameter(Mandatory = $true)]
    [string]$Uri,
    [object]$Body = $null
  )

  if ($null -eq $Body) {
    return Invoke-RestMethod -Method $Method -Uri $Uri -TimeoutSec 5
  }

  $JsonBody = $Body | ConvertTo-Json -Depth 8
  # Submission probes duration (up to 30 s), hashes the source and persists the queue.
  return Invoke-RestMethod -Method $Method -Uri $Uri -ContentType 'application/json; charset=utf-8' -Body $JsonBody -TimeoutSec 60
}

function Test-AsrApi {
  try {
    $Health = Invoke-AsrApi -Method 'GET' -Uri "$BaseUrl/health"
  } catch {
    return $false
  }
  $RequiredFields = @('active_job_id', 'active_job_status', 'queue_length', 'gpu_conflicts', 'persistence')
  if ($Health.status -ne 'ok' -or @($RequiredFields | Where-Object { $_ -notin $Health.PSObject.Properties.Name }).Count -gt 0) {
    throw '该端口响应不符合 ChineseASR 接口，请核对端口及服务版本。'
  }
  return $true
}

function Assert-AsrPortBindable {
  $Listener = $null
  try {
    $IpAddress = [System.Net.IPAddress]::Parse($HostName)
    $Listener = [System.Net.Sockets.TcpListener]::new($IpAddress, $Port)
    $Listener.Start()
  } catch {
    throw "ChineseASR cannot bind ${HostName}:$Port. Check Windows excluded port ranges and current listeners. $($_.Exception.Message)"
  } finally {
    if ($null -ne $Listener) {
      $Listener.Stop()
    }
  }
}

function Start-AsrApi {
  param([string]$RequestStart)
  if ($RequestStart) {
    if ((& $RequestStart) -eq 'no_interactive_session') { return 'no_interactive_session' }
  } else {
    Assert-AsrPortBindable
    $Args = @(
      '-m', 'zh_asr',
      'serve',
      '--host', $HostName,
      '--port', "$Port",
      '--state-dir', ('"{0}"' -f $StateDir)
    )
    Start-Process -FilePath $Python -ArgumentList $Args -WorkingDirectory $Root -WindowStyle Hidden | Out-Null
  }

  $StartupWait = [Diagnostics.Stopwatch]::StartNew()
  while ($StartupWait.Elapsed.TotalSeconds -lt $StartupTimeoutSec) {
    if (Test-AsrApi) {
      return
    }
    Start-Sleep -Milliseconds 500
  }
  throw "ASR API did not become ready within $StartupTimeoutSec seconds: $BaseUrl"
}

if (-not (Test-AsrApi)) {
  $Hook = Join-Path $StateDir 'request-start.ps1'
  if ($Port -eq 18666 -and (Get-Process -Id $PID).SessionId -eq 0 -and
      (Test-Path -LiteralPath $Hook -PathType Leaf)) {
    try {
      $StartStatus = Start-AsrApi -RequestStart $Hook
    } catch {
      if (-not $Json) { throw }
      @{status='failed'; error='local_api_start_failed'} | ConvertTo-Json
      exit 1
    }
    if ($StartStatus -eq 'no_interactive_session') {
      if (-not $Json) { throw 'No interactive session. Retry after sign-in.' }
      @{status='queued'; reason=$StartStatus} | ConvertTo-Json
      return
    }
  } else {
    Start-AsrApi
  }
}

if ($AllowGpuConflicts) {
  Write-Warning 'AllowGpuConflicts is a legacy compatibility option and does not bypass LocalGpuBroker.'
}

$Payload = [ordered]@{
  audio = $AudioPath
  mode = $Mode
  device = $Device
  chunk_sec = $ChunkSec
  overlap_sec = $OverlapSec
  force = [bool]$Force
  allow_gpu_conflicts = [bool]$AllowGpuConflicts
}
if ($ExpectedAudioSha256) { $Payload.expected_audio_sha256 = $ExpectedAudioSha256 }
if ($Engine) {
  $Payload.engine = $Engine
}
if ($PrimaryEngine) {
  $Payload.primary_engine = $PrimaryEngine
}
if ($SecondaryEngine) {
  $Payload.secondary_engine = $SecondaryEngine
}
if ($Profile) {
  $Payload.profile = $Profile
}
if ($null -ne $ChannelIndex) { $Payload.channel_index = [int]$ChannelIndex }
if ($Important) { $Payload.important = $true }
if ($OutRoot) {
  if ([System.IO.Path]::IsPathRooted($OutRoot)) {
    $OutRootPath = $OutRoot
  } else {
    $OutRootPath = Join-Path (Get-Location) $OutRoot
  }
  $OutRootPath = [System.IO.Path]::GetFullPath($OutRootPath)
  New-Item -ItemType Directory -Force -Path $OutRootPath | Out-Null
  $Payload.out_root = $OutRootPath
}
if ($CacheDir) {
  $Payload.cache_dir = (Resolve-Path -LiteralPath $CacheDir).Path
}

try {
  $Submit = Invoke-AsrApi -Method 'POST' -Uri "$BaseUrl/jobs/transcribe" -Body $Payload
} catch {
  if (-not $Json) { throw }
  $Cause = $_.Exception.GetType().Name
  if ($_.Exception.Response.StatusCode) { $Cause = "http_$([int]$_.Exception.Response.StatusCode)" }
  if ($_.ErrorDetails.Message -match 'source_audio_changed') {
    @{status='failed'; error='source_audio_changed'} | ConvertTo-Json
    exit 1
  }
  @{status='failed'; error="local_submit_$Cause"} | ConvertTo-Json
  exit 1
}
$StatusUri = "$BaseUrl/jobs/$($Submit.job.job_id)"
$Status = $Submit
$JobWait = [Diagnostics.Stopwatch]::StartNew()
while ($JobWait.Elapsed.TotalSeconds -lt $WaitSec) {
  $Job = $Status.job
  if ($Job.status -in @('succeeded', 'failed', 'blocked', 'canceled')) {
    break
  }
  Start-Sleep -Seconds $PollIntervalSec
  $Status = Invoke-AsrApi -Method 'GET' -Uri $StatusUri
}

$FinalJob = $Status.job
$Result = [ordered]@{
  status = $FinalJob.status
  evidence_status = $FinalJob.evidence_status
  evidence_failures = $FinalJob.evidence_failures
  objective_outcome = $FinalJob.objective_outcome
  audio_result_status = $FinalJob.audio_result_status
  objective_execution_status = $FinalJob.objective_execution_status
  job_id = $FinalJob.job_id
  out_dir = $FinalJob.out_dir
  outputs = $FinalJob.outputs
  cloud_review = $FinalJob.cloud_review
  message = $FinalJob.message
  deduplicated = [bool]$Submit.deduplicated
  next_status_command = "Invoke-RestMethod -Uri '$StatusUri'"
}

if ($Json) {
  $Result | ConvertTo-Json -Depth 8
} else {
  Write-Host "Status: $($Result.status)"
  Write-Host "Evidence: $($Result.evidence_status)"
  Write-Host "Objective: $($Result.objective_outcome)"
  Write-Host "Job: $($Result.job_id)"
  Write-Host "Output: $($Result.out_dir)"
  if ($Result.cloud_review.status -eq 'pending_ai_session') {
    Write-Host "Cloud review: $($Result.cloud_review.message)"
    Write-Host "Cloud command: $($Result.cloud_review.next_command)"
  }
  if ($Result.outputs) {
    $Result.outputs.PSObject.Properties | ForEach-Object {
      Write-Host "$($_.Name): $($_.Value)"
    }
  }
  if ($Result.message) {
    Write-Host "Message: $($Result.message)"
  }
  Write-Host "Next: $($Result.next_status_command)"
}

if ($FinalJob.status -in @('failed', 'blocked', 'canceled')) {
  exit 1
}
} finally {
  foreach ($entry in $PreviousProxyEnvironment) {
    if ($null -eq $entry.Value) {
      Remove-Item -LiteralPath "Env:$($entry.Name)" -ErrorAction SilentlyContinue
    } else {
      [Environment]::SetEnvironmentVariable($entry.Name, $entry.Value, 'Process')
    }
  }
}
