[CmdletBinding()]
param(
    [ValidateSet('Release', 'Debug')]
    [string]$Configuration = 'Release',
    [switch]$RunTests
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$project = Join-Path $root 'overlay\ChineseASR.CaptionOverlay.csproj'
$testProject = Join-Path $root 'overlay.Tests\ChineseASR.CaptionOverlay.Tests.csproj'
$outputExe = Join-Path $root 'overlay\bin\ChineseASR.CaptionOverlay.exe'

Write-Host "Building ChineseASR Caption Overlay ($Configuration, win-x64, framework-dependent .NET 8)..."
& dotnet build $project -c $Configuration -r win-x64 --no-self-contained
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

if ($Configuration -eq 'Release') {
    if (-not (Test-Path $outputExe)) {
        throw "Expected overlay executable missing at $outputExe"
    }
    Write-Host "Built: $outputExe"
}

if ($RunTests) {
    Write-Host "Running C# overlay unit tests..."
    & dotnet test $testProject -c $Configuration
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet test failed with exit code $LASTEXITCODE"
    }
}
