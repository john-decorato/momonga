param(
    [string]$WorktreeRoot = (Get-Location).Path,
    [switch]$DryRun,
    [switch]$Strict,
    [switch]$SkipDolt
)

$ErrorActionPreference = "Stop"

$syncPy = Join-Path $PSScriptRoot "sync_beads_github.py"
if (-not (Test-Path -LiteralPath $syncPy -PathType Leaf)) {
    Write-Warning "[beads-sync] Missing $syncPy; skipping."
    exit 0
}

$pyExe = $null
$pyPrefix = @()
$canonical = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA "Python\bin\python.exe" } else { "" }
if ($canonical -and (Test-Path -LiteralPath $canonical -PathType Leaf)) {
    $pyExe = $canonical
} elseif (Get-Command "py" -CommandType Application -ErrorAction SilentlyContinue) {
    $pyExe = (Get-Command "py" -CommandType Application | Select-Object -First 1).Source
    $pyPrefix = @("-3")
} else {
    Write-Warning "[beads-sync] Python 3 not found; skipping."
    if ($Strict) { exit 1 }
    exit 0
}

$pyArgs = @()
$pyArgs += $pyPrefix
$pyArgs += @($syncPy, "--root", $WorktreeRoot)
if ($DryRun) { $pyArgs += "--dry-run" }
if ($Strict) { $pyArgs += "--strict" }
if ($SkipDolt) { $pyArgs += "--skip-dolt" }

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $pyExe @pyArgs
    $rc = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}

exit $rc
