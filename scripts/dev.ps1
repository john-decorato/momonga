$ErrorActionPreference = "Stop"

$devPy = Join-Path $PSScriptRoot "dev.py"
if (-not (Test-Path -LiteralPath $devPy -PathType Leaf)) {
    [Console]::Error.WriteLine("ERROR: missing $devPy")
    exit 1
}

$localPy = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA "Python\bin\python.exe" } else { "" }
if ($localPy -and (Test-Path -LiteralPath $localPy -PathType Leaf)) {
    $pyExe = $localPy
    $pyPrefix = @()
} elseif (Get-Command "py" -CommandType Application -ErrorAction SilentlyContinue) {
    $pyExe = (Get-Command "py" -CommandType Application | Select-Object -First 1).Source
    $pyPrefix = @("-3")
} else {
    [Console]::Error.WriteLine("ERROR: Python 3 not found at %LOCALAPPDATA%\Python\bin\python.exe or via py -3.")
    exit 1
}

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    if ($pyPrefix.Count -gt 0) {
        & $pyExe @pyPrefix $devPy @args
    } else {
        & $pyExe $devPy @args
    }
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}

exit $exitCode
