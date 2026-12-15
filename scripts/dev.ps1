$ErrorActionPreference = "Stop"

$devPy = Join-Path $PSScriptRoot "dev.py"
if (-not (Test-Path -LiteralPath $devPy -PathType Leaf)) {
    [Console]::Error.WriteLine("ERROR: missing $devPy")
    exit 1
}

function Resolve-MomongaPython {
    $candidates = New-Object System.Collections.Generic.List[string]
    $candidates.Add("C:\Users\jd537\AppData\Local\Python\bin\python.exe")
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $localCand = Join-Path $env:LOCALAPPDATA "Python\bin\python.exe"
        if (-not $candidates.Contains($localCand)) {
            $candidates.Add($localCand)
        }
    }

    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            return @{ Exe = $cand; Prefix = @() }
        }
    }

    foreach ($name in @("python3", "python")) {
        $cmd = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $cmd -and $cmd.Source -notlike "*\WindowsApps\*") {
            return @{ Exe = $cmd.Source; Prefix = @() }
        }
    }

    $pyLauncher = Get-Command "py" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $pyLauncher) {
        return @{ Exe = $pyLauncher.Source; Prefix = @("-3") }
    }

    return $null
}

$pyInfo = Resolve-MomongaPython
if ($null -eq $pyInfo) {
    [Console]::Error.WriteLine("ERROR: Python 3 executable not found (checked C:\Users\jd537\AppData\Local\Python\bin\python.exe, %LOCALAPPDATA%\Python\bin\python.exe, PATH, and py launcher).")
    exit 1
}

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $prefix = $pyInfo.Prefix
    if ($prefix.Count -gt 0) {
        & $pyInfo.Exe @prefix $devPy @args
    } else {
        & $pyInfo.Exe $devPy @args
    }
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}

exit $exitCode
