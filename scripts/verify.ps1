$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\jd537\AppData\Local\Python\bin\python.exe"
$ClangFormat = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-format.exe"
$Sanitizer = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"

if ((Test-Path -LiteralPath (Join-Path $Root ".git") -PathType Leaf) -and
    -not (Test-Path -LiteralPath (Join-Path $Root "third_party") -PathType Container)) {
    $setupScript = Join-Path $Root "scripts\worktree_setup.ps1"
    if (Test-Path -LiteralPath $setupScript -PathType Leaf) {
        & $setupScript -WorktreeRoot $Root
    }
}

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()

function Run-Step {
    param([string]$Title, [scriptblock]$Body)
    Write-Host "=== $Title ==="
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Body
    $sw.Stop()
    Write-Host ("[STEP TIME] {0}: {1:F2}s" -f $Title, $sw.Elapsed.TotalSeconds)
}

function Invoke-BuildWithPtxasWatchdog {
    param(
        [string]$BuildCmd,
        [int]$MaxPtxasRamMB = 12288,
        [int]$MaxPtxasCpuSec = 300
    )
    $proc = Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", $BuildCmd) -NoNewWindow -PassThru
    $null = $proc.Handle
    $maxBytes = [int64]$MaxPtxasRamMB * 1MB
    while (-not $proc.HasExited) {
        $ptxProcs = Get-Process -Name ptxas -ErrorAction SilentlyContinue
        foreach ($p in $ptxProcs) {
            $ramBytes = $p.WorkingSet64
            $cpuSec = if ($null -ne $p.CPU) { [double]$p.CPU } else { 0.0 }
            if ($ramBytes -gt $maxBytes -or $cpuSec -gt $MaxPtxasCpuSec) {
                $cmdLine = ""
                try {
                    $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $($p.Id)" -ErrorAction SilentlyContinue
                    if ($null -ne $cim) { $cmdLine = $cim.CommandLine }
                } catch {}
                & taskkill /T /F /PID $proc.Id 2>$null | Out-Null
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                if (Test-Path "$Root\build\build.log") {
                    Get-Content "$Root\build\build.log" -Tail 60
                }
                $ramMB = [math]::Round($ramBytes / 1MB, 0)
                throw ("ptxas watchdog aborted runaway compile (PID={0}, RAM={1}MB/{2}MB, CPU={3:F1}s/{4}s, cmd={5}). Mark loop-body PBRT_HD callees PBRT_HD_NOINLINE or split special-tier kernels." -f $p.Id, $ramMB, $MaxPtxasRamMB, $cpuSec, $MaxPtxasCpuSec, $cmdLine)
            }
        }
        Start-Sleep -Seconds 3
    }
    $proc.WaitForExit()
    return $proc.ExitCode
}

function Quote-WinArg {
    param([string]$Arg)
    if ($Arg -eq "") { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    return '"' + ($Arg -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

function Start-CapturedProcess {
    param(
        [string]$FilePath,
        [string[]]$ArgList,
        [string]$WorkingDirectory,
        [string]$StdOutPath,
        [string]$StdErrPath
    )
    if ($null -ne $ArgList -and $ArgList.Count -gt 0) {
        $argString = (($ArgList | ForEach-Object { Quote-WinArg $_ }) -join " ")
        $proc = Start-Process -FilePath $FilePath -ArgumentList $argString -WorkingDirectory $WorkingDirectory -RedirectStandardOutput $StdOutPath -RedirectStandardError $StdErrPath -NoNewWindow -PassThru
    } else {
        $proc = Start-Process -FilePath $FilePath -WorkingDirectory $WorkingDirectory -RedirectStandardOutput $StdOutPath -RedirectStandardError $StdErrPath -NoNewWindow -PassThru
    }
    $null = $proc.Handle
    return $proc
}

function Invoke-SanitizerMatrixParallel {
    param(
        [array]$Cases,
        [int]$MaxConcurrency = 3
    )
    $queue = [System.Collections.Queue]::new()
    foreach ($c in $Cases) { $queue.Enqueue($c) }
    $active = [System.Collections.Generic.List[object]]::new()
    $failures = [System.Collections.Generic.List[string]]::new()

    try {
        while (($queue.Count -gt 0 -and $failures.Count -eq 0) -or $active.Count -gt 0) {
            while ($queue.Count -gt 0 -and $active.Count -lt $MaxConcurrency -and $failures.Count -eq 0) {
                $item = $queue.Dequeue()
                $sw = [System.Diagnostics.Stopwatch]::StartNew()
                $proc = Start-CapturedProcess -FilePath $Sanitizer -ArgList $item.ArgList -WorkingDirectory $Root -StdOutPath $item.OutLog -StdErrPath $item.ErrLog
                $active.Add([pscustomobject]@{ Item = $item; Proc = $proc; Sw = $sw })
            }

            Start-Sleep -Milliseconds 150

            for ($i = $active.Count - 1; $i -ge 0; $i--) {
                $entry = $active[$i]
                if (-not $entry.Proc.HasExited) { continue }
                $entry.Proc.WaitForExit()
                $entry.Sw.Stop()
                $exitCode = $entry.Proc.ExitCode
                $outText = if (Test-Path $entry.Item.OutLog) { Get-Content -Raw $entry.Item.OutLog -ErrorAction SilentlyContinue } else { "" }
                $errText = if (Test-Path $entry.Item.ErrLog) { Get-Content -Raw $entry.Item.ErrLog -ErrorAction SilentlyContinue } else { "" }
                $combined = "$outText`n$errText"

                $failed = $false
                $summaryOk = if ($entry.Item.Tool -eq "racecheck") {
                    $combined -match "RACECHECK SUMMARY:\s+0 hazards"
                } else {
                    $combined -match "ERROR SUMMARY:\s+0 errors"
                }
                if ($entry.Item.IsTestCore) {
                    if ($exitCode -eq 11 -or ($exitCode -ne 0 -and $exitCode -ne 2) -or
                        $combined -notmatch "Summary:\s+passed=[1-9]\d*,\s+failed=0" -or
                        -not $summaryOk) {
                        $failed = $true
                    }
                } else {
                    if ($exitCode -ne 0 -or -not $summaryOk) {
                        $failed = $true
                    }
                }

                if ($failed) {
                    Write-Host $combined
                    $failures.Add(("compute-sanitizer {0} failed (exit={1})" -f $entry.Item.Name, $exitCode))
                } else {
                    Write-Host ("  [OK] compute-sanitizer {0} ({1:F2}s)" -f $entry.Item.Name, $entry.Sw.Elapsed.TotalSeconds)
                }
                $active.RemoveAt($i)
            }
        }
    } finally {
        foreach ($entry in $active) {
            if (-not $entry.Proc.HasExited) {
                try { & taskkill /T /F /PID $entry.Proc.Id 2>$null | Out-Null } catch {}
            }
        }
    }

    if ($failures.Count -gt 0) {
        throw ($failures -join "; ")
    }
}

Run-Step "1. Configure & Build (momonga + test_host + test_core)" {
    & $Python "$Root\scripts\_toolchain.py" ensure-sccache --root $Root --quiet
    if (-not (Test-Path "$Root\build")) {
        New-Item -ItemType Directory -Path "$Root\build" -Force | Out-Null
    }
    $needConfigure = (-not (Test-Path "$Root\build\CMakeCache.txt")) -or (-not (Test-Path "$Root\build\build.ninja"))
    $configurePrefix = if ($needConfigure) { "cmake --preset windows-release && " } else { "" }
    $buildCmd = "set `"PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%`" && set `"SCCACHE_BASEDIRS=$Root`" && if not defined SCCACHE_CACHE_SIZE set `"SCCACHE_CACHE_SIZE=20G`" && call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && cd /d `"$Root`" && ${configurePrefix}cmake --build build > build\build.log 2>&1"
    $buildExit = Invoke-BuildWithPtxasWatchdog -BuildCmd $buildCmd
    if ($buildExit -ne 0) {
        Get-Content "$Root\build\build.log" -Tail 60
        throw "Build failed (exit=$buildExit)"
    }
}

$testCoreOut = "$Root\build\verify_test_core.stdout.log"
$testCoreErr = "$Root\build\verify_test_core.stderr.log"
$testCoreSw = [System.Diagnostics.Stopwatch]::StartNew()
$testCoreProc = Start-CapturedProcess -FilePath "$Root\build\test_core.exe" -ArgList @() -WorkingDirectory $Root -StdOutPath $testCoreOut -StdErrPath $testCoreErr

try {
    Run-Step "2. GPU Lint, Test Integrity, Zero-Warning & Full-Binary ptxas Gate" {
        & $Python "$Root\scripts\check_gpu_rules.py" `
            --root $Root `
            --check-ptxas "$Root\build\build.log" `
            --check-warnings "$Root\build\build.log" `
            --require-ptxas `
            --ptxas-exe "$Root\build\momonga.exe" `
            --ptxas-exe "$Root\build\test_core.exe"
        if ($LASTEXITCODE -ne 0) { throw "GPU lint, warning, test integrity, or ptxas spill check failed" }

        & $Python "$Root\scripts\audit_test_signal.py" --root $Root --fail-on-hazards
        if ($LASTEXITCODE -ne 0) { throw "Test signal hazard check failed" }

        $AstGrepCmd = Get-Command ast-grep -ErrorAction SilentlyContinue
        $AstGrep = if ($AstGrepCmd) { $AstGrepCmd.Source } elseif (Test-Path "$env:USERPROFILE\.local\bin\ast-grep.exe") { "$env:USERPROFILE\.local\bin\ast-grep.exe" } else { $null }
        if (-not $AstGrep) { throw "ast-grep executable not found (checked PATH and ~/.local/bin/ast-grep.exe)" }
        Push-Location $Root
        try {
            & $AstGrep scan --report-style short "$Root\src" "$Root\tests"
            if ($LASTEXITCODE -ne 0) { throw "ast-grep structural lint failed" }
        } finally {
            Pop-Location
        }

        & $Python "$Root\scripts\check_duplication.py" --root $Root --fail-on-clones
        if ($LASTEXITCODE -ne 0) { throw "Diff-scoped duplication check failed" }

        & $Python "$Root\scripts\check_size_and_complexity.py" --root $Root --fail-on-complexity
        if ($LASTEXITCODE -ne 0) { throw "Diff-scoped function complexity check failed" }
    }

    Run-Step "3. clang-format Check" {
        $srcFiles = Get-ChildItem -Path "$Root\src","$Root\tests" -Recurse -Include *.h,*.hpp,*.cpp,*.cuh,*.cu | ForEach-Object { $_.FullName }
        & $ClangFormat --dry-run --Werror $srcFiles
        if ($LASTEXITCODE -ne 0) { throw "clang-format check failed" }
        Write-Host "clang-format: OK ($($srcFiles.Count) files)"
    }

    Run-Step "4. Parallel clang-tidy Check (WarningsAsErrors)" {
        & $Python "$Root\scripts\run_clang_tidy.py" --root $Root
        if ($LASTEXITCODE -ne 0) { throw "clang-tidy check failed" }
    }

    Run-Step "5. Host & GPU Unit/Oracle Suites (Full Unfiltered)" {
        & "$Root\build\test_host.exe"
        if ($LASTEXITCODE -ne 0) { throw "test_host.exe failed" }

        $testCoreProc.WaitForExit()
        $testCoreSw.Stop()
        if (Test-Path $testCoreOut) { Get-Content $testCoreOut }
        if (Test-Path $testCoreErr) {
            $errBody = Get-Content -Raw $testCoreErr -ErrorAction SilentlyContinue
            if (-not [string]::IsNullOrWhiteSpace($errBody)) { Write-Host $errBody }
        }
        Write-Host ("  [INFO] test_core.exe wall (overlapped with steps 2-5a): {0:F2}s" -f $testCoreSw.Elapsed.TotalSeconds)
        if ($testCoreProc.ExitCode -ne 0) { throw "test_core.exe failed (exit=$($testCoreProc.ExitCode))" }
    }
} finally {
    if ($null -ne $testCoreProc -and -not $testCoreProc.HasExited) {
        try { & taskkill /T /F /PID $testCoreProc.Id 2>$null | Out-Null } catch {}
    }
    foreach ($logTmp in @($testCoreOut, $testCoreErr)) {
        if (Test-Path $logTmp) { Remove-Item $logTmp -Force -ErrorAction SilentlyContinue }
    }
}

Run-Step "6. CUDA compute-sanitizer Matrix (memcheck, racecheck, initcheck, synccheck)" {
    $prevSanitizerIpc = $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE
    if (-not $prevSanitizerIpc) {
        $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = "named-pipes"
    }
    $tempFiles = [System.Collections.Generic.List[string]]::new()
    function New-SanCase {
        param([string]$Id, [string]$Tool, [string]$Name, [string[]]$ArgList, [bool]$IsTestCore = $false, [string[]]$Outputs = @())
        $outLog = "$Root\build\sanity_verify_${Id}.out.log"
        $errLog = "$Root\build\sanity_verify_${Id}.err.log"
        $tempFiles.Add($outLog)
        $tempFiles.Add($errLog)
        foreach ($o in $Outputs) { $tempFiles.Add($o) }
        return [pscustomobject]@{ Tool = $Tool; Name = $Name; ArgList = $ArgList; IsTestCore = $IsTestCore; OutLog = $outLog; ErrLog = $errLog }
    }

    $momonga = "$Root\build\momonga.exe"
    $testCore = "$Root\build\test_core.exe"
    # Ordered heaviest-first (LPT scheduling) across bounded parallel workers to minimize tail latency.
    $sanCases = @(
        (New-SanCase "01" "racecheck" "racecheck (cornell/cwbvh lbvh+subdiv)" @("--tool", "racecheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--backend", "cwbvh", "--bvh-builder", "lbvh", "--subdiv-levels", "1", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_01.png") $false @("$Root\build\sanity_verify_01.png")),
        (New-SanCase "02" "racecheck" "racecheck (cornell/optix)" @("--tool", "racecheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--width", "256", "--height", "256", "--spp", "4", "--output", "$Root\build\sanity_racecheck.png") $false @("$Root\build\sanity_racecheck.png")),
        (New-SanCase "03" "memcheck" "memcheck (showcase/cwbvh)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "showcase", "--backend", "cwbvh", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_03.png") $false @("$Root\build\sanity_verify_03.png")),
        (New-SanCase "04" "racecheck" "racecheck (cornell/cwbvh sppm)" @("--tool", "racecheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--backend", "cwbvh", "--integrator", "sppm", "--sppm-photons", "16384", "--width", "64", "--height", "64", "--spp", "2", "--denoise", "0", "--output", "$Root\build\sanity_verify_04.png") $false @("$Root\build\sanity_verify_04.png")),
        (New-SanCase "05" "memcheck" "memcheck (showcase spectral)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "showcase", "--spectral", "1", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_05.png") $false @("$Root\build\sanity_verify_05.png")),
        (New-SanCase "06" "memcheck" "memcheck (test_core --sanitizer-suite)" @("--tool", "memcheck", "--error-exitcode", "11", $testCore, "--sanitizer-suite") $true @()),
        (New-SanCase "07" "initcheck" "initcheck (test_core --sanitizer-suite)" @("--tool", "initcheck", "--error-exitcode", "11", $testCore, "--sanitizer-suite") $true @()),
        (New-SanCase "08" "memcheck" "memcheck (volumes)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "volumes", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_08.png") $false @("$Root\build\sanity_verify_08.png")),
        (New-SanCase "09" "memcheck" "memcheck (cornell/optix sppm)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--integrator", "sppm", "--sppm-photons", "32768", "--width", "128", "--height", "128", "--spp", "4", "--denoise", "0", "--output", "$Root\build\sanity_verify_09.png") $false @("$Root\build\sanity_verify_09.png")),
        (New-SanCase "10" "memcheck" "memcheck (pbr_scene.glb textured)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--file", "$Root\assets\samples\pbr_scene.glb", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_10.png") $false @("$Root\build\sanity_verify_10.png")),
        (New-SanCase "11" "memcheck" "memcheck (cornell/cwbvh lbvh+subdiv)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--backend", "cwbvh", "--bvh-builder", "lbvh", "--subdiv-levels", "1", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_11.png") $false @("$Root\build\sanity_verify_11.png")),
        (New-SanCase "12" "memcheck" "memcheck (cornell/optix p4.1 passes)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--width", "128", "--height", "128", "--spp", "4", "--denoise", "0", "--restir", "0", "--light-groups", "1", "--cryptomatte", "1", "--lpe", "all=C.*L", "--lpe", "diff=C<RD>L", "--regularize", "1", "--holdout-mat", "4", "--shadow-catcher-mat", "0", "--crop", "0.1,0.9,0.1,0.9", "--exr", "$Root\build\sanity_verify_12.exr", "--exr-multilayer", "--output", "$Root\build\sanity_verify_12.png") $false @("$Root\build\sanity_verify_12.png", "$Root\build\sanity_verify_12.exr")),
        (New-SanCase "13" "memcheck" "memcheck (cornell/optix)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--width", "256", "--height", "256", "--spp", "4", "--output", "$Root\build\sanity_memcheck.png") $false @("$Root\build\sanity_memcheck.png")),
        (New-SanCase "14" "memcheck" "memcheck (many_lights restir)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "many_lights", "--restir", "1", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_14.png") $false @("$Root\build\sanity_verify_14.png")),
        (New-SanCase "15" "memcheck" "memcheck (materials p4.2 bloom+ocio+alpha+exr)" @("--tool", "memcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "materials", "--width", "128", "--height", "128", "--spp", "2", "--denoise", "0", "--bloom", "0.35", "--bloom-knee", "0.5", "--bloom-bake-exr", "1", "--ocio-config", "builtin://cg", "--transparent-bg", "1", "--png16", "1", "--exr", "$Root\build\sanity_verify_15.exr", "--exr-multilayer", "--exr-compression", "zip", "--exr-half", "1", "--output", "$Root\build\sanity_verify_15.png") $false @("$Root\build\sanity_verify_15.png", "$Root\build\sanity_verify_15.exr")),
        (New-SanCase "16" "initcheck" "initcheck (cornell/cwbvh)" @("--tool", "initcheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--backend", "cwbvh", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_16.png") $false @("$Root\build\sanity_verify_16.png")),
        (New-SanCase "17" "synccheck" "synccheck (cornell/cwbvh)" @("--tool", "synccheck", "--error-exitcode", "1", $momonga, "--headless", "--scene", "cornell", "--backend", "cwbvh", "--width", "128", "--height", "128", "--spp", "2", "--output", "$Root\build\sanity_verify_17.png") $false @("$Root\build\sanity_verify_17.png"))
    )

    try {
        Invoke-SanitizerMatrixParallel -Cases $sanCases -MaxConcurrency 3
    } finally {
        if ($null -eq $prevSanitizerIpc) {
            Remove-Item Env:\NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE -ErrorAction SilentlyContinue
        } else {
            $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = $prevSanitizerIpc
        }
        foreach ($tmp in $tempFiles) {
            if (Test-Path $tmp) { Remove-Item $tmp -Force -ErrorAction SilentlyContinue }
        }
    }
}

$totalSw.Stop()
Write-Host ("All verification gates passed in {0:F2}s!" -f $totalSw.Elapsed.TotalSeconds)
