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

function Invoke-SanitizedTestCore {
    param(
        [string]$Tool
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Sanitizer --tool $Tool --error-exitcode 11 "$Root\build\test_core.exe" --sanitizer-suite 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $text = ($output | Out-String)
    if ($exitCode -eq 11 -or ($exitCode -ne 0 -and $exitCode -ne 2) -or
        $text -notmatch "Summary:\s+passed=[1-9]\d*,\s+failed=0" -or
        $text -notmatch "ERROR SUMMARY:\s+0 errors") {
        Write-Host $text
        throw "compute-sanitizer $Tool (test_core --sanitizer-suite) failed (exit=$exitCode)"
    }
    Write-Host ("  [OK] compute-sanitizer {0} (test_core --sanitizer-suite)" -f $Tool)
}

Run-Step "1. Configure & Build (momonga + test_host + test_core)" {
    $buildCmd = "set `"PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%`" && call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && cd /d `"$Root`" && cmake --preset windows-release && cmake --build build > build\build.log 2>&1"
    $buildExit = Invoke-BuildWithPtxasWatchdog -BuildCmd $buildCmd
    if ($buildExit -ne 0) {
        Get-Content "$Root\build\build.log" -Tail 60
        throw "Build failed (exit=$buildExit)"
    }
}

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

    & "$Root\build\test_core.exe"
    if ($LASTEXITCODE -ne 0) { throw "test_core.exe failed" }
}

Run-Step "6. CUDA compute-sanitizer Matrix (memcheck, racecheck, initcheck, synccheck)" {
    $sanTemp = "$Root\build\sanity_verify_tmp.png"
    $prevSanitizerIpc = $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE
    if (-not $prevSanitizerIpc) {
        $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = "named-pipes"
    }
    try {
        # OptiX (default kAuto) memcheck + racecheck on cornell
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_memcheck.png"
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (cornell/optix) failed" }
        & $Sanitizer --tool racecheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_racecheck.png"
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer racecheck (cornell/optix) failed" }

        # CWBVH8 initcheck + synccheck on cornell
        & $Sanitizer --tool initcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer initcheck (cornell/cwbvh) failed" }
        & $Sanitizer --tool synccheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer synccheck (cornell/cwbvh) failed" }

        # Specialized kernel pipelines: volumes, spectral HWSS, ReSTIR DI/GI
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene volumes --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (volumes) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene showcase --spectral 1 --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (showcase spectral) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene many_lights --restir 1 --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (many_lights restir) failed" }

        # P3.1 GPU pipelines: LBVH/PLOC + subdivision + CWBVH8 traversal, and CWBVH8 extra-prim SAH BVH + TLAS + volumes
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --bvh-builder lbvh --subdiv-levels 1 --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (cornell/cwbvh lbvh+subdiv) failed" }
        & $Sanitizer --tool racecheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --bvh-builder lbvh --subdiv-levels 1 --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer racecheck (cornell/cwbvh lbvh+subdiv) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene showcase --backend cwbvh --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (showcase/cwbvh) failed" }

        # P3.2 textured glTF pipeline (GPU textures, tex2DGrad, samplers, Toksvig/premult-alpha mipmaps)
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --file "$Root\assets\samples\pbr_scene.glb" --width 128 --height 128 --spp 2 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (pbr_scene.glb textured) failed" }

        # P4.1 GPU SPPM and production passes (LPE, Light Groups, Cryptomatte, Holdout, Shadow Catcher, Crop, Regularize)
        $sanExr = "$Root\build\sanity_verify_passes.exr"
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --integrator sppm --sppm-photons 32768 --width 128 --height 128 --spp 4 --denoise 0 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (cornell/optix sppm) failed" }
        & $Sanitizer --tool racecheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --integrator sppm --sppm-photons 16384 --width 64 --height 64 --spp 2 --denoise 0 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer racecheck (cornell/cwbvh sppm) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 128 --height 128 --spp 4 --denoise 0 --restir 0 --light-groups 1 --cryptomatte 1 --lpe "all=C.*L" --lpe "diff=C<RD>L" --regularize 1 --holdout-mat 4 --shadow-catcher-mat 0 --crop 0.1,0.9,0.1,0.9 --exr $sanExr --exr-multilayer --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (cornell/optix p4.1 passes) failed" }

        # P4.2 Post-processing, mipmap bloom, OCIO 3D LUT, transparent background, compressed HALF EXR & 16-bit PNG
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene materials --width 128 --height 128 --spp 2 --denoise 0 --bloom 0.35 --bloom-knee 0.5 --bloom-bake-exr 1 --ocio-config "builtin://cg" --transparent-bg 1 --png16 1 --exr $sanExr --exr-multilayer --exr-compression zip --exr-half 1 --output $sanTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (materials p4.2 bloom+ocio+alpha+exr) failed" }

        # Standalone GPU unit/oracle kernels registered via runner.RunSanitized(...) in test_core_main.cpp
        Invoke-SanitizedTestCore -Tool "memcheck"
        Invoke-SanitizedTestCore -Tool "initcheck"
    } finally {
        if ($null -eq $prevSanitizerIpc) {
            Remove-Item Env:\NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE -ErrorAction SilentlyContinue
        } else {
            $env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = $prevSanitizerIpc
        }
        foreach ($tmp in @($sanTemp, "$Root\build\sanity_verify_passes.exr", "$Root\build\sanity_memcheck.png", "$Root\build\sanity_racecheck.png")) {
            if (Test-Path $tmp) { Remove-Item $tmp -Force }
        }
    }
}

$totalSw.Stop()
Write-Host ("All verification gates passed in {0:F2}s!" -f $totalSw.Elapsed.TotalSeconds)
