param(
    [switch]$SkipSanitizer,
    [switch]$StrictOracles,
    [switch]$ExtendedSanitizer,
    [switch]$RequirePtxas,
    [switch]$FastKernelGate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\jd537\AppData\Local\Python\bin\python.exe"
$ClangFormat = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-format.exe"
$ClangTidy = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-tidy.exe"
$Sanitizer = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"

if ($FastKernelGate) {
    Write-Host "=== 1. Configure & Fast Kernel Build (--target momonga) ==="
    $buildCmd = "set `"PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%`" && call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && cd /d `"$Root`" && cmake --preset windows-release && cmake --build build --target momonga > build\build.log 2>&1"
} else {
    Write-Host "=== 1. Configure & Build ==="
    $buildCmd = "set `"PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%`" && call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && cd /d `"$Root`" && cmake --preset windows-release && cmake --build build > build\build.log 2>&1"
}
cmd /c $buildCmd
if ($LASTEXITCODE -ne 0) {
    Get-Content "$Root\build\build.log" -Tail 60
    throw "Build failed"
}

Write-Host "=== 2. GPU Lint, Zero-Warning & ptxas Register-Spill Gate ==="
$gpuLintArgs = @(
    "$Root\scripts\check_gpu_rules.py",
    "--root", $Root,
    "--check-ptxas", "$Root\build\build.log",
    "--check-warnings", "$Root\build\build.log"
)
if ($RequirePtxas -or $FastKernelGate) {
    $gpuLintArgs += "--require-ptxas"
    $gpuLintArgs += "--ptxas-exe"
    $gpuLintArgs += "$Root\build\momonga.exe"
}
& $Python @gpuLintArgs
if ($LASTEXITCODE -ne 0) { throw "GPU lint, warning, or ptxas spill check failed" }

Write-Host "=== 3. clang-format Check ==="
$srcFiles = Get-ChildItem -Path "$Root\src","$Root\tests" -Recurse -Include *.h,*.hpp,*.cpp,*.cuh,*.cu | ForEach-Object { $_.FullName }
& $ClangFormat --dry-run --Werror $srcFiles
if ($LASTEXITCODE -ne 0) { throw "clang-format check failed" }
Write-Host "clang-format: OK ($($srcFiles.Count) files)"

if ($FastKernelGate) {
    Write-Host "Fast kernel gate passed!"
    return
}

Write-Host "=== 4. clang-tidy Check ==="
$hostCpp = Get-ChildItem -Path "$Root\src" -Recurse -Filter "*.cpp" | Sort-Object FullName | ForEach-Object { $_.FullName }
$tidyCmd = "call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && `"$ClangTidy`" -p `"$Root\build`" --quiet --extra-arg=-Wno-unused-command-line-argument --extra-arg=-D_CRT_USE_BUILTIN_OFFSETOF " + ($hostCpp -join " ")
cmd /c $tidyCmd
if ($LASTEXITCODE -ne 0) { throw "clang-tidy check failed" }

Write-Host "=== 5. Unit & GPU Oracle Tests ==="
$testArgs = @()
if ($StrictOracles) {
    $testArgs += "--strict-oracles"
}
& "$Root\build\test_core.exe" @testArgs
if ($LASTEXITCODE -ne 0) { throw "test_core.exe failed" }

if (-not $SkipSanitizer) {
    Write-Host "=== 6. CUDA compute-sanitizer (memcheck + racecheck) ==="
    & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_memcheck.png"
    if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck failed" }
    & $Sanitizer --tool racecheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_racecheck.png"
    if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer racecheck failed" }

    if ($ExtendedSanitizer) {
        Write-Host "=== 6b. Extended compute-sanitizer matrix ==="
        $extTemp = "$Root\build\sanity_ext_tmp.png"
        & $Sanitizer --tool initcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer initcheck (cornell) failed" }
        & $Sanitizer --tool synccheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend cwbvh --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer synccheck (cornell) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene volumes --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (volumes) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene showcase --spectral 1 --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (showcase spectral) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene many_lights --restir 1 --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (many_lights restir) failed" }
        & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --backend optix --width 128 --height 128 --spp 2 --output $extTemp
        if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck (cornell optix) failed" }
        if (Test-Path $extTemp) { Remove-Item $extTemp -Force }
    }
}

Write-Host "All verification gates passed!"
