param(
    [switch]$SkipSanitizer
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\jd537\AppData\Local\Python\bin\python.exe"
$ClangFormat = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-format.exe"
$ClangTidy = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-tidy.exe"
$Sanitizer = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe"

Write-Host "=== 1. Configure & Build ==="
$buildCmd = "set `"PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%`" && call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && cd /d `"$Root`" && cmake --preset windows-release && cmake --build build > build\build.log 2>&1"
cmd /c $buildCmd
if ($LASTEXITCODE -ne 0) {
    Get-Content "$Root\build\build.log" -Tail 60
    throw "Build failed"
}

Write-Host "=== 2. GPU Lint & ptxas Register-Spill Gate ==="
& $Python "$Root\scripts\check_gpu_rules.py" --root $Root --check-ptxas "$Root\build\build.log"
if ($LASTEXITCODE -ne 0) { throw "GPU lint or ptxas spill check failed" }

Write-Host "=== 3. clang-format Check ==="
$srcFiles = Get-ChildItem -Path "$Root\src","$Root\tests" -Recurse -Include *.h,*.hpp,*.cpp,*.cuh,*.cu | ForEach-Object { $_.FullName }
& $ClangFormat --dry-run --Werror $srcFiles
if ($LASTEXITCODE -ne 0) { throw "clang-format check failed" }
Write-Host "clang-format: OK ($($srcFiles.Count) files)"

Write-Host "=== 4. clang-tidy Check ==="
$hostCpp = @(
    "$Root\src\accel\bvh_cache.cpp",
    "$Root\src\accel\embree_bvh_builder.cpp",
    "$Root\src\lights\light_bvh_builder.cpp",
    "$Root\src\lights\env_map.cpp",
    "$Root\src\lights\ies_loader.cpp",
    "$Root\src\lights\physical_sky.cpp",
    "$Root\src\media\volume_grid.cpp",
    "$Root\src\scene\animation.cpp",
    "$Root\src\scene\scene.cpp",
    "$Root\src\scene\builtin_scenes.cpp",
    "$Root\src\scene\subdiv_displace.cpp",
    "$Root\src\scene\texture.cpp",
    "$Root\src\scene\dds_loader.cpp",
    "$Root\src\scene\scene_loader.cpp",
    "$Root\src\scene\loaders\ply_loader.cpp",
    "$Root\src\scene\loaders\obj_loader.cpp",
    "$Root\src\scene\loaders\gltf_loader.cpp",
    "$Root\src\scene\loaders\pbrt_loader.cpp",
    "$Root\src\scene\loaders\usd_loader.cpp",
    "$Root\src\scene\loaders\mtlx_loader.cpp",
    "$Root\src\denoise\oidn_denoiser.cpp",
    "$Root\src\display\image_io.cpp",
    "$Root\src\main.cpp"
)
$tidyCmd = "call `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`" > nul && `"$ClangTidy`" -p `"$Root\build`" --quiet --extra-arg=-Wno-unused-command-line-argument " + ($hostCpp -join " ")
cmd /c $tidyCmd
if ($LASTEXITCODE -ne 0) { throw "clang-tidy check failed" }

Write-Host "=== 5. Unit & GPU Oracle Tests ==="
& "$Root\build\test_core.exe"
if ($LASTEXITCODE -ne 0) { throw "test_core.exe failed" }

if (-not $SkipSanitizer) {
    Write-Host "=== 6. CUDA compute-sanitizer (memcheck + racecheck) ==="
    & $Sanitizer --tool memcheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_memcheck.png"
    if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer memcheck failed" }
    & $Sanitizer --tool racecheck --error-exitcode 1 "$Root\build\momonga.exe" --headless --scene cornell --width 256 --height 256 --spp 4 --output "$Root\build\sanity_racecheck.png"
    if ($LASTEXITCODE -ne 0) { throw "compute-sanitizer racecheck failed" }
}

Write-Host "All verification gates passed!"
