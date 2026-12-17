param(
    [string]$WorktreeRoot = (Get-Location).Path,
    [switch]$Configure,
    [switch]$SyncClangd
)

$ErrorActionPreference = "Stop"

function Resolve-MomongaPython {
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $canonical = Join-Path $env:LOCALAPPDATA "Python\bin\python.exe"
        if (Test-Path -LiteralPath $canonical -PathType Leaf) {
            return @{ Exe = $canonical; PrefixArgs = @() }
        }
    }
    foreach ($name in @("python3", "python")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source) -and
            $cmd.Source -notlike "*WindowsApps*") {
            return @{ Exe = $cmd.Source; PrefixArgs = @() }
        }
    }
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyCmd -and -not [string]::IsNullOrWhiteSpace($pyCmd.Source)) {
        return @{ Exe = $pyCmd.Source; PrefixArgs = @("-3") }
    }
    return $null
}

function Show-SccacheStatus {
    $sccacheCmd = Get-Command sccache -ErrorAction SilentlyContinue
    if ($null -eq $sccacheCmd) {
        return
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $statsRaw = & $sccacheCmd.Source --show-stats 2>&1
        $rc = $LASTEXITCODE
        if ($rc -eq 0 -and $null -ne $statsRaw) {
            $text = ($statsRaw | Out-String)
            $hits = if ($text -match "(?m)^Cache hits\s+(\d+)") { $Matches[1] } else { "?" }
            $misses = if ($text -match "(?m)^Cache misses\s+(\d+)") { $Matches[1] } else { "?" }
            $rate = if ($text -match "(?m)^Cache hits rate\s+(.+?)\r?$") { $Matches[1].Trim() } else { "-" }
            $loc = if ($text -match "(?m)^Cache location\s+(.+?)\r?$") { $Matches[1].Trim() } else { "unknown" }
            Write-Host "[worktree-setup] sccache: hits=$hits misses=$misses rate=$rate ($loc)"
        } else {
            Write-Host "[worktree-setup] sccache: found at $($sccacheCmd.Source) (daemon not started or stats unavailable)"
        }
    } catch {
        Write-Host "[worktree-setup] sccache: found at $($sccacheCmd.Source) (status unavailable)"
    } finally {
        $ErrorActionPreference = $prevEap
        $global:LASTEXITCODE = 0
    }
}

function Find-VsInstallDir {
    $vswhereCandidates = @()
    $vswhereCmd = Get-Command vswhere -ErrorAction SilentlyContinue
    if ($null -ne $vswhereCmd -and -not [string]::IsNullOrWhiteSpace($vswhereCmd.Source)) {
        $vswhereCandidates += $vswhereCmd.Source
    }
    foreach ($pf in @(${env:ProgramFiles(x86)}, $env:ProgramFiles)) {
        if (-not [string]::IsNullOrWhiteSpace($pf)) {
            $vswhereCandidates += (Join-Path $pf "Microsoft Visual Studio\Installer\vswhere.exe")
        }
    }
    foreach ($vswhere in ($vswhereCandidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
            continue
        }
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $instLines = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($LASTEXITCODE -eq 0 -and $null -ne $instLines) {
                foreach ($line in $instLines) {
                    $cand = $line.Trim()
                    if (-not [string]::IsNullOrWhiteSpace($cand) -and
                        (Test-Path -LiteralPath (Join-Path $cand "VC\Auxiliary\Build\vcvars64.bat") -PathType Leaf)) {
                        return $cand
                    }
                }
            }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }
    foreach ($pf in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if ([string]::IsNullOrWhiteSpace($pf)) { continue }
        $vsRoot = Join-Path $pf "Microsoft Visual Studio"
        if (-not (Test-Path -LiteralPath $vsRoot -PathType Container)) { continue }
        $bats = Get-ChildItem -Path $vsRoot -Filter "vcvars64.bat" -Recurse -Depth 5 -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending
        foreach ($bat in $bats) {
            $inst = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $bat.FullName)))
            if (Test-Path -LiteralPath (Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat") -PathType Leaf) {
                return $inst
            }
        }
    }
    return $null
}

function Find-CudaBin {
    foreach ($envPath in @($env:CUDA_PATH, $env:CUDA_HOME)) {
        if (-not [string]::IsNullOrWhiteSpace($envPath)) {
            $cand = Join-Path $envPath "bin"
            if (Test-Path -LiteralPath $cand -PathType Container) {
                return $cand
            }
        }
    }
    foreach ($pf in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if ([string]::IsNullOrWhiteSpace($pf)) { continue }
        $cudaParent = Join-Path $pf "NVIDIA GPU Computing Toolkit\CUDA"
        if (-not (Test-Path -LiteralPath $cudaParent -PathType Container)) { continue }
        $versions = Get-ChildItem -LiteralPath $cudaParent -Directory -Filter "v*" -ErrorAction SilentlyContinue |
            Sort-Object {
                $nums = [regex]::Matches($_.Name, "\d+") | ForEach-Object { [int]$_.Value }
                if ($nums.Count -ge 2) { $nums[0] * 1000 + $nums[1] } elseif ($nums.Count -eq 1) { $nums[0] * 1000 } else { 0 }
            } -Descending
        foreach ($ver in $versions) {
            $cand = Join-Path $ver.FullName "bin"
            if (Test-Path -LiteralPath $cand -PathType Container) {
                return $cand
            }
        }
    }
    return $null
}

function Invoke-WorktreeConfigure {
    param([string]$RepoRoot)
    $vsDir = Find-VsInstallDir
    if ([string]::IsNullOrWhiteSpace($vsDir)) {
        throw "[worktree-setup] Could not find Visual Studio installation with vcvars64.bat"
    }
    $vcvars = Join-Path $vsDir "VC\Auxiliary\Build\vcvars64.bat"
    $pathParts = @()
    $cudaBin = Find-CudaBin
    if (-not [string]::IsNullOrWhiteSpace($cudaBin)) {
        $pathParts += $cudaBin
    }
    $ninjaDir = Join-Path $vsDir "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    if (Test-Path -LiteralPath (Join-Path $ninjaDir "ninja.exe") -PathType Leaf) {
        $pathParts += $ninjaDir
    }
    $cmdParts = @()
    if ($pathParts.Count -gt 0) {
        $joined = ($pathParts -join ";")
        $cmdParts += "set `"PATH=$joined;%PATH%`""
    }
    $cmdParts += "call `"$vcvars`" > nul"
    $cmdParts += "cd /d `"$RepoRoot`""
    $cmdParts += "cmake --preset windows-release"
    $fullCmd = ($cmdParts -join " && ")
    Write-Host "[worktree-setup] Configuring CMake preset 'windows-release' in $RepoRoot..."
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & cmd.exe /c $fullCmd
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($rc -ne 0) {
        throw "[worktree-setup] cmake --preset windows-release failed (exit=$rc)"
    }
}

function Invoke-SyncClangd {
    param(
        [string]$RepoRoot,
        [string]$PrimaryRoot,
        [bool]$IsLinkedWorktree
    )
    $syncScript = Join-Path $RepoRoot "scripts\sync_compile_commands.py"
    if (-not (Test-Path -LiteralPath $syncScript -PathType Leaf)) {
        Write-Warning "[worktree-setup] Skipping clangd sync (missing $syncScript)"
        return
    }
    $py = Resolve-MomongaPython
    if ($null -eq $py) {
        throw "[worktree-setup] Python 3 interpreter not found for scripts/sync_compile_commands.py"
    }
    $pyArgs = @()
    $pyArgs += $py.PrefixArgs
    $pyArgs += @($syncScript, "--root", $RepoRoot, "--if-exists")
    if ($IsLinkedWorktree -and -not [string]::IsNullOrWhiteSpace($PrimaryRoot)) {
        $pyArgs += @("--fallback-from", $PrimaryRoot)
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $py.Exe @pyArgs
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($rc -ne 0) {
        throw "[worktree-setup] sync_compile_commands.py failed (exit=$rc)"
    }
}

$topRaw = (& git -C $WorktreeRoot rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($topRaw)) {
    throw "[worktree-setup] Not inside a git repository: $WorktreeRoot"
}

$top = [System.IO.Path]::GetFullPath($topRaw.Trim()).TrimEnd('\')
$gitMarker = Join-Path $top ".git"
$wtLines = & git -C $top worktree list --porcelain 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "[worktree-setup] Failed to list git worktrees from $top"
}

$firstWt = ($wtLines | Where-Object { $_ -like "worktree *" } | Select-Object -First 1)
if ([string]::IsNullOrWhiteSpace($firstWt)) {
    throw "[worktree-setup] Could not determine primary worktree root"
}
$mainRoot = [System.IO.Path]::GetFullPath($firstWt.Substring(9).Trim()).TrimEnd('\')
$isLinkedWorktree = (Test-Path -LiteralPath $gitMarker -PathType Leaf) -and ($top -ine $mainRoot)

if (-not $isLinkedWorktree) {
    Write-Host "[worktree-setup] Primary checkout detected ($top); nothing to link."
} else {
    Write-Host "[worktree-setup] Worktree: $top"
    Write-Host "[worktree-setup] Primary : $mainRoot"

    function Resolve-ConfiguredAssetsDir([string]$PrimaryRoot) {
        if (-not [string]::IsNullOrWhiteSpace($env:MOMONGA_ASSETS_DIR)) {
            return $env:MOMONGA_ASSETS_DIR.Trim()
        }
        $candidates = @((Join-Path $PrimaryRoot ".momonga.paths.json"))
        if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            $candidates += (Join-Path $env:LOCALAPPDATA "Momonga\paths.json")
        }
        foreach ($cfgPath in $candidates) {
            if (Test-Path -LiteralPath $cfgPath -PathType Leaf) {
                try {
                    $cfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
                    if ($null -ne $cfg -and -not [string]::IsNullOrWhiteSpace($cfg.assets_dir)) {
                        return $cfg.assets_dir.Trim()
                    }
                } catch {
                    Write-Warning "[worktree-setup] Ignoring unreadable config $cfgPath"
                }
            }
        }
        return (Join-Path $PrimaryRoot "assets\scenes")
    }

    $configuredAssetsDir = Resolve-ConfiguredAssetsDir $mainRoot
    $sharedLinks = @(
        @{ Rel = "third_party"; Src = (Join-Path $mainRoot "third_party") },
        @{ Rel = "assets\scenes"; Src = $configuredAssetsDir }
    )
    foreach ($entry in $sharedLinks) {
        $rel = $entry.Rel
        $src = $entry.Src
        $dst = Join-Path $top $rel

        if (-not (Test-Path -LiteralPath $src -PathType Container)) {
            Write-Host "[worktree-setup] Skipping $rel (not present in primary checkout)"
            continue
        }

        $existing = Get-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
        if ($null -ne $existing) {
            $isReparse = (($existing.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
            if ($isReparse) {
                Write-Host "[worktree-setup] Already linked: $rel"
            } else {
                Write-Warning "[worktree-setup] Skipping $rel (already exists as a real directory in worktree)"
            }
            continue
        }

        $parent = Split-Path -Parent $dst
        if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
            New-Item -ItemType Directory -Path $parent -Force | Out-Null
        }

        cmd /c "mklink /J `"$dst`" `"$src`"" | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "[worktree-setup] Failed to create NTFS junction: $dst -> $src"
        }

        $created = Get-Item -LiteralPath $dst -Force -ErrorAction Stop
        if (($created.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -eq 0) {
            throw "[worktree-setup] Expected ReparsePoint attribute on $dst"
        }
        Write-Host "[worktree-setup] Linked junction: $rel -> $src"
    }

    $commonGitRaw = (& git -C $top rev-parse --git-common-dir 2>$null)
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($commonGitRaw)) {
        $commonGit = $commonGitRaw.Trim()
        if (-not [System.IO.Path]::IsPathRooted($commonGit)) {
            $commonGit = [System.IO.Path]::GetFullPath((Join-Path $top $commonGit))
        }
        $beadsDir = Join-Path (Split-Path -Parent $commonGit.TrimEnd('\')) ".beads"
        if (Test-Path -LiteralPath $beadsDir -PathType Container) {
            Write-Host "[worktree-setup] Shared Beads DB detected: $beadsDir"
        }
    }
}

function Ensure-SccacheBasedirs {
    param([string]$RepoRoot)
    $toolchainScript = Join-Path $RepoRoot "scripts\_toolchain.py"
    if (-not (Test-Path -LiteralPath $toolchainScript -PathType Leaf)) {
        return
    }
    $py = Resolve-MomongaPython
    if ($null -eq $py) {
        return
    }
    $pyArgs = @()
    $pyArgs += $py.PrefixArgs
    $pyArgs += @($toolchainScript, "ensure-sccache", "--root", $RepoRoot)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $py.Exe @pyArgs
    } catch {
        Write-Host "[worktree-setup] sccache base_dir setup skipped: $_"
    } finally {
        $ErrorActionPreference = $prevEap
        $global:LASTEXITCODE = 0
    }
}

Ensure-SccacheBasedirs -RepoRoot $top
Show-SccacheStatus

if ($Configure) {
    Invoke-WorktreeConfigure -RepoRoot $top
}

$ccPath = Join-Path $top "build\compile_commands.json"
if ($SyncClangd -or $Configure -or (Test-Path -LiteralPath $ccPath -PathType Leaf)) {
    Invoke-SyncClangd -RepoRoot $top -PrimaryRoot $mainRoot -IsLinkedWorktree $isLinkedWorktree
}

if ($isLinkedWorktree) {
    Write-Host "[worktree-setup] Ready (build/ stays isolated to this worktree)."
}
exit 0
