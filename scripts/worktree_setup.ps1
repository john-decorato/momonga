param(
    [string]$WorktreeRoot = (Get-Location).Path
)

$ErrorActionPreference = "Stop"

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

if (-not (Test-Path -LiteralPath $gitMarker -PathType Leaf) -or ($top -ieq $mainRoot)) {
    Write-Host "[worktree-setup] Primary checkout detected ($top); nothing to link."
    exit 0
}

Write-Host "[worktree-setup] Worktree: $top"
Write-Host "[worktree-setup] Primary : $mainRoot"

$sharedDirs = @("third_party", "assets\scenes")
foreach ($rel in $sharedDirs) {
    $src = Join-Path $mainRoot $rel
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

Write-Host "[worktree-setup] Ready (build/ stays isolated to this worktree)."
