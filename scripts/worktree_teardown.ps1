param(
    [string]$WorktreeRoot = (Get-Location).Path,
    [switch]$CleanBuild
)

$ErrorActionPreference = "Stop"

$topRaw = (& git -C $WorktreeRoot rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($topRaw)) {
    throw "[worktree-teardown] Not inside a git repository: $WorktreeRoot"
}

$top = [System.IO.Path]::GetFullPath($topRaw.Trim()).TrimEnd('\')
$gitMarker = Join-Path $top ".git"
$wtLines = & git -C $top worktree list --porcelain 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "[worktree-teardown] Failed to list git worktrees from $top"
}

$firstWt = ($wtLines | Where-Object { $_ -like "worktree *" } | Select-Object -First 1)
if ([string]::IsNullOrWhiteSpace($firstWt)) {
    throw "[worktree-teardown] Could not determine primary worktree root"
}
$mainRoot = [System.IO.Path]::GetFullPath($firstWt.Substring(9).Trim()).TrimEnd('\')

if (-not (Test-Path -LiteralPath $gitMarker -PathType Leaf) -or ($top -ieq $mainRoot)) {
    Write-Host "[worktree-teardown] Primary checkout detected ($top); refusing to modify."
    exit 0
}

Write-Host "[worktree-teardown] Cleaning worktree: $top"

$prefix = "$top\"
$procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessId -ne $PID -and $_.ExecutablePath -and
    $_.ExecutablePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
}
foreach ($p in $procs) {
    Write-Host "[worktree-teardown] Stopping process $($p.Name) (PID $($p.ProcessId)) inside worktree"
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}

$sharedDirs = @("third_party", "assets\scenes")
foreach ($rel in $sharedDirs) {
    $dst = Join-Path $top $rel
    $existing = Get-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        continue
    }

    $isReparse = (($existing.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    if (-not $isReparse) {
        Write-Warning "[worktree-teardown] Skipping $rel (not a junction; leaving real directory untouched)"
        continue
    }

    [System.IO.Directory]::Delete($dst, $false)
    Write-Host "[worktree-teardown] Unlinked junction: $rel"
}

if ($CleanBuild) {
    $buildDir = Join-Path $top "build"
    $buildItem = Get-Item -LiteralPath $buildDir -Force -ErrorAction SilentlyContinue
    if ($null -ne $buildItem) {
        $isReparse = (($buildItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
        if ($isReparse) {
            [System.IO.Directory]::Delete($buildDir, $false)
        } else {
            Remove-Item -LiteralPath $buildDir -Recurse -Force
        }
        Write-Host "[worktree-teardown] Removed worktree build/ directory"
    }
}

Write-Host "[worktree-teardown] Safe to remove worktree (primary checkout untouched)."
