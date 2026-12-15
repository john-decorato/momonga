"""Diff-scoped C++/CUDA code duplication check backed by lizard -Eduplicate."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

CPP_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cu",
    ".cuh",
}

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
DUP_LINE_RE = re.compile(r"^(?P<path>.+?):(?P<start>\d+)\s*~\s*(?P<end>\d+)\s*$")


@dataclass(frozen=True)
class BlockSpan:
    path: str
    start: int
    end: int

    @property
    def lines(self) -> int:
        return self.end - self.start + 1

    def overlaps(self, ranges: list[tuple[int, int]]) -> bool:
        return any(self.start <= hi and self.end >= lo for lo, hi in ranges)


def _find_lizard_cmd() -> list[str]:
    lizard_exe = shutil.which("lizard")
    if lizard_exe:
        return [lizard_exe]

    uvx_exe = shutil.which("uvx")
    if not uvx_exe:
        candidate = Path.home() / ".local" / "bin" / ("uvx.exe" if os.name == "nt" else "uvx")
        if candidate.is_file():
            uvx_exe = str(candidate)

    if uvx_exe:
        return [uvx_exe, "lizard"]

    raise RuntimeError(
        "Neither 'lizard' nor 'uvx' was found on PATH or in ~/.local/bin; "
        "cannot run duplication check."
    )


def _is_cpp_source(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if not (norm.startswith("src/") or norm.startswith("tests/")):
        return False
    return Path(norm).suffix.lower() in CPP_EXTENSIONS


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _has_working_tree_cpp_changes(root: Path) -> bool:
    status = _run_git(root, ["status", "--porcelain", "--", "src", "tests"])
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr.strip()}")
    for raw_line in status.stdout.splitlines():
        if len(raw_line) < 4:
            continue
        entry = raw_line[3:].strip()
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1]
        if _is_cpp_source(entry):
            return True
    return False


def _resolve_default_diff_base(root: Path) -> tuple[str, bool]:
    if _has_working_tree_cpp_changes(root):
        return "HEAD", True

    parent_check = _run_git(root, ["rev-parse", "--verify", "HEAD~1"])
    if parent_check.returncode == 0:
        return "HEAD~1..HEAD", False
    return "HEAD", True


def _collect_diff_changes(
    root: Path, diff_base: str, include_untracked: bool
) -> dict[str, list[tuple[int, int]]]:
    changed: dict[str, list[tuple[int, int]]] = {}
    diff = _run_git(
        root,
        ["diff", "-M", "-U0", "--diff-filter=ACMR", diff_base, "--", "src", "tests"],
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed for '{diff_base}': {diff.stderr.strip()}")

    current_file: str | None = None
    for line in diff.stdout.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current_file = None
                continue
            if target.startswith("b/"):
                target = target[2:]
            norm = target.replace("\\", "/")
            current_file = norm if _is_cpp_source(norm) else None
            if current_file is not None:
                changed.setdefault(current_file, [])
        elif current_file is not None and line.startswith("@@ "):
            match = HUNK_RE.match(line)
            if not match:
                continue
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            if count > 0:
                changed[current_file].append((start, start + count - 1))

    if include_untracked:
        untracked = _run_git(
            root, ["ls-files", "--others", "--exclude-standard", "--", "src", "tests"]
        )
        if untracked.returncode != 0:
            raise RuntimeError(f"git ls-files failed: {untracked.stderr.strip()}")
        for rel in untracked.stdout.splitlines():
            norm = rel.strip().replace("\\", "/")
            if not _is_cpp_source(norm) or norm in changed:
                continue
            full_path = root / norm
            if not full_path.is_file():
                continue
            line_count = len(full_path.read_text(encoding="utf-8", errors="replace").splitlines())
            changed[norm] = [(1, max(1, line_count))]

    return {path: spans for path, spans in changed.items() if spans and (root / path).is_file()}


def _gather_scan_targets(root: Path, changed_files: list[str], scan_all: bool) -> list[str]:
    if scan_all:
        targets: list[str] = []
        for sub in ("src", "tests"):
            sub_dir = root / sub
            if sub_dir.is_dir():
                targets.extend(
                    p.relative_to(root).as_posix()
                    for p in sorted(sub_dir.rglob("*"))
                    if p.is_file() and _is_cpp_source(p.relative_to(root).as_posix())
                )
        return sorted(set(targets))

    candidate_set: set[str] = set()
    any_tests = False
    for rel in changed_files:
        norm = rel.replace("\\", "/")
        if norm.startswith("tests/"):
            any_tests = True
        parent_dir = (root / norm).parent
        if parent_dir.is_dir():
            for sibling in sorted(parent_dir.iterdir()):
                if not sibling.is_file():
                    continue
                sib_rel = sibling.relative_to(root).as_posix()
                if _is_cpp_source(sib_rel):
                    candidate_set.add(sib_rel)

    if any_tests:
        helper_path = root / "tests" / "test_gpu_helpers.hpp"
        if helper_path.is_file():
            candidate_set.add("tests/test_gpu_helpers.hpp")

    return sorted(candidate_set)


def _run_lizard_duplicates(
    lizard_cmd: list[str], root: Path, targets: list[str]
) -> tuple[list[list[BlockSpan]], list[str]]:
    if not targets:
        return [], []

    cmd = [*lizard_cmd, "-l", "cpp", "-Eduplicate", "-w", *targets]
    proc = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode not in (0, 1) or "Duplicates" not in proc.stdout:
        raise RuntimeError(
            f"lizard failed (exit {proc.returncode}):\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )

    clusters: list[list[BlockSpan]] = []
    summary_lines: list[str] = []
    in_duplicates = False
    current_cluster: list[BlockSpan] | None = None

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not in_duplicates:
            if line == "Duplicates":
                in_duplicates = True
            continue
        if line == "Duplicate block:":
            current_cluster = []
            continue
        if current_cluster is not None:
            if line.startswith("^"):
                if current_cluster:
                    clusters.append(current_cluster)
                current_cluster = None
                continue
            if line.startswith("-"):
                continue
            match = DUP_LINE_RE.match(line)
            if match:
                norm_path = match.group("path").replace("\\", "/")
                current_cluster.append(
                    BlockSpan(
                        path=norm_path,
                        start=int(match.group("start")),
                        end=int(match.group("end")),
                    )
                )
            continue
        if line.startswith("Total duplicate rate:") or line.startswith("Total unique rate:"):
            summary_lines.append(line)

    if current_cluster:
        clusters.append(current_cluster)

    return clusters, summary_lines


def _load_file_lines(root: Path, rel_path: str, cache: dict[str, list[str]]) -> list[str]:
    if rel_path not in cache:
        full_path = root / rel_path
        if full_path.is_file():
            cache[rel_path] = full_path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            cache[rel_path] = []
    return cache[rel_path]


def _effective_span_lines(
    root: Path, span: BlockSpan, file_cache: dict[str, list[str]]
) -> int:
    lines = _load_file_lines(root, span.path, file_cache)
    if not lines:
        return span.lines
    lo = max(1, span.start) - 1
    hi = min(len(lines), span.end)
    count = 0
    for raw in lines[lo:hi]:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith(("//", "#include", "#pragma", "using ", "namespace ")):
            continue
        if stripped in {"{", "}", "};", ");"}:
            continue
        count += 1
    return count


def _filter_clusters(
    root: Path,
    clusters: list[list[BlockSpan]],
    min_lines: int,
    changed: dict[str, list[tuple[int, int]]],
    scan_all: bool,
) -> list[tuple[list[BlockSpan], int]]:
    file_cache: dict[str, list[str]] = {}
    flagged: list[tuple[list[BlockSpan], int]] = []
    for cluster in clusters:
        seen: set[BlockSpan] = set()
        qualifying: list[tuple[BlockSpan, int]] = []
        for span in cluster:
            if span.lines < min_lines or span in seen:
                continue
            eff_lines = _effective_span_lines(root, span, file_cache)
            if eff_lines < min_lines:
                continue
            seen.add(span)
            qualifying.append((span, eff_lines))

        if len(qualifying) < 2:
            continue

        spans_only = [s for s, _ in qualifying]
        max_eff = max(eff for _, eff in qualifying)
        if scan_all or any(
            span.overlaps(changed.get(span.path, [])) for span in spans_only
        ):
            flagged.append((spans_only, max_eff))

    return flagged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check C++/CUDA code duplication via lizard -Eduplicate."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root.")
    parser.add_argument(
        "--diff-base",
        type=str,
        default=None,
        help="Git diff spec for diff-scoped mode (default: working tree vs HEAD, else HEAD~1..HEAD).",
    )
    parser.add_argument(
        "--min-lines",
        type=int,
        default=12,
        help="Minimum line span per duplicate occurrence (default: 12).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan all src/ and tests/ files (informational unless --fail-on-clones is set).",
    )
    parser.add_argument(
        "--fail-on-clones",
        action="store_true",
        help="Exit non-zero if qualifying clone clusters are detected.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    try:
        lizard_cmd = _find_lizard_cmd()
    except RuntimeError as exc:
        print(f"check_duplication: {exc}", file=sys.stderr)
        return 2

    changed: dict[str, list[tuple[int, int]]] = {}
    diff_label = "full-repo"
    if not args.all:
        try:
            if args.diff_base is not None:
                diff_base = args.diff_base
                include_untracked = ".." not in diff_base and "..." not in diff_base
            else:
                diff_base, include_untracked = _resolve_default_diff_base(root)
            diff_label = diff_base
            changed = _collect_diff_changes(root, diff_base, include_untracked)
        except RuntimeError as exc:
            print(f"check_duplication: {exc}", file=sys.stderr)
            return 2

        if not changed:
            print(
                f"check_duplication: OK (diff '{diff_label}' touched 0 C++/CUDA lines under src/ or tests/)"
            )
            return 0

    targets = _gather_scan_targets(root, sorted(changed.keys()), args.all)
    if not targets:
        print("check_duplication: OK (0 scan targets)")
        return 0

    try:
        raw_clusters, rate_summary = _run_lizard_duplicates(lizard_cmd, root, targets)
    except RuntimeError as exc:
        print(f"check_duplication: {exc}", file=sys.stderr)
        return 2

    flagged = _filter_clusters(root, raw_clusters, args.min_lines, changed, args.all)
    mode = f"all ({len(targets)} files)" if args.all else f"diff '{diff_label}' ({len(changed)} changed, {len(targets)} scanned)"

    if not flagged:
        extra = f" [{', '.join(rate_summary)}]" if rate_summary else ""
        print(
            f"check_duplication: OK ({mode}, 0 clone clusters >= {args.min_lines} effective lines){extra}"
        )
        return 0

    print(
        f"check_duplication: FOUND {len(flagged)} clone cluster(s) >= {args.min_lines} effective lines ({mode}):"
    )
    for idx, (cluster, eff_lines) in enumerate(flagged, start=1):
        print(f"  Clone cluster #{idx} (~{eff_lines} effective lines):")
        for span in cluster:
            touched = " [modified]" if (not args.all and span.overlaps(changed.get(span.path, []))) else ""
            print(f"    {span.path}:{span.start}-{span.end} ({span.lines} lines){touched}")

    return 1 if args.fail_on_clones else 0


if __name__ == "__main__":
    raise SystemExit(main())
