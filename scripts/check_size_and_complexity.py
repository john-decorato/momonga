#!/usr/bin/env python3
"""Diff-scoped function complexity gate (via lizard) and advisory high-water file-size ratchet."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import check_duplication

CPP_EXTENSIONS = check_duplication.CPP_EXTENSIONS
PYTHON_EXTENSIONS = {".py"}
TRACKED_ROOTS = ("src", "tests", "scripts")
ALLOW_COMPLEX_MARKER = "size-lint: allow-complex-function"
LUT_DATA_PATTERNS = (
    "*_lut.cpp",
    "*_lut.hpp",
    "*_table.cpp",
    "*_table.cuh",
    "*_table.hpp",
    "sobol_table.*",
)


@dataclass(frozen=True)
class FunctionMetric:
    path: str
    name: str
    long_name: str
    nloc: int
    ccn: int
    start_line: int
    end_line: int

    def overlaps(self, ranges: list[tuple[int, int]]) -> bool:
        return any(self.start_line <= hi and self.end_line >= lo for lo, hi in ranges)


@dataclass(frozen=True)
class ComplexityFinding:
    metric: FunctionMetric
    reason: str
    base_nloc: int | None
    base_ccn: int | None


@dataclass(frozen=True)
class FileSizeWarning:
    path: str
    current_lines: int
    base_lines: int | None
    reason: str


@dataclass(frozen=True)
class DiffFileInfo:
    path: str
    status: str
    hunks: list[tuple[int, int]]


def _is_tracked_source(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if not any(norm.startswith(f"{root}/") for root in TRACKED_ROOTS):
        return False
    suffix = Path(norm).suffix.lower()
    if norm.startswith("scripts/"):
        return suffix in PYTHON_EXTENSIONS
    return suffix in CPP_EXTENSIONS


def _complexity_language(rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/")
    suffix = Path(norm).suffix.lower()
    if norm.startswith("src/") and suffix in CPP_EXTENSIONS:
        return "cpp"
    if norm.startswith("scripts/") and not norm.startswith("scripts/tests/") and suffix in PYTHON_EXTENSIONS:
        return "python"
    return None


def _is_lut_or_generated_data(rel_path: str) -> bool:
    name = Path(rel_path).name.lower()
    return any(fnmatch.fnmatch(name, pat) for pat in LUT_DATA_PATTERNS)


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return check_duplication._run_git(root, args)


def _has_working_tree_changes(root: Path) -> bool:
    status = _run_git(root, ["status", "--porcelain", "--", *TRACKED_ROOTS])
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr.strip()}")
    for raw_line in status.stdout.splitlines():
        if len(raw_line) < 4:
            continue
        entry = raw_line[3:].strip()
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1]
        if _is_tracked_source(entry):
            return True
    return False


def _resolve_diff_spec(root: Path, diff_base: str | None) -> tuple[str, str, bool]:
    """Return (diff_arg, base_rev_for_git_show, include_untracked)."""
    if diff_base is not None:
        if "..." in diff_base:
            left = diff_base.split("...", 1)[0] or "HEAD"
            mb = _run_git(root, ["merge-base", left, "HEAD"])
            base_rev = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else left
            return diff_base, base_rev, False
        if ".." in diff_base:
            left = diff_base.split("..", 1)[0] or "HEAD~1"
            return diff_base, left, False
        return diff_base, diff_base, True

    if _has_working_tree_changes(root):
        return "HEAD", "HEAD", True

    parent_check = _run_git(root, ["rev-parse", "--verify", "HEAD~1"])
    if parent_check.returncode == 0:
        return "HEAD~1..HEAD", "HEAD~1", False
    return "HEAD", "HEAD", True


def _collect_diff_files(
    root: Path, diff_spec: str, include_untracked: bool
) -> dict[str, DiffFileInfo]:
    status_proc = _run_git(
        root,
        ["diff", "-M", "--name-status", "--diff-filter=ACMR", diff_spec, "--", *TRACKED_ROOTS],
    )
    if status_proc.returncode != 0:
        raise RuntimeError(f"git diff --name-status failed for '{diff_spec}': {status_proc.stderr.strip()}")

    statuses: dict[str, str] = {}
    for raw in status_proc.stdout.splitlines():
        parts = raw.split("\t")
        if len(parts) < 2:
            continue
        code = parts[0].strip()[:1]
        rel = parts[-1].strip().replace("\\", "/")
        if _is_tracked_source(rel):
            statuses[rel] = code

    diff_proc = _run_git(
        root,
        ["diff", "-M", "-U0", "--diff-filter=ACMR", diff_spec, "--", *TRACKED_ROOTS],
    )
    if diff_proc.returncode != 0:
        raise RuntimeError(f"git diff failed for '{diff_spec}': {diff_proc.stderr.strip()}")

    hunks_by_file: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    for line in diff_proc.stdout.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current_file = None
                continue
            if target.startswith("b/"):
                target = target[2:]
            norm = target.replace("\\", "/")
            current_file = norm if _is_tracked_source(norm) else None
            if current_file is not None:
                hunks_by_file.setdefault(current_file, [])
        elif current_file is not None and line.startswith("@@ "):
            match = check_duplication.HUNK_RE.match(line)
            if not match:
                continue
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            if count > 0:
                hunks_by_file[current_file].append((start, start + count - 1))

    if include_untracked:
        untracked = _run_git(
            root, ["ls-files", "--others", "--exclude-standard", "--", *TRACKED_ROOTS]
        )
        if untracked.returncode != 0:
            raise RuntimeError(f"git ls-files failed: {untracked.stderr.strip()}")
        for rel in untracked.stdout.splitlines():
            norm = rel.strip().replace("\\", "/")
            if not _is_tracked_source(norm) or norm in hunks_by_file:
                continue
            full_path = root / norm
            if not full_path.is_file():
                continue
            line_count = len(full_path.read_text(encoding="utf-8", errors="replace").splitlines())
            statuses[norm] = "A"
            hunks_by_file[norm] = [(1, max(1, line_count))]

    result: dict[str, DiffFileInfo] = {}
    for rel, hunks in hunks_by_file.items():
        if hunks and (root / rel).is_file():
            result[rel] = DiffFileInfo(path=rel, status=statuses.get(rel, "M"), hunks=hunks)
    return result


def _read_base_file(root: Path, base_rev: str, rel_path: str) -> str | None:
    proc = _run_git(root, ["show", f"{base_rev}:{rel_path}"])
    if proc.returncode != 0:
        return None
    return proc.stdout


def _run_lizard_csv(
    lizard_cmd: list[str], cwd: Path, lang: str, targets: list[str]
) -> list[FunctionMetric]:
    if not targets:
        return []
    cmd = [*lizard_cmd, "-l", lang, "--csv", *targets]
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"lizard --csv failed (exit {proc.returncode}):\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )

    metrics: list[FunctionMetric] = []
    for row in csv.reader(io.StringIO(proc.stdout)):
        if len(row) < 11:
            continue
        try:
            nloc = int(row[0])
            ccn = int(row[1])
            start_line = int(row[9])
            end_line = int(row[10])
        except ValueError:
            continue
        metrics.append(
            FunctionMetric(
                path=row[6].replace("\\", "/"),
                name=row[7],
                long_name=row[8],
                nloc=nloc,
                ccn=ccn,
                start_line=start_line,
                end_line=end_line,
            )
        )
    return metrics


def _has_allow_complex_comment(lines: list[str], start_line: int) -> bool:
    lo = max(1, start_line - 2) - 1
    hi = min(len(lines), start_line)
    return any(ALLOW_COMPLEX_MARKER in raw for raw in lines[lo:hi])


def _load_base_metrics(
    lizard_cmd: list[str],
    root: Path,
    base_rev: str,
    rel_paths: list[str],
) -> dict[str, list[FunctionMetric]]:
    by_lang: dict[str, list[tuple[str, str]]] = {}
    for rel in rel_paths:
        lang = _complexity_language(rel)
        if not lang:
            continue
        text = _read_base_file(root, base_rev, rel)
        if text is not None:
            by_lang.setdefault(lang, []).append((rel, text))

    out: dict[str, list[FunctionMetric]] = {}
    if not by_lang:
        return out

    with tempfile.TemporaryDirectory(prefix="momonga_lizard_base_") as td:
        tmp_root = Path(td)
        for lang, items in by_lang.items():
            tmp_targets: list[str] = []
            for rel, text in items:
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(text, encoding="utf-8", errors="replace")
                tmp_targets.append(rel)
            for metric in _run_lizard_csv(lizard_cmd, tmp_root, lang, tmp_targets):
                out.setdefault(metric.path, []).append(metric)
    return out


def _match_base_function(
    metric: FunctionMetric, base_list: list[FunctionMetric]
) -> FunctionMetric | None:
    for cand in base_list:
        if cand.long_name == metric.long_name:
            return cand
    name_matches = [cand for cand in base_list if cand.name == metric.name]
    if len(name_matches) == 1:
        return name_matches[0]
    if name_matches:
        return min(name_matches, key=lambda c: abs(c.start_line - metric.start_line))
    return None


def _evaluate_complexity(
    lizard_cmd: list[str],
    root: Path,
    base_rev: str,
    diff_files: dict[str, DiffFileInfo],
    max_fn_nloc: int,
    max_fn_ccn: int,
    legacy_nloc_grace: int,
    legacy_ccn_grace: int,
) -> tuple[list[ComplexityFinding], int]:
    targets_by_lang: dict[str, list[str]] = {}
    for rel in sorted(diff_files):
        lang = _complexity_language(rel)
        if lang:
            targets_by_lang.setdefault(lang, []).append(rel)

    scanned_count = sum(len(v) for v in targets_by_lang.values())
    if scanned_count == 0:
        return [], 0

    candidates: list[FunctionMetric] = []
    file_lines_cache: dict[str, list[str]] = {}
    for lang, targets in targets_by_lang.items():
        for metric in _run_lizard_csv(lizard_cmd, root, lang, targets):
            if metric.nloc <= max_fn_nloc and metric.ccn <= max_fn_ccn:
                continue
            info = diff_files.get(metric.path)
            if info is None:
                continue
            if info.status != "A" and not metric.overlaps(info.hunks):
                continue
            lines = file_lines_cache.setdefault(
                metric.path,
                (root / metric.path).read_text(encoding="utf-8", errors="replace").splitlines(),
            )
            if _has_allow_complex_comment(lines, metric.start_line):
                continue
            candidates.append(metric)

    if not candidates:
        return [], scanned_count

    need_base = sorted({m.path for m in candidates if diff_files[m.path].status != "A"})
    base_metrics = _load_base_metrics(lizard_cmd, root, base_rev, need_base)

    findings: list[ComplexityFinding] = []
    for metric in candidates:
        info = diff_files[metric.path]
        base_fn = None if info.status == "A" else _match_base_function(metric, base_metrics.get(metric.path, []))
        over_nloc = metric.nloc > max_fn_nloc
        over_ccn = metric.ccn > max_fn_ccn

        if base_fn is None:
            parts: list[str] = []
            if over_nloc:
                parts.append(f"NLOC {metric.nloc} > {max_fn_nloc}")
            if over_ccn:
                parts.append(f"CCN {metric.ccn} > {max_fn_ccn}")
            findings.append(ComplexityFinding(metric, f"new function exceeds budget ({', '.join(parts)})", None, None))
            continue

        was_over_nloc = base_fn.nloc > max_fn_nloc
        was_over_ccn = base_fn.ccn > max_fn_ccn
        reasons: list[str] = []
        if over_nloc and not was_over_nloc:
            reasons.append(f"NLOC crossed limit ({base_fn.nloc} -> {metric.nloc} > {max_fn_nloc})")
        elif over_nloc and metric.nloc > base_fn.nloc + legacy_nloc_grace:
            reasons.append(
                f"legacy function NLOC grew by +{metric.nloc - base_fn.nloc} "
                f"({base_fn.nloc} -> {metric.nloc}, grace +{legacy_nloc_grace})"
            )

        if over_ccn and not was_over_ccn:
            reasons.append(f"CCN crossed limit ({base_fn.ccn} -> {metric.ccn} > {max_fn_ccn})")
        elif over_ccn and metric.ccn > base_fn.ccn + legacy_ccn_grace:
            reasons.append(
                f"legacy function CCN grew by +{metric.ccn - base_fn.ccn} "
                f"({base_fn.ccn} -> {metric.ccn}, grace +{legacy_ccn_grace})"
            )

        if reasons:
            findings.append(ComplexityFinding(metric, "; ".join(reasons), base_fn.nloc, base_fn.ccn))

    return findings, scanned_count


def _evaluate_file_size_ratchet(
    root: Path,
    base_rev: str,
    diff_files: dict[str, DiffFileInfo],
    max_new_file_lines: int,
    large_file_threshold: int,
    max_large_file_growth: int,
) -> list[FileSizeWarning]:
    warnings: list[FileSizeWarning] = []
    for rel in sorted(diff_files):
        if _is_lut_or_generated_data(rel):
            continue
        info = diff_files[rel]
        full_path = root / rel
        current_lines = len(full_path.read_text(encoding="utf-8", errors="replace").splitlines())

        if info.status == "A":
            if current_lines > max_new_file_lines:
                warnings.append(
                    FileSizeWarning(
                        path=rel,
                        current_lines=current_lines,
                        base_lines=None,
                        reason=f"new file has {current_lines} lines (> {max_new_file_lines}); consider splitting by subsystem",
                    )
                )
            continue

        if current_lines < large_file_threshold:
            continue
        base_text = _read_base_file(root, base_rev, rel)
        if base_text is None:
            if current_lines > max_new_file_lines:
                warnings.append(
                    FileSizeWarning(
                        path=rel,
                        current_lines=current_lines,
                        base_lines=None,
                        reason=f"new file has {current_lines} lines (> {max_new_file_lines}); consider splitting by subsystem",
                    )
                )
            continue

        base_lines = len(base_text.splitlines())
        growth = current_lines - base_lines
        if growth > max_large_file_growth:
            warnings.append(
                FileSizeWarning(
                    path=rel,
                    current_lines=current_lines,
                    base_lines=base_lines,
                    reason=(
                        f"large file grew by +{growth} lines ({base_lines} -> {current_lines}, "
                        f"threshold >= {large_file_threshold}, growth budget +{max_large_file_growth}); "
                        "consider extracting a cohesive module"
                    ),
                )
            )
    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff-scoped function length/complexity gate (lizard) and advisory file-size ratchet."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root.")
    parser.add_argument(
        "--diff-base",
        type=str,
        default=None,
        help="Git diff spec (default: working tree vs HEAD, else HEAD~1..HEAD).",
    )
    parser.add_argument("--max-fn-nloc", type=int, default=200, help="Max NLOC per function (default: 200).")
    parser.add_argument("--max-fn-ccn", type=int, default=60, help="Max CCN per function (default: 60).")
    parser.add_argument(
        "--legacy-nloc-grace",
        type=int,
        default=15,
        help="Allowed NLOC growth on already-oversized legacy functions (default: 15).",
    )
    parser.add_argument(
        "--legacy-ccn-grace",
        type=int,
        default=5,
        help="Allowed CCN growth on already-complex legacy functions (default: 5).",
    )
    parser.add_argument(
        "--max-new-file-lines",
        type=int,
        default=1500,
        help="Advisory warning threshold for newly created non-LUT files (default: 1500).",
    )
    parser.add_argument(
        "--large-file-threshold",
        type=int,
        default=2500,
        help="File line count above which large-file growth warnings apply (default: 2500).",
    )
    parser.add_argument(
        "--max-large-file-growth",
        type=int,
        default=200,
        help="Advisory net line growth threshold for large files (default: 200).",
    )
    parser.add_argument(
        "--fail-on-complexity",
        action="store_true",
        help="Exit non-zero if diff-scoped function complexity violations are detected.",
    )
    parser.add_argument(
        "--fail-on-file-size",
        action="store_true",
        help="Exit non-zero if file-size ratchet warnings are triggered (advisory by default).",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    try:
        lizard_cmd = check_duplication._find_lizard_cmd()
        diff_spec, base_rev, include_untracked = _resolve_diff_spec(root, args.diff_base)
        diff_files = _collect_diff_files(root, diff_spec, include_untracked)
    except RuntimeError as exc:
        print(f"check_size_and_complexity: {exc}", file=sys.stderr)
        return 2

    if not diff_files:
        print(
            f"check_size_and_complexity: OK (diff '{diff_spec}' touched 0 tracked source files)"
        )
        return 0

    try:
        complexity_findings, scanned_complexity = _evaluate_complexity(
            lizard_cmd=lizard_cmd,
            root=root,
            base_rev=base_rev,
            diff_files=diff_files,
            max_fn_nloc=args.max_fn_nloc,
            max_fn_ccn=args.max_fn_ccn,
            legacy_nloc_grace=args.legacy_nloc_grace,
            legacy_ccn_grace=args.legacy_ccn_grace,
        )
    except RuntimeError as exc:
        print(f"check_size_and_complexity: {exc}", file=sys.stderr)
        return 2

    size_warnings = _evaluate_file_size_ratchet(
        root=root,
        base_rev=base_rev,
        diff_files=diff_files,
        max_new_file_lines=args.max_new_file_lines,
        large_file_threshold=args.large_file_threshold,
        max_large_file_growth=args.max_large_file_growth,
    )

    for warn in size_warnings:
        print(f"[WARN] check_size_and_complexity: {warn.path}: {warn.reason}")

    if complexity_findings:
        print(
            f"check_size_and_complexity: FOUND {len(complexity_findings)} function complexity violation(s) "
            f"(diff '{diff_spec}', {scanned_complexity} file(s) analyzed):"
        )
        for f in complexity_findings:
            m = f.metric
            print(
                f"  {m.path}:{m.start_line}-{m.end_line} {m.name} "
                f"(NLOC={m.nloc}, CCN={m.ccn}): {f.reason}"
            )
    else:
        warn_note = f", {len(size_warnings)} advisory file-size warning(s)" if size_warnings else ""
        print(
            f"check_size_and_complexity: OK (diff '{diff_spec}', {len(diff_files)} changed, "
            f"{scanned_complexity} complexity-scanned, 0 violations <= {args.max_fn_nloc} NLOC / "
            f"{args.max_fn_ccn} CCN{warn_note})"
        )

    if complexity_findings and args.fail_on_complexity:
        return 1
    if size_warnings and args.fail_on_file_size:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
