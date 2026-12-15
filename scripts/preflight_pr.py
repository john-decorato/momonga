#!/usr/bin/env python3
"""PR & session-closeout preflight checks and Markdown verification summary generator."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain
import check_gpu_rules

ROOT_SCRATCH_EXTENSIONS = {
    ".obj",
    ".exr",
    ".png",
    ".hdr",
    ".ppm",
    ".pfm",
    ".bmp",
    ".jpg",
    ".jpeg",
    ".tga",
    ".tif",
    ".tiff",
    ".bvhcache",
    ".nsys-rep",
    ".ncu-rep",
    ".sqlite",
    ".pdb",
    ".ilk",
    ".exp",
    ".o",
    ".tmp",
    ".log",
}

ROOT_SCRATCH_NAMES = {
    "render.png",
    "imgui.ini",
    "a.out",
    "a.exe",
}

DECISIONS_HEADER = "ts\tphase\tdecision\twhy\tevidence\tresult"


def is_root_scratch_filename(name: str) -> bool:
    """Return True if a top-level repo-root filename looks like a stray scratch artifact."""
    low = name.lower()
    if low in ROOT_SCRATCH_NAMES:
        return True
    return Path(low).suffix in ROOT_SCRATCH_EXTENSIONS


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def check_branch(root: Path) -> dict[str, Any]:
    """Verify current git branch is not 'main' and check for shadow origin/* local refs."""
    errors: list[str] = []
    warnings: list[str] = []

    sym = _run_git(root, ["symbolic-ref", "--quiet", "--short", "HEAD"])
    branch: str | None = None
    detached = False
    if sym.returncode == 0 and sym.stdout.strip():
        branch = sym.stdout.strip()
    else:
        abbr = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
        if abbr.returncode == 0 and abbr.stdout.strip():
            branch = abbr.stdout.strip()
            detached = branch == "HEAD"
        else:
            errors.append(
                f"Unable to determine current git branch in '{root}': "
                f"{(abbr.stderr or sym.stderr).strip() or 'not a git repository'}"
            )

    sha_proc = _run_git(root, ["rev-parse", "HEAD"])
    head_sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else None

    is_main = branch == "main"
    if is_main:
        errors.append(
            "Current branch is 'main'; create a feature/bead branch before opening a PR."
        )
    elif detached:
        warnings.append(
            "Repository is on a detached HEAD; create/checkout a named branch before pushing a PR."
        )

    shadow_branches: list[str] = []
    ref_proc = _run_git(root, ["for-each-ref", "--format=%(refname)", "refs/heads/origin"])
    if ref_proc.returncode == 0:
        for line in ref_proc.stdout.splitlines():
            ref = line.strip()
            if ref:
                bname = ref.removeprefix("refs/heads/")
                shadow_branches.append(bname)
                errors.append(
                    f"Local branch '{bname}' shadows remote tracking ref 'refs/remotes/{bname}'; "
                    f"delete it with 'git branch -D {bname}'."
                )

    return {
        "ok": not errors,
        "branch": branch,
        "head_sha": head_sha,
        "detached": detached,
        "is_main": is_main,
        "shadow_branches": shadow_branches,
        "errors": errors,
        "warnings": warnings,
    }


def check_working_tree(root: Path, require_clean: bool = False) -> dict[str, Any]:
    """Inspect modified/staged/untracked files and stray root scratch artifacts."""
    errors: list[str] = []
    warnings: list[str] = []

    staged: list[str] = []
    modified: list[str] = []
    untracked: list[str] = []

    st = _run_git(root, ["status", "--porcelain=v1", "-uall"])
    if st.returncode != 0:
        errors.append(f"git status failed: {st.stderr.strip()}")
    else:
        for raw in st.stdout.splitlines():
            if len(raw) < 4:
                continue
            x, y = raw[0], raw[1]
            path_part = raw[3:]
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1]
            norm = path_part.replace("\\", "/")
            if x == "?" and y == "?":
                untracked.append(norm)
            else:
                if x not in (" ", "?", "!"):
                    staged.append(norm)
                if y not in (" ", "?", "!"):
                    modified.append(norm)

    # Scan repo root directly as well because .gitignore hides *.obj, *.exr, *.png, etc.
    stray_set: set[str] = set()
    try:
        for entry in root.iterdir():
            if entry.is_file() and is_root_scratch_filename(entry.name):
                stray_set.add(entry.name)
    except OSError as exc:
        errors.append(f"Failed to scan repository root '{root}': {exc}")

    for path_list in (staged, modified, untracked):
        for rel in path_list:
            if "/" not in rel and is_root_scratch_filename(rel):
                stray_set.add(rel)

    stray_root_scratch = sorted(stray_set)
    if stray_root_scratch:
        errors.append(
            "Stray root scratch artifact(s) detected in repository root: "
            + ", ".join(stray_root_scratch)
        )

    is_dirty = bool(staged or modified or untracked)
    if is_dirty:
        msg = (
            f"Working tree has uncommitted changes "
            f"(staged={len(staged)}, modified={len(modified)}, untracked={len(untracked)})."
        )
        if require_clean:
            errors.append(msg)
        else:
            warnings.append(msg)

    return {
        "ok": not errors,
        "clean": not is_dirty and not stray_root_scratch,
        "staged": sorted(staged),
        "modified": sorted(modified),
        "untracked": sorted(untracked),
        "stray_root_scratch": stray_root_scratch,
        "errors": errors,
        "warnings": warnings,
    }


def _resolve_base_ref(root: Path, preferred_base: str | None) -> str | None:
    candidates = [preferred_base] if preferred_base else ["main", "origin/main"]
    for ref in candidates:
        if not ref:
            continue
        chk = _run_git(root, ["rev-parse", "--verify", "--quiet", ref])
        if chk.returncode == 0:
            return ref
    return None


def _count_added_decision_rows_from_diff(diff_text: str) -> int:
    added = 0
    for line in diff_text.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        body = line[1:].strip()
        if not body or body == DECISIONS_HEADER:
            continue
        if "\t" in body:
            added += 1
    return added


def check_decisions(
    root: Path,
    base_ref: str | None = None,
    require_decision_row: bool = False,
) -> dict[str, Any]:
    """Validate decisions.tsv formatting via check_gpu_rules and inspect branch row additions."""
    errors: list[str] = []
    warnings: list[str] = []
    decisions_path = root / "decisions.tsv"
    exists = decisions_path.exists()
    row_count = 0

    if not exists:
        msg = "decisions.tsv not found in repository root."
        if require_decision_row:
            errors.append(msg)
        else:
            warnings.append(msg)
        return {
            "ok": not errors,
            "exists": False,
            "format_valid": False,
            "row_count": 0,
            "base_ref": None,
            "branch_added_rows": 0,
            "errors": errors,
            "warnings": warnings,
        }

    raw_lines = decisions_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw_lines[1:]:
        if line.strip():
            row_count += 1

    # Reuse check_gpu_rules.check_decisions_and_repo_hygiene for canonical TSV validation
    captured_stderr = io.StringIO()
    with contextlib.redirect_stderr(captured_stderr):
        hygiene_errors = check_gpu_rules.check_decisions_and_repo_hygiene(root)

    format_errors = [e for e in hygiene_errors if e.startswith("decisions.tsv")]
    errors.extend(format_errors)
    for warn_line in captured_stderr.getvalue().splitlines():
        if "decisions.tsv" in warn_line:
            warnings.append(warn_line.removeprefix("[WARN] ").strip())

    resolved_base = _resolve_base_ref(root, base_ref)
    branch_added_rows = 0
    tracked_proc = _run_git(root, ["ls-files", "--error-unmatch", "decisions.tsv"])
    if tracked_proc.returncode != 0:
        branch_added_rows = row_count
    else:
        diff_target: str | None = None
        if resolved_base is not None:
            mb = _run_git(root, ["merge-base", resolved_base, "HEAD"])
            if mb.returncode == 0 and mb.stdout.strip():
                diff_target = mb.stdout.strip()
        if diff_target is None:
            head_chk = _run_git(root, ["rev-parse", "--verify", "--quiet", "HEAD"])
            if head_chk.returncode == 0:
                diff_target = "HEAD"
        if diff_target is not None:
            diff_proc = _run_git(root, ["diff", "-U0", diff_target, "--", "decisions.tsv"])
            if diff_proc.returncode == 0:
                branch_added_rows = _count_added_decision_rows_from_diff(diff_proc.stdout)

    if branch_added_rows == 0:
        msg = (
            "No new decisions.tsv row detected on current branch"
            + (f" relative to '{resolved_base}'" if resolved_base else "")
            + "."
        )
        if require_decision_row:
            errors.append(msg)
        else:
            warnings.append(msg + " (advisory; pass --require-decision-row to enforce)")

    return {
        "ok": not errors,
        "exists": True,
        "format_valid": not format_errors,
        "row_count": row_count,
        "base_ref": resolved_base,
        "branch_added_rows": branch_added_rows,
        "errors": errors,
        "warnings": warnings,
    }


def check_beads(root: Path, timeout_s: float = 10.0) -> dict[str, Any]:
    """Query open/in-progress beads if bd is installed; never fail if offline or absent."""
    bd_exe = shutil.which("bd")
    if not bd_exe:
        return {
            "installed": False,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": "bd executable not found on PATH",
        }
    if not (root / ".beads").exists():
        return {
            "installed": True,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": "no .beads directory in repository",
        }
    try:
        proc = subprocess.run(
            [
                bd_exe,
                "--directory",
                str(root),
                "list",
                "--status",
                "open,in_progress",
                "--json",
                "--brief",
                "--readonly",
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "installed": True,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": f"bd unavailable/offline: {exc}",
        }

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        hint = detail[0] if detail else f"exit {proc.returncode}"
        return {
            "installed": True,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": f"bd query failed (offline or uninitialized): {hint}",
        }

    try:
        raw_items = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as exc:
        return {
            "installed": True,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": f"bd returned invalid JSON: {exc}",
        }

    if not isinstance(raw_items, list):
        raw_items = []

    open_items: list[dict[str, Any]] = []
    in_progress_items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        compact = {
            "id": item.get("id", ""),
            "title": item.get("title", ""),
            "status": item.get("status", ""),
            "priority": item.get("priority"),
            "issue_type": item.get("issue_type", ""),
        }
        if compact["status"] == "in_progress":
            in_progress_items.append(compact)
        elif compact["status"] == "open":
            open_items.append(compact)

    return {
        "installed": True,
        "available": True,
        "open_count": len(open_items),
        "in_progress_count": len(in_progress_items),
        "open": open_items,
        "in_progress": in_progress_items,
        "note": None,
    }


def _default_ptxas_exes(root: Path) -> list[Path]:
    exe_suffix = ".exe" if os.name == "nt" else ""
    return [
        root / "build" / f"momonga{exe_suffix}",
        root / "build" / f"test_core{exe_suffix}",
    ]


def collect_build_and_ptxas(
    root: Path,
    build_log: Path,
    ptxas_exes: list[Path] | None = None,
) -> dict[str, Any]:
    """Read build/build.log compiler warnings and query gpu_profiler.py ptxas --json."""
    log_exists = build_log.exists()
    warning_list: list[str] = []
    if log_exists:
        warning_list = check_gpu_rules.check_warnings_log(build_log)

    exe_list = list(ptxas_exes) if ptxas_exes else _default_ptxas_exes(root)
    profiler_script = Path(__file__).resolve().parent / "tools" / "gpu_profiler.py"
    ptxas_data: dict[str, Any] | None = None
    profiler_error: str | None = None

    if profiler_script.exists():
        cmd = [
            sys.executable,
            str(profiler_script),
            "ptxas",
            "--log",
            str(build_log),
            "--json",
        ]
        for exe_p in exe_list:
            cmd.extend(["--exe", str(exe_p)])
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, dict):
                    ptxas_data = parsed
            except json.JSONDecodeError as exc:
                profiler_error = f"gpu_profiler.py returned invalid JSON: {exc}"
        else:
            profiler_error = (
                (proc.stderr or proc.stdout).strip() or f"gpu_profiler.py exited {proc.returncode}"
            )

    if ptxas_data is None:
        details = _toolchain.parse_ptxas_log_details(build_log)
        kernels = sorted(details.kernels, key=lambda k: (-k["registers"], k["kernel"]))
        spills = [k for k in kernels if k["spill_stores"] > 0 or k["spill_loads"] > 0]
        ptxas_data = {
            "source": "build_log" if kernels else "none",
            "log_path": str(build_log),
            "kernel_count": len(kernels),
            "spill_kernel_count": len(spills),
            "spills_detected": spills,
            "zero_headroom_kernels": [],
            "max_registers": max((k["registers"] for k in kernels), default=0),
            "kernels": kernels,
        }

    top_kernels = [
        {
            "kernel": k.get("kernel", k.get("symbol", "")),
            "registers": k.get("registers", 0),
            "spill_stores": k.get("spill_stores", 0),
            "spill_loads": k.get("spill_loads", 0),
            "occupancy_pct": k.get("occupancy_pct"),
            "launch_bounds": k.get("launch_bounds"),
            "reg_headroom": k.get("reg_headroom"),
        }
        for k in ptxas_data.get("kernels", [])[:5]
    ]

    return {
        "build_log": str(build_log),
        "build_log_exists": log_exists,
        "warning_count": len(warning_list),
        "warnings": warning_list[:20],
        "ptxas_source": ptxas_data.get("source", "none"),
        "kernel_count": int(ptxas_data.get("kernel_count", 0)),
        "spill_kernel_count": int(ptxas_data.get("spill_kernel_count", 0)),
        "max_registers": int(ptxas_data.get("max_registers", 0)),
        "zero_headroom_count": len(ptxas_data.get("zero_headroom_kernels", [])),
        "top_kernels": top_kernels,
        "profiler_error": profiler_error,
    }


def collect_timings(timings_paths: list[Path]) -> list[dict[str, Any]]:
    """Summarize test_host / test_core --timings-json files."""
    suites: list[dict[str, Any]] = []
    for raw_path in timings_paths:
        path = Path(raw_path)
        suite_name = path.stem
        if not path.exists():
            suites.append(
                {
                    "suite": suite_name,
                    "path": str(path),
                    "exists": False,
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "total_ms": 0.0,
                    "slowest": [],
                    "error": f"timings file not found: {path}",
                }
            )
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, list):
                raise ValueError("expected JSON array of timing records")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            suites.append(
                {
                    "suite": suite_name,
                    "path": str(path),
                    "exists": True,
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "total_ms": 0.0,
                    "slowest": [],
                    "error": f"failed to parse timings JSON: {exc}",
                }
            )
            continue

        records: list[dict[str, Any]] = []
        for row in data:
            if not isinstance(row, dict) or "name" not in row:
                continue
            records.append(
                {
                    "name": str(row["name"]),
                    "elapsed_ms": float(row.get("elapsed_ms", 0.0)),
                    "passed": bool(row.get("passed", False)),
                }
            )

        passed = sum(1 for r in records if r["passed"])
        failed = len(records) - passed
        total_ms = round(sum(r["elapsed_ms"] for r in records), 2)
        slowest = sorted(records, key=lambda r: (-r["elapsed_ms"], r["name"]))[:3]
        suites.append(
            {
                "suite": suite_name,
                "path": str(path),
                "exists": True,
                "total": len(records),
                "passed": passed,
                "failed": failed,
                "total_ms": total_ms,
                "slowest": slowest,
                "error": None,
            }
        )
    return suites


def format_pr_summary_markdown(report: dict[str, Any]) -> str:
    """Render a ready-to-paste Markdown verification table for PR descriptions."""
    branch_info = report["branch"]
    wt_info = report["working_tree"]
    dec_info = report["decisions"]
    build_info = report["build"]
    beads_info = report["beads"]
    timings_info = report["timings"]

    rows: list[tuple[str, str, str]] = []

    b_name = branch_info.get("branch") or "<unknown>"
    b_sha = (branch_info.get("head_sha") or "")[:10]
    b_status = "PASS" if branch_info["ok"] else "FAIL"
    b_detail = f"`{b_name}`" + (f" (`{b_sha}`)" if b_sha else "")
    if branch_info.get("is_main"):
        b_detail += " — direct PR/commit from `main` blocked"
    elif branch_info.get("detached"):
        b_detail += " (detached HEAD)"
    rows.append(("Branch", b_status, b_detail))

    wt_status = "PASS" if wt_info["ok"] else "FAIL"
    stray = wt_info.get("stray_root_scratch", [])
    if stray:
        wt_detail = f"{len(stray)} stray root scratch file(s): " + ", ".join(
            f"`{s}`" for s in stray
        )
    elif wt_info.get("clean"):
        wt_detail = "Clean working tree; 0 stray root scratch files"
    else:
        wt_detail = (
            f"0 stray root scratch files "
            f"(staged={len(wt_info['staged'])}, modified={len(wt_info['modified'])}, "
            f"untracked={len(wt_info['untracked'])})"
        )
    rows.append(("Working Tree Hygiene", wt_status, wt_detail))

    if not dec_info.get("exists"):
        dec_status = "FAIL" if not dec_info["ok"] else "WARN"
        dec_detail = "`decisions.tsv` not found"
    else:
        if not dec_info["ok"]:
            dec_status = "FAIL"
        elif dec_info["branch_added_rows"] == 0:
            dec_status = "WARN"
        else:
            dec_status = "PASS"
        fmt_desc = "valid format" if dec_info["format_valid"] else "format errors"
        dec_detail = (
            f"{fmt_desc} ({dec_info['row_count']} rows; "
            f"+{dec_info['branch_added_rows']} on branch)"
        )
    rows.append(("`decisions.tsv`", dec_status, dec_detail))

    if build_info["build_log_exists"]:
        w_cnt = build_info["warning_count"]
        w_status = "PASS" if w_cnt == 0 else "FAIL"
        w_detail = f"{w_cnt} compiler warning(s)"
    else:
        w_status = "N/A"
        w_detail = "build log not found"
    rows.append(("Build Warnings (`build.log`)", w_status, w_detail))

    k_cnt = build_info["kernel_count"]
    sp_cnt = build_info["spill_kernel_count"]
    max_r = build_info["max_registers"]
    src_tag = build_info["ptxas_source"]
    if k_cnt > 0:
        p_status = "PASS" if sp_cnt == 0 else "FAIL"
        p_detail = f"{k_cnt} kernels, max {max_r} regs, {sp_cnt} spilling (`{src_tag}`)"
    else:
        p_status = "N/A"
        p_detail = "no ptxas/cuobjdump kernel metrics available"
    rows.append(("CUDA `ptxas` / `cuobjdump`", p_status, p_detail))

    for suite in timings_info:
        label = f"Test Timings (`{suite['suite']}`)"
        if suite.get("error"):
            rows.append((label, "FAIL", suite["error"]))
            continue
        t_status = "PASS" if suite["failed"] == 0 and suite["total"] > 0 else "FAIL"
        secs = suite["total_ms"] / 1000.0
        detail = f"{suite['passed']}/{suite['total']} passed in {secs:.2f}s"
        if suite["slowest"]:
            top = suite["slowest"][0]
            detail += f" (slowest: `{top['name']}` {top['elapsed_ms']:.1f} ms)"
        rows.append((label, t_status, detail))

    if beads_info.get("available"):
        bd_detail = (
            f"{beads_info['in_progress_count']} in-progress, "
            f"{beads_info['open_count']} open"
        )
        rows.append(("Beads (`bd`)", "INFO", bd_detail))
    else:
        rows.append(("Beads (`bd`)", "INFO", beads_info.get("note") or "unavailable"))

    lines = [
        "## PR Verification Summary",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for check_name, status, detail in rows:
        safe_detail = detail.replace("|", "\\|")
        lines.append(f"| {check_name} | {status} | {safe_detail} |")

    if build_info["top_kernels"]:
        lines.append("")
        lines.append("### Top CUDA Kernels by Register Count")
        for k in build_info["top_kernels"]:
            occ = f", {k['occupancy_pct']}% occ" if k.get("occupancy_pct") is not None else ""
            lb = f", lb={k['launch_bounds']}" if k.get("launch_bounds") else ""
            lines.append(
                f"- `{k['kernel']}`: {k['registers']} regs, "
                f"{k['spill_stores']}B/{k['spill_loads']}B spill{occ}{lb}"
            )

    if report["errors"]:
        lines.append("")
        lines.append("### Blocking Issues")
        for err in report["errors"]:
            lines.append(f"- {err}")

    if report["warnings"]:
        lines.append("")
        lines.append("### Advisories")
        for warn in report["warnings"]:
            lines.append(f"- {warn}")

    return "\n".join(lines) + "\n"


def run_preflight(
    root: Path,
    base_ref: str | None = None,
    require_decision_row: bool = False,
    require_clean: bool = False,
    build_log: Path | None = None,
    ptxas_exes: list[Path] | None = None,
    timings_paths: list[Path] | None = None,
    skip_bd: bool = False,
    include_pr_summary: bool = False,
) -> dict[str, Any]:
    """Run all PR closeout preflight checks and return a structured report."""
    resolved_root = root.resolve()
    branch_res = check_branch(resolved_root)
    wt_res = check_working_tree(resolved_root, require_clean=require_clean)
    dec_res = check_decisions(
        resolved_root,
        base_ref=base_ref,
        require_decision_row=require_decision_row,
    )
    beads_res = (
        {
            "installed": False,
            "available": False,
            "open_count": 0,
            "in_progress_count": 0,
            "open": [],
            "in_progress": [],
            "note": "skipped via --skip-bd",
        }
        if skip_bd
        else check_beads(resolved_root)
    )

    log_path = build_log if build_log is not None else (resolved_root / "build" / "build.log")
    build_res = collect_build_and_ptxas(resolved_root, log_path, ptxas_exes=ptxas_exes)
    timings_res = collect_timings(timings_paths or [])

    errors: list[str] = []
    warnings: list[str] = []
    for section in (branch_res, wt_res, dec_res):
        errors.extend(section["errors"])
        warnings.extend(section["warnings"])

    report: dict[str, Any] = {
        "ok": not errors,
        "root": str(resolved_root),
        "branch": branch_res,
        "working_tree": wt_res,
        "decisions": dec_res,
        "beads": beads_res,
        "build": build_res,
        "timings": timings_res,
        "errors": errors,
        "warnings": warnings,
    }
    if include_pr_summary:
        report["pr_summary_markdown"] = format_pr_summary_markdown(report)
    return report


def _format_human_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    status = "PASS" if report["ok"] else "FAIL"
    branch = report["branch"]
    wt = report["working_tree"]
    dec = report["decisions"]
    bd = report["beads"]
    build = report["build"]

    lines.append(f"preflight_pr: {status}")
    lines.append(
        f"  branch: {branch['branch']} (HEAD={(branch['head_sha'] or 'unborn')[:10]})"
    )
    lines.append(
        f"  working_tree: staged={len(wt['staged'])}, modified={len(wt['modified'])}, "
        f"untracked={len(wt['untracked'])}, stray_root_scratch={len(wt['stray_root_scratch'])}"
    )
    lines.append(
        f"  decisions.tsv: exists={dec['exists']}, valid={dec['format_valid']}, "
        f"rows={dec['row_count']}, branch_added={dec['branch_added_rows']}"
    )
    if bd["available"]:
        lines.append(
            f"  beads: in_progress={bd['in_progress_count']}, open={bd['open_count']}"
        )
    else:
        lines.append(f"  beads: unavailable ({bd['note']})")
    if build["build_log_exists"] or build["kernel_count"] > 0:
        lines.append(
            f"  build: warnings={build['warning_count']}, kernels={build['kernel_count']}, "
            f"max_regs={build['max_registers']}, spills={build['spill_kernel_count']} "
            f"({build['ptxas_source']})"
        )
    for err in report["errors"]:
        lines.append(f"  [ERROR] {err}")
    for warn in report["warnings"]:
        lines.append(f"  [WARN]  {warn}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Momonga PR & session-closeout preflight checker and summary generator."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root.")
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Base git ref for branch decisions.tsv diff (default: main or origin/main).",
    )
    parser.add_argument(
        "--require-decision-row",
        action="store_true",
        help="Fail if the current branch has not added a decisions.tsv row.",
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Fail if working tree has any modified/staged/untracked files.",
    )
    parser.add_argument(
        "--build-log",
        type=Path,
        default=None,
        help="Path to build.log for warnings and ptxas metrics (default: <root>/build/build.log).",
    )
    parser.add_argument(
        "--ptxas-exe",
        type=Path,
        action="append",
        default=None,
        help="Binary to inspect via gpu_profiler.py ptxas fallback (repeatable).",
    )
    parser.add_argument(
        "--timings-json",
        type=Path,
        action="append",
        default=[],
        help="Test runner --timings-json file to include in PR summary (repeatable).",
    )
    parser.add_argument(
        "--format-pr-summary",
        action="store_true",
        help="Emit ready-to-paste Markdown verification table for PR descriptions.",
    )
    parser.add_argument(
        "--skip-bd",
        action="store_true",
        help="Skip querying bd for open/in-progress beads.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    report = run_preflight(
        root=args.root,
        base_ref=args.base,
        require_decision_row=args.require_decision_row,
        require_clean=args.require_clean,
        build_log=args.build_log,
        ptxas_exes=args.ptxas_exe,
        timings_paths=args.timings_json,
        skip_bd=args.skip_bd,
        include_pr_summary=args.format_pr_summary,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    elif args.format_pr_summary:
        sys.stdout.write(report["pr_summary_markdown"])
    else:
        sys.stdout.write(_format_human_report(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
