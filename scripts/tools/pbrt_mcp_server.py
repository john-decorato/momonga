#!/usr/bin/env python3
"""Zero-dependency stdio JSON-RPC 2.0 MCP server for Momonga dev tools."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import _toolchain


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
RENDER_INSPECTOR = TOOLS_DIR / "render_inspector.py"
GPU_PROFILER = TOOLS_DIR / "gpu_profiler.py"
PYTHON_EXE = sys.executable

SKIP_DIRS = {".git", "build", "build-relwithdebinfo", "third_party", "out", "__pycache__"}

_WORKSPACE_PROP: dict[str, Any] = {
    "type": "string",
    "description": (
        "Optional workspace/worktree root override. Defaults to PBRT_WORKSPACE_ROOT env, "
        "then current working directory git top-level, then the repository containing this server."
    ),
}

_AST_GREP_SHORT_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^:\r\n]+):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<severity>[A-Za-z]+)\[(?P<rule>[^\]]+)\]:\s*(?P<message>.*)$"
)
_DUP_CLUSTER_RE = re.compile(r"^\s*Clone cluster #(\d+)\s*\(~(\d+)\s+effective lines\):")
_DUP_SPAN_RE = re.compile(
    r"^\s*(?P<file>.+?):(?P<start>\d+)-(?P<end>\d+)\s*\((?P<lines>\d+)\s+lines\)"
    r"(?P<mod>\s+\[modified\])?\s*$"
)
_TIDY_OK_RE = re.compile(
    r"clang-tidy:\s*OK\s*\((\d+)\s+files,\s*(\d+)\s+checked,\s*(\d+)\s+cached,\s*(\d+)\s+jobs,\s*([0-9.]+)s\)"
)
_TIDY_FAIL_RE = re.compile(
    r"clang-tidy failed on\s+(\d+)/(\d+)\s+file\(s\)\s*\((\d+)\s+checked,\s*(\d+)\s+cached\)\s+in\s+([0-9.]+)s:"
)
_TIDY_FILE_HDR_RE = re.compile(r"^---\s+(.+?)\s+\(exit\s+(-?\d+)\)\s+---$")
_TEST_SUMMARY_RE = re.compile(r"Summary:\s+passed=(\d+),\s+failed=(\d+),\s+filtered_out=(\d+)")


def find_git_toplevel(start: Path) -> Path | None:
    """Return the enclosing git worktree/repository root for start, if any."""
    try:
        resolved = start.resolve()
    except OSError:
        resolved = start
    cur = resolved if resolved.is_dir() else resolved.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand
    if cur.is_dir():
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(cur),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    return None


def resolve_workspace_root(workspace_arg: str | Path | None = None) -> Path:
    """Dynamically resolve workspace root: explicit arg -> env -> cwd git root -> script repo."""
    if workspace_arg is not None:
        raw = str(workspace_arg).strip()
        if raw:
            p = Path(raw).expanduser()
            return p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()

    env_ws = os.environ.get("PBRT_WORKSPACE_ROOT", "").strip()
    if env_ws:
        return Path(env_ws).expanduser().resolve()

    git_root = find_git_toplevel(Path.cwd())
    if git_root is not None:
        return git_root

    return DEFAULT_REPO_ROOT


WORKSPACE_ROOT = resolve_workspace_root()


def find_cli_binary(name: str) -> str | None:
    hit = shutil.which(name)
    if hit:
        return hit
    exe_name = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
    for cand_dir in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        cand = cand_dir / exe_name
        if cand.is_file():
            return str(cand)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        link_cand = Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name
        if link_cand.exists():
            return str(link_cand)
        pkgs_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkgs_dir.exists():
            for p in pkgs_dir.rglob(exe_name):
                return str(p)
    return None


def resolve_ws_path(rel_or_abs: str, ws: Path | None = None) -> Path:
    base = ws if ws is not None else resolve_workspace_root()
    p = Path(rel_or_abs)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def _rel_str(p: Path, ws: Path | None = None) -> str:
    base = (ws if ws is not None else resolve_workspace_root()).resolve()
    try:
        return p.resolve().relative_to(base).as_posix()
    except ValueError:
        return str(p)


def _resolve_script(ws: Path, rel_path: str, fallback: Path | None = None) -> Path:
    cand = ws / rel_path
    if cand.is_file():
        return cand
    if fallback is not None and fallback.is_file():
        return fallback
    return cand


def _exe_name(stem: str) -> str:
    return f"{stem}.exe" if os.name == "nt" else stem


def tool_code_search(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    query = str(args["query"])
    target = resolve_ws_path(str(args.get("path", ".")), ws)
    glob_pat = args.get("glob")
    case_sensitive = bool(args.get("case_sensitive", False))
    fixed_strings = bool(args.get("fixed_strings", False))
    context = max(0, int(args.get("context", 0)))
    max_results = max(1, min(500, int(args.get("max_results", 100))))

    rg = find_cli_binary("rg")
    if rg:
        cmd = [rg, "--no-heading", "--line-number", "--color", "never"]
        if not case_sensitive:
            cmd.append("--ignore-case")
        if fixed_strings:
            cmd.append("--fixed-strings")
        if context > 0:
            cmd.extend(["-C", str(context)])
        if glob_pat:
            cmd.extend(["--glob", str(glob_pat)])
        cmd.extend(["--", query, str(target)])
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, check=False)
        lines = [l for l in proc.stdout.splitlines() if l.strip()]
        truncated = len(lines) > max_results
        return {
            "engine": "rg",
            "workspace": str(ws),
            "query": query,
            "total_lines": len(lines),
            "truncated": truncated,
            "results": lines[:max_results],
        }

    # Pure-Python fallback
    flags = 0 if case_sensitive else re.IGNORECASE
    rx = re.compile(re.escape(query) if fixed_strings else query, flags)
    matches: list[str] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in sorted(files):
            fp = Path(root) / fname
            if glob_pat and not fp.match(str(glob_pat)):
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for ln, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    matches.append(f"{_rel_str(fp, ws)}:{ln}:{line}")
                    if len(matches) >= max_results:
                        return {
                            "engine": "python",
                            "workspace": str(ws),
                            "query": query,
                            "total_lines": len(matches),
                            "truncated": True,
                            "results": matches,
                        }
    return {
        "engine": "python",
        "workspace": str(ws),
        "query": query,
        "total_lines": len(matches),
        "truncated": False,
        "results": matches,
    }


def tool_find_files(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    pattern = args.get("pattern")
    target = resolve_ws_path(str(args.get("path", ".")), ws)
    extension = args.get("extension")
    max_results = max(1, min(1000, int(args.get("max_results", 200))))

    fd = find_cli_binary("fd")
    if fd:
        cmd = [fd, "--color", "never", "--type", "f"]
        if extension:
            cmd.extend(["--extension", str(extension).lstrip(".")])
        cmd.append(str(pattern) if pattern else ".")
        cmd.append(str(target))
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, check=False)
        files = [_rel_str(Path(l.strip()), ws) for l in proc.stdout.splitlines() if l.strip()]
        return {
            "engine": "fd",
            "workspace": str(ws),
            "count": min(len(files), max_results),
            "total_found": len(files),
            "truncated": len(files) > max_results,
            "files": files[:max_results],
        }

    # Pure-Python fallback
    rx = re.compile(str(pattern), re.IGNORECASE) if pattern else None
    ext_norm = ("." + str(extension).lstrip(".").lower()) if extension else None
    found: list[str] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS]
        for fname in sorted(files):
            fp = Path(root) / fname
            if ext_norm and fp.suffix.lower() != ext_norm:
                continue
            rel = _rel_str(fp, ws)
            if rx and not rx.search(rel):
                continue
            found.append(rel)
            if len(found) >= max_results:
                return {
                    "engine": "python",
                    "workspace": str(ws),
                    "count": len(found),
                    "total_found": len(found),
                    "truncated": True,
                    "files": found,
                }
    return {
        "engine": "python",
        "workspace": str(ws),
        "count": len(found),
        "total_found": len(found),
        "truncated": False,
        "files": found,
    }


def tool_symbol_lookup(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    symbol = str(args["symbol"]).strip()
    kind = str(args.get("kind", "all")).lower()
    max_results = max(1, min(200, int(args.get("max_results", 60))))

    def_patterns = [
        re.compile(rf"\b(struct|class|enum(\s+class)?|using)\s+{re.escape(symbol)}\b"),
        re.compile(
            rf"(__global__|__device__|__host__|inline|static|virtual|constexpr)?.*\b{re.escape(symbol)}\s*\([^;]*\)\s*(const|noexcept)?\s*(\{{|$)"
        ),
        re.compile(rf"#define\s+{re.escape(symbol)}\b"),
    ]
    word_rx = re.compile(rf"\b{re.escape(symbol)}\b")

    rg = find_cli_binary("rg")
    raw_hits: list[tuple[str, int, str]] = []
    search_roots = [str(ws / d) for d in ("src", "tests") if (ws / d).exists()]
    if rg and search_roots:
        cmd = [
            rg,
            "--no-heading",
            "--line-number",
            "--with-filename",
            "--color",
            "never",
            "-w",
            "--",
            symbol,
            *search_roots,
        ]
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, check=False)
        hit_rx = re.compile(r"^([A-Za-z]:[^:]+|[^:]+):(\d+):(.*)$")
        for line in proc.stdout.splitlines():
            m = hit_rx.match(line)
            if m:
                raw_hits.append((_rel_str(Path(m.group(1)), ws), int(m.group(2)), m.group(3).rstrip()))
    else:
        for sub in ("src", "tests"):
            base = ws / sub
            if not base.exists():
                continue
            for root, _, files in os.walk(base):
                for fname in sorted(files):
                    fp = Path(root) / fname
                    if fp.suffix.lower() not in {".h", ".hpp", ".cpp", ".cu", ".cuh"}:
                        continue
                    try:
                        text = fp.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    for ln, line in enumerate(text.splitlines(), start=1):
                        if word_rx.search(line):
                            raw_hits.append((_rel_str(fp, ws), ln, line.rstrip()))

    defs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for fpath, ln, code in raw_hits:
        stripped = code.strip()
        is_comment = stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*")
        is_def = (not is_comment) and any(p.search(stripped) for p in def_patterns)
        entry = {"file": fpath, "line": ln, "text": stripped[:200]}
        if is_def:
            defs.append(entry)
        else:
            refs.append(entry)

    out: dict[str, Any] = {"workspace": str(ws), "symbol": symbol}
    if kind in ("all", "definition", "definitions"):
        out["definitions"] = defs[:max_results]
        out["definition_count"] = len(defs)
    if kind in ("all", "reference", "references"):
        out["references"] = refs[:max_results]
        out["reference_count"] = len(refs)
    return out


def _evaluate_test_run(
    proc: subprocess.CompletedProcess[str],
    test_filter: str | None,
) -> tuple[bool, bool, dict[str, int] | None]:
    """Return (passed_ok, full_suite_passed, parsed_summary) for a test binary execution."""
    summary: dict[str, int] | None = None
    m = _TEST_SUMMARY_RE.search(proc.stdout or "")
    if m:
        summary = {
            "passed": int(m.group(1)),
            "failed": int(m.group(2)),
            "filtered_out": int(m.group(3)),
        }
    if not test_filter:
        ok = proc.returncode == 0
        return ok, ok, summary
    if proc.returncode == 0:
        return True, True, summary
    if proc.returncode == 2 and summary is not None and summary["passed"] > 0 and summary["failed"] == 0:
        return True, False, summary
    return False, False, summary


def tool_build_and_test(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    clean_log = bool(args.get("clean_log", False))
    target = str(args.get("target") or "all")
    if target not in {"all", "test_host", "test_core", "momonga"}:
        raise ValueError(f"Unsupported build_and_test target: {target}")
    raw_filter = args.get("test_filter")
    test_filter = str(raw_filter).strip() if raw_filter is not None else ""
    test_filter_opt: str | None = test_filter or None
    skip_tests = bool(args.get("skip_tests", False))

    build_log = ws / "build" / "build.log"
    if clean_log and build_log.exists():
        build_log.unlink()

    log_rel = "build\\build.log" if os.name == "nt" else "build/build.log"
    cmake_build = "cmake --build build" if target == "all" else f"cmake --build build --target {target}"
    build_cmd = _toolchain.msvc_shell_command(ws, f"{cmake_build} > {log_rel} 2>&1")
    build_rc, b_stdout, b_stderr, watchdog_err = _toolchain.run_build_with_ptxas_watchdog(build_cmd, ws)
    log_text = (
        build_log.read_text(encoding="utf-8", errors="replace") if build_log.exists() else (b_stdout + b_stderr)
    )
    err_lines = [l for l in log_text.splitlines() if "error" in l.lower() or "fatal" in l.lower()]
    if watchdog_err:
        err_lines.insert(0, watchdog_err)
    if build_rc != 0 and not err_lines:
        err_lines = [l for l in (b_stderr + "\n" + b_stdout).splitlines() if l.strip()]
    warn_lines = [l for l in log_text.splitlines() if "warning" in l.lower()]

    res: dict[str, Any] = {
        "workspace": str(ws),
        "target": target,
        "skip_tests": skip_tests,
        "build_ok": build_rc == 0,
        "build_exit_code": build_rc,
        "error_count": len(err_lines),
        "warning_count": len(warn_lines),
        "errors": err_lines[:30],
    }
    if test_filter_opt:
        res["test_filter"] = test_filter_opt

    gpu_profiler = _resolve_script(ws, "scripts/tools/gpu_profiler.py", GPU_PROFILER)
    if build_rc == 0 and gpu_profiler.exists():
        p_prof = subprocess.run(
            [PYTHON_EXE, str(gpu_profiler), "ptxas", "--log", str(build_log), "--json"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=False,
        )
        if p_prof.returncode == 0:
            try:
                pj = json.loads(p_prof.stdout)
                res["ptxas_summary"] = {
                    "source": pj.get("source"),
                    "kernel_count": pj.get("kernel_count"),
                    "spill_kernel_count": pj.get("spill_kernel_count"),
                    "max_registers": pj.get("max_registers"),
                }
            except json.JSONDecodeError:
                pass

    if build_rc == 0:
        lint_script = _resolve_script(ws, "scripts/check_gpu_rules.py", _SCRIPTS_DIR / "check_gpu_rules.py")
        if lint_script.exists():
            lint_cmd = [
                PYTHON_EXE,
                str(lint_script),
                "--root",
                str(ws),
                "--check-ptxas",
                str(build_log),
                "--check-warnings",
                str(build_log),
            ]
            momonga_exe = _toolchain.default_momonga_exe(ws)
            test_core_exe = ws / "build" / _exe_name("test_core")
            if target == "all":
                lint_cmd.extend(["--require-ptxas", "--ptxas-exe", str(momonga_exe)])
                if test_core_exe.exists():
                    lint_cmd.extend(["--ptxas-exe", str(test_core_exe)])
            else:
                ptx_exes: list[Path] = []
                if target == "momonga" or momonga_exe.exists():
                    ptx_exes.append(momonga_exe)
                if target == "test_core" or test_core_exe.exists():
                    ptx_exes.append(test_core_exe)
                if ptx_exes:
                    lint_cmd.append("--require-ptxas")
                    for exe in ptx_exes:
                        lint_cmd.extend(["--ptxas-exe", str(exe)])
            lp = subprocess.run(
                lint_cmd,
                cwd=str(ws),
                capture_output=True,
                text=True,
                check=False,
            )
            res["gpu_lint_ok"] = lp.returncode == 0
            if lp.returncode != 0:
                res["gpu_lint_output"] = (lp.stdout + "\n" + lp.stderr).strip()[:1200]

        audit_script = _resolve_script(ws, "scripts/audit_test_signal.py", _SCRIPTS_DIR / "audit_test_signal.py")
        if audit_script.exists():
            ap = subprocess.run(
                [PYTHON_EXE, str(audit_script), "--root", str(ws), "--fail-on-hazards"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                check=False,
            )
            res["test_signal_ok"] = ap.returncode == 0
            if ap.returncode != 0:
                res["test_signal_output"] = (ap.stdout + "\n" + ap.stderr).strip()[:1200]

        if skip_tests or target == "momonga":
            res["tests_skipped"] = True
            if target == "momonga" and not skip_tests:
                res["tests_note"] = "target='momonga' builds renderer only; pass target='all'/'test_host'/'test_core' to run tests."
            return res

        run_host = target in ("all", "test_host")
        run_core = target in ("all", "test_core")
        filter_args = ["--filter", test_filter_opt] if test_filter_opt else []

        host_exe = ws / "build" / _exe_name("test_host")
        core_exe = ws / "build" / _exe_name("test_core")
        host_ok = True
        core_ok = True
        full_suite_passed = True

        if run_host:
            host_ok = False
            if host_exe.exists():
                hp = subprocess.run(
                    [str(host_exe), *filter_args],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                host_ok, host_full, host_summary = _evaluate_test_run(hp, test_filter_opt)
                full_suite_passed = full_suite_passed and host_full
                res["host_tests_ok"] = host_ok
                res["host_exit_code"] = hp.returncode
                if host_summary is not None:
                    res["host_summary"] = host_summary
                res["host_test_tail"] = hp.stdout.splitlines()[-10:]
            else:
                full_suite_passed = False
                res["host_tests_ok"] = False
                res["host_test_error"] = f"build/{host_exe.name} not found"

        if run_core:
            core_ok = False
            if core_exe.exists():
                tp = subprocess.run(
                    [str(core_exe), *filter_args],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                core_ok, core_full, core_summary = _evaluate_test_run(tp, test_filter_opt)
                full_suite_passed = full_suite_passed and core_full
                res["gpu_tests_ok"] = core_ok
                res["gpu_exit_code"] = tp.returncode
                if core_summary is not None:
                    res["gpu_summary"] = core_summary
                res["test_tail"] = tp.stdout.splitlines()[-25:]
            else:
                full_suite_passed = False
                res["gpu_tests_ok"] = False
                res["test_error"] = f"build/{core_exe.name} not found"

        if test_filter_opt:
            res["filtered"] = True
            res["full_suite_passed"] = full_suite_passed
        res["tests_ok"] = host_ok and core_ok

    return res


def tool_git_summary(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    file_arg = args.get("file")
    log_count = max(1, min(30, int(args.get("log_count", 5))))

    def _git(cmd_args: list[str]) -> str:
        p = subprocess.run(["git", *cmd_args], cwd=str(ws), capture_output=True, text=True, check=False)
        return p.stdout.strip()

    res: dict[str, Any] = {
        "workspace": str(ws),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "status_short": _git(["status", "--short"]).splitlines(),
        "diff_stat": _git(["diff", "--stat"]).splitlines(),
        "recent_commits": _git(["log", f"-n{log_count}", "--oneline"]).splitlines(),
    }
    if file_arg:
        diff_lines = _git(["diff", "--", str(file_arg)]).splitlines()
        res["file_diff"] = diff_lines[:250]
        res["file_diff_truncated"] = len(diff_lines) > 250
    return res


def _run_json_script(script: Path, cli_args: list[str], ws: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [PYTHON_EXE, str(script), *cli_args],
        cwd=str(ws),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    if out:
        try:
            data = json.loads(out)
            if proc.returncode != 0 and isinstance(data, dict) and "error" not in data:
                data["exit_code"] = proc.returncode
            return data
        except json.JSONDecodeError:
            pass
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or f"Script exited {proc.returncode}").strip())
    return {"output": out}


def tool_inspect_render(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    inspector = _resolve_script(ws, "scripts/tools/render_inspector.py", RENDER_INSPECTOR)
    mode = str(args.get("mode", "stats"))
    img_path = str(resolve_ws_path(str(args["image_path"]), ws))
    if mode == "stats":
        layer = str(args.get("layer", "beauty"))
        return _run_json_script(inspector, ["stats", img_path, "--layer", layer, "--json"], ws)
    if mode == "aov-sheet":
        out_path = str(resolve_ws_path(str(args.get("out_path") or "build/aov_sheet.png"), ws))
        return _run_json_script(inspector, ["aov-sheet", img_path, "--out", out_path, "--json"], ws)
    if mode == "crop":
        out_path = str(resolve_ws_path(str(args.get("out_path") or "build/crop.png"), ws))
        cli = [
            "crop",
            img_path,
            "--x",
            str(int(args.get("x", 0))),
            "--y",
            str(int(args.get("y", 0))),
            "--w",
            str(int(args.get("w", 128))),
            "--h",
            str(int(args.get("h", 128))),
            "--scale",
            str(int(args.get("scale", 4))),
            "--out",
            out_path,
            "--json",
        ]
        return _run_json_script(inspector, cli, ws)
    raise ValueError(f"Unsupported inspect_render mode: {mode}")


def tool_diff_renders(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    inspector = _resolve_script(ws, "scripts/tools/render_inspector.py", RENDER_INSPECTOR)
    ref_p = str(resolve_ws_path(str(args["ref_path"]), ws))
    test_p = str(resolve_ws_path(str(args["test_path"]), ws))
    gain = str(float(args.get("gain", 4.0)))
    cli = ["diff", ref_p, test_p, "--gain", gain, "--json"]
    if args.get("out_path"):
        cli.extend(["--out", str(resolve_ws_path(str(args["out_path"]), ws))])
    return _run_json_script(inspector, cli, ws)


def tool_check_pbrt_scene(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    inspector = _resolve_script(ws, "scripts/tools/render_inspector.py", RENDER_INSPECTOR)
    scene_p = str(resolve_ws_path(str(args["scene_path"]), ws))
    return _run_json_script(inspector, ["check-pbrt", scene_p, "--json"], ws)


def tool_profile_gpu(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    profiler = _resolve_script(ws, "scripts/tools/gpu_profiler.py", GPU_PROFILER)
    mode = str(args.get("mode", "ptxas"))
    scene = str(args.get("scene", "cornell"))
    width = str(int(args.get("width", 800)))
    height = str(int(args.get("height", 600)))
    spp = str(int(args.get("spp", 64)))
    kernel_regex = args.get("kernel_regex")
    baseline_path = args.get("baseline_path")

    cli = [mode]
    if mode == "ptxas":
        if baseline_path:
            bp = resolve_ws_path(str(baseline_path), ws)
            if bp.exists():
                cli.extend(["--compare", str(bp)])
            else:
                cli.extend(["--save-baseline", str(bp)])
    elif mode == "bench":
        cli.extend(["--scene", scene, "--width", width, "--height", height, "--spp", spp])
        if baseline_path:
            bp = resolve_ws_path(str(baseline_path), ws)
            if bp.exists():
                cli.extend(["--compare", str(bp)])
            else:
                cli.extend(["--save-baseline", str(bp)])
    elif mode == "ncu":
        cli.extend(["--scene", scene, "--width", width, "--height", height, "--spp", spp])
        if kernel_regex:
            cli.extend(["--kernel", str(kernel_regex)])
    elif mode == "nsys":
        cli.extend(["--scene", scene, "--width", width, "--height", height, "--spp", spp])
    else:
        raise ValueError(f"Unsupported profile_gpu mode: {mode}")

    cli.append("--json")
    return _run_json_script(profiler, cli, ws)


def tool_run_ast_grep(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    ast_grep = find_cli_binary("ast-grep")
    if not ast_grep:
        raise RuntimeError("ast-grep executable not found (checked PATH, ~/.local/bin, and WinGet)")
    if not (ws / "sgconfig.yml").is_file():
        raise RuntimeError(f"sgconfig.yml not found in workspace: {ws}")

    max_results = max(1, min(1000, int(args.get("max_results", 200))))
    rule_filter = args.get("rule_filter")

    paths_arg = args.get("paths")
    path_arg = args.get("path")
    target_paths: list[Path] = []
    if isinstance(paths_arg, list) and paths_arg:
        target_paths = [resolve_ws_path(str(p), ws) for p in paths_arg if str(p).strip()]
    elif path_arg is not None and str(path_arg).strip():
        target_paths = [resolve_ws_path(str(path_arg), ws)]
    else:
        target_paths = [ws / d for d in ("src", "tests") if (ws / d).exists()]

    target_args = [_rel_str(p, ws) for p in target_paths]
    if not target_args:
        return {
            "ok": True,
            "exit_code": 0,
            "workspace": str(ws),
            "targets": [],
            "match_count": 0,
            "truncated": False,
            "matches": [],
            "stderr": "",
        }

    cmd = [ast_grep, "scan", "--report-style", "short", "--color", "never"]
    if rule_filter:
        cmd.extend(["--filter", str(rule_filter)])
    cmd.extend(target_args)

    proc = subprocess.run(
        cmd,
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    matches: list[dict[str, Any]] = []
    unparsed: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _AST_GREP_SHORT_RE.match(line)
        if m:
            norm_file = _rel_str(resolve_ws_path(m.group("file"), ws), ws)
            matches.append(
                {
                    "file": norm_file,
                    "line": int(m.group("line")),
                    "column": int(m.group("col")),
                    "severity": m.group("severity"),
                    "rule_id": m.group("rule"),
                    "message": m.group("message").strip(),
                    "raw": line,
                }
            )
        else:
            unparsed.append(line)

    res: dict[str, Any] = {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "workspace": str(ws),
        "targets": target_args,
        "match_count": len(matches),
        "truncated": len(matches) > max_results,
        "matches": matches[:max_results],
        "stderr": proc.stderr.strip(),
    }
    if unparsed:
        res["unparsed_lines"] = unparsed[:50]
    return res


def tool_check_duplication(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    script = _resolve_script(ws, "scripts/check_duplication.py", _SCRIPTS_DIR / "check_duplication.py")
    if not script.is_file():
        raise RuntimeError(f"check_duplication.py not found: {script}")

    base_ref = args.get("base_ref")
    min_lines = args.get("min_lines")
    scan_all = bool(args.get("scan_all", False))

    cmd = [PYTHON_EXE, str(script), "--root", str(ws), "--fail-on-clones"]
    if base_ref is not None and str(base_ref).strip():
        cmd.extend(["--diff-base", str(base_ref).strip()])
    if min_lines is not None:
        cmd.extend(["--min-lines", str(max(1, int(min_lines)))])
    if scan_all:
        cmd.append("--all")

    proc = subprocess.run(
        cmd,
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    clusters: list[dict[str, Any]] = []
    current_cluster: dict[str, Any] | None = None
    summary_line = ""
    for raw_line in proc.stdout.splitlines():
        if not summary_line and raw_line.strip():
            summary_line = raw_line.strip()
        m_cl = _DUP_CLUSTER_RE.match(raw_line)
        if m_cl:
            current_cluster = {
                "index": int(m_cl.group(1)),
                "effective_lines": int(m_cl.group(2)),
                "spans": [],
            }
            clusters.append(current_cluster)
            continue
        if current_cluster is not None:
            m_sp = _DUP_SPAN_RE.match(raw_line)
            if m_sp:
                current_cluster["spans"].append(
                    {
                        "file": m_sp.group("file").replace("\\", "/"),
                        "start": int(m_sp.group("start")),
                        "end": int(m_sp.group("end")),
                        "lines": int(m_sp.group("lines")),
                        "modified": bool(m_sp.group("mod")),
                    }
                )

    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "workspace": str(ws),
        "base_ref": str(base_ref).strip() if base_ref is not None and str(base_ref).strip() else None,
        "clone_cluster_count": len(clusters),
        "clusters": clusters,
        "summary": summary_line or proc.stderr.strip(),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def tool_run_clang_tidy(args: dict[str, Any]) -> dict[str, Any]:
    ws = resolve_workspace_root(args.get("workspace"))
    script = _resolve_script(ws, "scripts/run_clang_tidy.py", _SCRIPTS_DIR / "run_clang_tidy.py")
    if not script.is_file():
        raise RuntimeError(f"run_clang_tidy.py not found: {script}")

    cmd = [PYTHON_EXE, str(script), "--root", str(ws)]
    if args.get("jobs") is not None:
        cmd.extend(["--jobs", str(max(1, int(args["jobs"])))])
    if bool(args.get("no_cache", False)):
        cmd.append("--no-cache")
    if bool(args.get("no_tests", False)):
        cmd.append("--no-tests")

    files_arg = args.get("files")
    files_list: list[str] = []
    if isinstance(files_arg, str) and files_arg.strip():
        files_list = [files_arg.strip()]
    elif isinstance(files_arg, list):
        files_list = [str(f).strip() for f in files_arg if str(f).strip()]
    if files_list:
        cmd.append("--files")
        cmd.extend(files_list)

    proc = subprocess.run(
        cmd,
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    stdout_txt = proc.stdout.strip()
    stderr_txt = proc.stderr.strip()
    res: dict[str, Any] = {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "workspace": str(ws),
        "files_filter": files_list or None,
        "summary": "",
        "failed_count": 0,
        "failed_files": [],
        "stdout": stdout_txt,
        "stderr": stderr_txt,
    }

    m_ok = _TIDY_OK_RE.search(stdout_txt)
    if m_ok:
        res["summary"] = m_ok.group(0)
        res["files_total"] = int(m_ok.group(1))
        res["files_checked"] = int(m_ok.group(2))
        res["files_cached"] = int(m_ok.group(3))
        res["jobs"] = int(m_ok.group(4))
        res["elapsed_s"] = float(m_ok.group(5))
    else:
        m_fail = _TIDY_FAIL_RE.search(stderr_txt)
        if m_fail:
            res["summary"] = m_fail.group(0).rstrip(":")
            res["failed_count"] = int(m_fail.group(1))
            res["files_total"] = int(m_fail.group(2))
            res["files_checked"] = int(m_fail.group(3))
            res["files_cached"] = int(m_fail.group(4))
            res["elapsed_s"] = float(m_fail.group(5))
        else:
            res["summary"] = (stderr_txt.splitlines()[0] if stderr_txt else (stdout_txt.splitlines()[0] if stdout_txt else ""))

    failed_files: list[dict[str, Any]] = []
    cur_entry: dict[str, Any] | None = None
    cur_lines: list[str] = []
    for line in stderr_txt.splitlines():
        m_hdr = _TIDY_FILE_HDR_RE.match(line.strip())
        if m_hdr:
            if cur_entry is not None:
                cur_entry["output"] = "\n".join(cur_lines).strip()
                failed_files.append(cur_entry)
            cur_entry = {
                "file": m_hdr.group(1).replace("\\", "/"),
                "exit_code": int(m_hdr.group(2)),
                "output": "",
            }
            cur_lines = []
        elif cur_entry is not None:
            cur_lines.append(line)
    if cur_entry is not None:
        cur_entry["output"] = "\n".join(cur_lines).strip()
        failed_files.append(cur_entry)
    res["failed_files"] = failed_files
    if failed_files and res["failed_count"] == 0:
        res["failed_count"] = len(failed_files)
    return res


TOOLS: list[dict[str, Any]] = [
    {
        "name": "code_search",
        "description": "Fast regex/literal code search across the repository powered by ripgrep (with Python fallback).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Regex or literal search pattern."},
                "path": {"type": "string", "default": ".", "description": "Relative or absolute directory/file to search."},
                "glob": {"type": "string", "description": "Optional glob filter, e.g. '*.cu' or '*.hpp'."},
                "case_sensitive": {"type": "boolean", "default": False},
                "fixed_strings": {"type": "boolean", "default": False},
                "context": {"type": "integer", "default": 0},
                "max_results": {"type": "integer", "default": 100},
                "workspace": _WORKSPACE_PROP,
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_files",
        "description": "Fast file finder across the repository powered by fd (with Python fallback).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Optional filename/path pattern."},
                "path": {"type": "string", "default": "."},
                "extension": {"type": "string", "description": "Optional file extension without dot, e.g. 'cu' or 'cpp'."},
                "max_results": {"type": "integer", "default": 200},
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "symbol_lookup",
        "description": "Find C++/CUDA symbol definitions and references across src/ and tests/.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "C++ or CUDA identifier name."},
                "kind": {"type": "string", "enum": ["all", "definition", "reference"], "default": "all"},
                "max_results": {"type": "integer", "default": 60},
                "workspace": _WORKSPACE_PROP,
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "build_and_test",
        "description": (
            "Build Momonga with MSVC + CUDA 13.5 and run GPU/ptxas lint, test-signal hazard audit, "
            "and test suites. Supports optional target selection, test filtering (--filter), skip_tests, and workspace override."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clean_log": {"type": "boolean", "default": False},
                "target": {
                    "type": "string",
                    "enum": ["all", "test_host", "test_core", "momonga"],
                    "default": "all",
                    "description": "CMake build target (default: 'all').",
                },
                "test_filter": {
                    "type": "string",
                    "description": "Optional substring filter passed as --filter to test_host/test_core.",
                },
                "skip_tests": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, skip running test binaries after build and lint.",
                },
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "git_summary",
        "description": "Return current git branch, short status, diff stat, recent commits, and optional file diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "description": "Optional file path for per-file git diff."},
                "log_count": {"type": "integer", "default": 5},
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "inspect_render",
        "description": "Analyze HDR .exr or LDR .png renders: luminance/NaN/firefly stats, 4x2 multilayer EXR AOV contact sheets, or nearest-neighbor zoomed crops.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to .exr or .png image."},
                "mode": {"type": "string", "enum": ["stats", "aov-sheet", "crop"], "default": "stats"},
                "out_path": {"type": "string", "description": "Output PNG path for aov-sheet or crop."},
                "layer": {"type": "string", "default": "beauty", "description": "EXR layer for stats."},
                "x": {"type": "integer", "default": 0},
                "y": {"type": "integer", "default": 0},
                "w": {"type": "integer", "default": 128},
                "h": {"type": "integer", "default": 128},
                "scale": {"type": "integer", "default": 4},
                "workspace": _WORKSPACE_PROP,
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "diff_renders",
        "description": "Compare two renders with RMSE, MAE, PSNR, 8x8 SSIM, worst 32x32 tile, and optional amplified false-color diff PNG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref_path": {"type": "string"},
                "test_path": {"type": "string"},
                "out_path": {"type": "string"},
                "gain": {"type": "number", "default": 4.0},
                "workspace": _WORKSPACE_PROP,
            },
            "required": ["ref_path", "test_path"],
        },
    },
    {
        "name": "check_pbrt_scene",
        "description": "Validate .pbrt LookAt framing, world AABB, and AreaLightSource triangle winding/normals before rendering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene_path": {"type": "string"},
                "workspace": _WORKSPACE_PROP,
            },
            "required": ["scene_path"],
        },
    },
    {
        "name": "profile_gpu",
        "description": "Inspect CUDA kernel registers, spills, and sm_86 occupancy (ptxas), run headless throughput benchmarks (bench), or invoke Nsight (ncu/nsys).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["ptxas", "bench", "ncu", "nsys"], "default": "ptxas"},
                "scene": {"type": "string", "default": "cornell"},
                "width": {"type": "integer", "default": 800},
                "height": {"type": "integer", "default": 600},
                "spp": {"type": "integer", "default": 64},
                "kernel_regex": {"type": "string"},
                "baseline_path": {"type": "string"},
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "run_ast_grep",
        "description": "Run ast-grep scan --report-style short against workspace rules (sgconfig.yml) and return structured JSON matches and exit code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional target file or directory to scan (defaults to 'src' and 'tests').",
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of target files or directories to scan (overrides 'path').",
                },
                "rule_filter": {
                    "type": "string",
                    "description": "Optional regex passed to ast-grep --filter to run matching rule IDs.",
                },
                "max_results": {"type": "integer", "default": 200},
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "check_duplication",
        "description": "Run diff-scoped C++/CUDA duplication check (scripts/check_duplication.py --fail-on-clones) and return structured JSON clone clusters and summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_ref": {
                    "type": "string",
                    "description": "Optional git diff base spec passed to --diff-base (default: working tree vs HEAD, else HEAD~1..HEAD).",
                },
                "min_lines": {
                    "type": "integer",
                    "default": 12,
                    "description": "Minimum line span per duplicate occurrence.",
                },
                "scan_all": {
                    "type": "boolean",
                    "default": False,
                    "description": "Scan all src/ and tests/ files instead of diff-scoped mode.",
                },
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
    {
        "name": "run_clang_tidy",
        "description": "Run parallel cached clang-tidy (scripts/run_clang_tidy.py) with WarningsAsErrors and return structured JSON summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of C++ files to analyze (passed to --files).",
                },
                "jobs": {"type": "integer", "description": "Optional parallel worker count."},
                "no_cache": {"type": "boolean", "default": False, "description": "Ignore and rebuild the tidy cache."},
                "no_tests": {"type": "boolean", "default": False, "description": "Skip tests/**/*.cpp when running full check."},
                "workspace": _WORKSPACE_PROP,
            },
        },
    },
]

TOOL_HANDLERS = {
    "code_search": tool_code_search,
    "find_files": tool_find_files,
    "symbol_lookup": tool_symbol_lookup,
    "build_and_test": tool_build_and_test,
    "git_summary": tool_git_summary,
    "inspect_render": tool_inspect_render,
    "diff_renders": tool_diff_renders,
    "check_pbrt_scene": tool_check_pbrt_scene,
    "profile_gpu": tool_profile_gpu,
    "run_ast_grep": tool_run_ast_grep,
    "check_duplication": tool_check_duplication,
    "run_clang_tidy": tool_run_clang_tidy,
}


def send_response(msg: dict[str, Any]) -> None:
    line = json.dumps(msg, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        proto = params.get("protocolVersion") or "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "pbrt-dev-tools-mcp", "version": "1.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name", "")
        targs = params.get("arguments") or {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}],
                    "isError": True,
                },
            }
        try:
            payload = handler(targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"[pbrt-mcp] invalid JSON: {exc}\n")
            continue
        resp = handle_request(req)
        if resp is not None:
            send_response(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
