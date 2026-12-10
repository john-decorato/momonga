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


WORKSPACE_ROOT = Path(
    os.environ.get("PBRT_WORKSPACE_ROOT") or Path(__file__).resolve().parents[2]
).resolve()
TOOLS_DIR = Path(__file__).resolve().parent
RENDER_INSPECTOR = TOOLS_DIR / "render_inspector.py"
GPU_PROFILER = TOOLS_DIR / "gpu_profiler.py"
PYTHON_EXE = sys.executable

VCVARS64 = r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"
NINJA_DIR = r"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"

SKIP_DIRS = {".git", "build", "build-relwithdebinfo", "third_party", "out", "__pycache__"}


def find_cli_binary(name: str) -> str | None:
    hit = shutil.which(name)
    if hit:
        return hit
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        link_cand = Path(local_app) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if link_cand.exists():
            return str(link_cand)
        pkgs_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkgs_dir.exists():
            for p in pkgs_dir.rglob(f"{name}.exe"):
                return str(p)
    return None


def resolve_ws_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (WORKSPACE_ROOT / p).resolve()


def _rel_str(p: Path) -> str:
    try:
        return p.resolve().relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return str(p)


def tool_code_search(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args["query"])
    target = resolve_ws_path(str(args.get("path", ".")))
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
        proc = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
        lines = [l for l in proc.stdout.splitlines() if l.strip()]
        truncated = len(lines) > max_results
        return {
            "engine": "rg",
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
                    matches.append(f"{_rel_str(fp)}:{ln}:{line}")
                    if len(matches) >= max_results:
                        return {
                            "engine": "python",
                            "query": query,
                            "total_lines": len(matches),
                            "truncated": True,
                            "results": matches,
                        }
    return {
        "engine": "python",
        "query": query,
        "total_lines": len(matches),
        "truncated": False,
        "results": matches,
    }


def tool_find_files(args: dict[str, Any]) -> dict[str, Any]:
    pattern = args.get("pattern")
    target = resolve_ws_path(str(args.get("path", ".")))
    extension = args.get("extension")
    max_results = max(1, min(1000, int(args.get("max_results", 200))))

    fd = find_cli_binary("fd")
    if fd:
        cmd = [fd, "--color", "never", "--type", "f"]
        if extension:
            cmd.extend(["--extension", str(extension).lstrip(".")])
        cmd.append(str(pattern) if pattern else ".")
        cmd.append(str(target))
        proc = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
        files = [_rel_str(Path(l.strip())) for l in proc.stdout.splitlines() if l.strip()]
        return {
            "engine": "fd",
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
            rel = _rel_str(fp)
            if rx and not rx.search(rel):
                continue
            found.append(rel)
            if len(found) >= max_results:
                return {
                    "engine": "python",
                    "count": len(found),
                    "total_found": len(found),
                    "truncated": True,
                    "files": found,
                }
    return {
        "engine": "python",
        "count": len(found),
        "total_found": len(found),
        "truncated": False,
        "files": found,
    }


def tool_symbol_lookup(args: dict[str, Any]) -> dict[str, Any]:
    symbol = str(args["symbol"]).strip()
    kind = str(args.get("kind", "all")).lower()
    max_results = max(1, min(200, int(args.get("max_results", 60))))

    def_patterns = [
        re.compile(rf"\b(struct|class|enum(\s+class)?|using)\s+{re.escape(symbol)}\b"),
        re.compile(rf"(__global__|__device__|__host__|inline|static|virtual|constexpr)?.*\b{re.escape(symbol)}\s*\([^;]*\)\s*(const|noexcept)?\s*(\{{|$)"),
        re.compile(rf"#define\s+{re.escape(symbol)}\b"),
    ]
    word_rx = re.compile(rf"\b{re.escape(symbol)}\b")

    rg = find_cli_binary("rg")
    raw_hits: list[tuple[str, int, str]] = []
    search_roots = [str(WORKSPACE_ROOT / d) for d in ("src", "tests") if (WORKSPACE_ROOT / d).exists()]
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
        proc = subprocess.run(cmd, cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
        hit_rx = re.compile(r"^([A-Za-z]:[^:]+|[^:]+):(\d+):(.*)$")
        for line in proc.stdout.splitlines():
            m = hit_rx.match(line)
            if m:
                raw_hits.append((_rel_str(Path(m.group(1))), int(m.group(2)), m.group(3).rstrip()))
    else:
        for sub in ("src", "tests"):
            base = WORKSPACE_ROOT / sub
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
                            raw_hits.append((_rel_str(fp), ln, line.rstrip()))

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

    out: dict[str, Any] = {"symbol": symbol}
    if kind in ("all", "definition", "definitions"):
        out["definitions"] = defs[:max_results]
        out["definition_count"] = len(defs)
    if kind in ("all", "reference", "references"):
        out["references"] = refs[:max_results]
        out["reference_count"] = len(refs)
    return out


def tool_build_and_test(args: dict[str, Any]) -> dict[str, Any]:
    clean_log = bool(args.get("clean_log", False))

    build_log = WORKSPACE_ROOT / "build" / "build.log"
    if clean_log and build_log.exists():
        build_log.unlink()

    build_cmd = (
        f'set "PATH={CUDA_BIN};{NINJA_DIR};%PATH%" && '
        f'call "{VCVARS64}" > nul && '
        f'cd /d "{WORKSPACE_ROOT}" && '
        f'cmake --build build > build\\build.log 2>&1'
    )
    b_proc = subprocess.run(
        build_cmd,
        shell=True,
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    log_text = build_log.read_text(encoding="utf-8", errors="replace") if build_log.exists() else (b_proc.stdout + b_proc.stderr)
    err_lines = [l for l in log_text.splitlines() if "error" in l.lower() or "fatal" in l.lower()]
    if b_proc.returncode != 0 and not err_lines:
        err_lines = [
            l for l in (b_proc.stderr + "\n" + b_proc.stdout).splitlines() if l.strip()
        ]
    warn_lines = [l for l in log_text.splitlines() if "warning" in l.lower()]

    res: dict[str, Any] = {
        "build_ok": b_proc.returncode == 0,
        "build_exit_code": b_proc.returncode,
        "error_count": len(err_lines),
        "warning_count": len(warn_lines),
        "errors": err_lines[:30],
    }

    if b_proc.returncode == 0 and GPU_PROFILER.exists():
        p_prof = subprocess.run(
            [PYTHON_EXE, str(GPU_PROFILER), "ptxas", "--log", str(build_log), "--json"],
            cwd=str(WORKSPACE_ROOT),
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

    if b_proc.returncode == 0:
        lint_script = WORKSPACE_ROOT / "scripts" / "check_gpu_rules.py"
        if lint_script.exists():
            lp = subprocess.run(
                [
                    PYTHON_EXE,
                    str(lint_script),
                    "--root",
                    str(WORKSPACE_ROOT),
                    "--check-ptxas",
                    str(build_log),
                    "--check-warnings",
                    str(build_log),
                    "--require-ptxas",
                    "--ptxas-exe",
                    str(WORKSPACE_ROOT / "build" / "momonga.exe"),
                ],
                cwd=str(WORKSPACE_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            res["gpu_lint_ok"] = lp.returncode == 0
            if lp.returncode != 0:
                res["gpu_lint_output"] = (lp.stdout + "\n" + lp.stderr).strip()[:1200]

        audit_script = WORKSPACE_ROOT / "scripts" / "audit_test_signal.py"
        if audit_script.exists():
            ap = subprocess.run(
                [PYTHON_EXE, str(audit_script), "--root", str(WORKSPACE_ROOT), "--fail-on-hazards"],
                cwd=str(WORKSPACE_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            res["test_signal_ok"] = ap.returncode == 0
            if ap.returncode != 0:
                res["test_signal_output"] = (ap.stdout + "\n" + ap.stderr).strip()[:1200]

        host_exe = WORKSPACE_ROOT / "build" / "test_host.exe"
        core_exe = WORKSPACE_ROOT / "build" / "test_core.exe"
        host_ok = False
        core_ok = False
        if host_exe.exists():
            hp = subprocess.run([str(host_exe)], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
            host_ok = hp.returncode == 0
            res["host_tests_ok"] = host_ok
            res["host_test_tail"] = hp.stdout.splitlines()[-10:]
        else:
            res["host_tests_ok"] = False
            res["host_test_error"] = "build/test_host.exe not found"

        if core_exe.exists():
            tp = subprocess.run([str(core_exe)], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
            core_ok = tp.returncode == 0
            res["gpu_tests_ok"] = core_ok
            res["test_tail"] = tp.stdout.splitlines()[-25:]
        else:
            res["gpu_tests_ok"] = False
            res["test_error"] = "build/test_core.exe not found"

        res["tests_ok"] = host_ok and core_ok

    return res


def tool_git_summary(args: dict[str, Any]) -> dict[str, Any]:
    file_arg = args.get("file")
    log_count = max(1, min(30, int(args.get("log_count", 5))))

    def _git(cmd_args: list[str]) -> str:
        p = subprocess.run(["git", *cmd_args], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False)
        return p.stdout.strip()

    res: dict[str, Any] = {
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


def _run_json_script(script: Path, cli_args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [PYTHON_EXE, str(script), *cli_args],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    if out:
        try:
            data = json.loads(out)
            if proc.returncode != 0 and "error" not in data:
                data["exit_code"] = proc.returncode
            return data
        except json.JSONDecodeError:
            pass
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or f"Script exited {proc.returncode}").strip())
    return {"output": out}


def tool_inspect_render(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode", "stats"))
    img_path = str(resolve_ws_path(str(args["image_path"])))
    if mode == "stats":
        layer = str(args.get("layer", "beauty"))
        return _run_json_script(RENDER_INSPECTOR, ["stats", img_path, "--layer", layer, "--json"])
    if mode == "aov-sheet":
        out_path = str(resolve_ws_path(str(args.get("out_path") or "build/aov_sheet.png")))
        return _run_json_script(RENDER_INSPECTOR, ["aov-sheet", img_path, "--out", out_path, "--json"])
    if mode == "crop":
        out_path = str(resolve_ws_path(str(args.get("out_path") or "build/crop.png")))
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
        return _run_json_script(RENDER_INSPECTOR, cli)
    raise ValueError(f"Unsupported inspect_render mode: {mode}")


def tool_diff_renders(args: dict[str, Any]) -> dict[str, Any]:
    ref_p = str(resolve_ws_path(str(args["ref_path"])))
    test_p = str(resolve_ws_path(str(args["test_path"])))
    gain = str(float(args.get("gain", 4.0)))
    cli = ["diff", ref_p, test_p, "--gain", gain, "--json"]
    if args.get("out_path"):
        cli.extend(["--out", str(resolve_ws_path(str(args["out_path"])))])
    return _run_json_script(RENDER_INSPECTOR, cli)


def tool_check_pbrt_scene(args: dict[str, Any]) -> dict[str, Any]:
    scene_p = str(resolve_ws_path(str(args["scene_path"])))
    return _run_json_script(RENDER_INSPECTOR, ["check-pbrt", scene_p, "--json"])


def tool_profile_gpu(args: dict[str, Any]) -> dict[str, Any]:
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
            bp = resolve_ws_path(str(baseline_path))
            if bp.exists():
                cli.extend(["--compare", str(bp)])
            else:
                cli.extend(["--save-baseline", str(bp)])
    elif mode == "bench":
        cli.extend(["--scene", scene, "--width", width, "--height", height, "--spp", spp])
        if baseline_path:
            bp = resolve_ws_path(str(baseline_path))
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
    return _run_json_script(GPU_PROFILER, cli)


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
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "build_and_test",
        "description": "Build Momonga with MSVC + CUDA 13.5 and unconditionally run full GPU/ptxas lint, test-signal hazard audit, test_host.exe, and test_core.exe.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "clean_log": {"type": "boolean", "default": False},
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
                "serverInfo": {"name": "pbrt-dev-tools-mcp", "version": "1.0.0"},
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
