#!/usr/bin/env python3
"""Isolated verification harness for driving Momonga as a user and capturing proof artifacts.

Always invoke with the workspace Python 3.14 interpreter:
  C:\\Users\\jd537\\AppData\\Local\\Python\\bin\\python.exe .agents/skills/verify-momonga/scripts/verify_momonga.py <cmd> ...
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _paths as _momonga_paths

BINARY_PATH = REPO_ROOT / "build" / "momonga.exe"
INSPECTOR_PATH = REPO_ROOT / "scripts" / "tools" / "render_inspector.py"
RUNS_ROOT = _momonga_paths.resolve_paths(REPO_ROOT).verify_dir

REQUIRED_SAMPLE_ASSETS = [
    "assets/samples/cornell_sample.pbrt",
    "assets/samples/showcase.obj",
    "assets/samples/showcase.mtl",
    "assets/samples/pbr_scene.glb",
    "assets/samples/cube.ply",
    "assets/samples/checker.png",
    "assets/samples/studio.hdr",
    "assets/samples/studio.exr",
]

TELEMETRY_RE = re.compile(
    r"^\[(?P<scene>[^\]]+)\]\s+GPU=(?P<gpu>.+?)\s+\|\s+Backend=(?P<backend>\S+)\s+\|\s+"
    r"(?P<width>\d+)x(?P<height>\d+)\s+@\s+(?P<spp>\d+)\s+spp\s+\|\s+"
    r"Accel:\s+(?P<nodes>\d+)\s+nodes,\s+(?P<tris>\d+)\s+tris,\s+depth\s+(?P<depth>\d+)\s+"
    r"\(build\s+(?P<build_ms>[0-9.]+)\s+ms\)\s+\|\s+"
    r"Lights:\s+(?P<lights>\d+)\s+\(\+(?P<punctual>\d+)\s+punctual\)\s+\|\s+"
    r"Tex:\s+(?P<textures>\d+)\s+\((?P<tex_mb>[0-9.]+)\s+MB\)\s+\|\s+"
    r"Env:\s+(?P<env>\S+)\s+\|\s+"
    r"Rays:\s+(?P<rays>\d+)\s+in\s+(?P<gpu_ms>[0-9.]+)\s+ms\s+\((?P<mrays>[0-9.]+)\s+Mrays/s\)\s+\|\s+"
    r"Denoise:\s+(?P<denoiser>.+?)\s+\((?P<denoise_ms>[0-9.]+)\s+ms\)\s+->\s+(?P<output>.+)$"
)

ADAPTIVE_RE = re.compile(
    r"^\[Adaptive\]\s+threshold=(?P<threshold>[0-9.]+)\s+minSpp=(?P<min_spp>\d+)\s+\|\s+"
    r"completed=(?P<completed>\d+)/(?P<target>\d+)\s+passes\s+\|\s+"
    r"converged=(?P<converged_pct>[0-9.]+)%\s+\((?P<converged>\d+)/(?P<total>\d+)\)"
    r"(?P<early_exit>\s+\[early-exit\])?$"
)

TLAS_RE = re.compile(
    r"^\[TLAS\]\s+instances=(?P<instances>\d+)\s+uniqueTris=(?P<unique_tris>\d+)\s+"
    r"effectiveTris=(?P<effective_tris>\d+)\s+sortRays=(?P<sort_rays>\S+)$"
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError(f"Invalid run_id '{run_id}': use only letters, digits, '.', '_', '-'")
    return (RUNS_ROOT / run_id).resolve()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"head": None, "dirty": None}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode == 0:
            info["head"] = head.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except OSError:
        pass
    return info


def _newest_src_file() -> tuple[str | None, float]:
    src_dir = REPO_ROOT / "src"
    newest_path: Path | None = None
    newest_mtime = 0.0
    if not src_dir.exists():
        return None, 0.0
    for p in src_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}:
            mt = p.stat().st_mtime
            if mt > newest_mtime:
                newest_mtime = mt
                newest_path = p
    rel = str(newest_path.relative_to(REPO_ROOT)) if newest_path else None
    return rel, newest_mtime


def _query_gpu() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            return {"available": True, "gpus": lines}
        return {"available": False, "error": proc.stderr.strip() or f"exit {proc.returncode}"}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": str(exc)}


def _list_running_momonga() -> list[dict[str, Any]]:
    running: list[dict[str, Any]] = []
    if os.name != "nt":
        return running
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq momonga.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0:
            reader = csv.reader(io.StringIO(proc.stdout))
            for row in reader:
                if len(row) >= 2 and row[0].lower() == "momonga.exe":
                    running.append({"image": row[0], "pid": int(row[1])})
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return running


def _pid_is_momonga(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode != 0:
            return False
        reader = csv.reader(io.StringIO(proc.stdout))
        for row in reader:
            if len(row) >= 2 and row[0].lower() == "momonga.exe" and int(row[1]) == pid:
                return True
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return False


def _load_pids(scratch_dir: Path) -> list[dict[str, Any]]:
    pid_file = scratch_dir / "pids.json"
    if not pid_file.exists():
        return []
    try:
        return json.loads(pid_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def _save_pids(scratch_dir: Path, entries: list[dict[str, Any]]) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    (scratch_dir / "pids.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _parse_telemetry(stdout: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        m = TELEMETRY_RE.match(line)
        if m:
            d = m.groupdict()
            parsed["render"] = {
                "scene": d["scene"],
                "gpu": d["gpu"],
                "backend": d["backend"],
                "width": int(d["width"]),
                "height": int(d["height"]),
                "spp": int(d["spp"]),
                "accel_nodes": int(d["nodes"]),
                "accel_tris": int(d["tris"]),
                "accel_depth": int(d["depth"]),
                "accel_build_ms": float(d["build_ms"]),
                "lights": int(d["lights"]),
                "punctual_lights": int(d["punctual"]),
                "textures": int(d["textures"]),
                "tex_mb": float(d["tex_mb"]),
                "env": d["env"],
                "rays": int(d["rays"]),
                "gpu_ms": float(d["gpu_ms"]),
                "mrays_per_sec": float(d["mrays"]),
                "denoiser": d["denoiser"],
                "denoise_ms": float(d["denoise_ms"]),
                "output": d["output"],
            }
            continue
        m_ad = ADAPTIVE_RE.match(line)
        if m_ad:
            d = m_ad.groupdict()
            parsed["adaptive"] = {
                "threshold": float(d["threshold"]),
                "min_spp": int(d["min_spp"]),
                "completed_passes": int(d["completed"]),
                "target_passes": int(d["target"]),
                "converged_pct": float(d["converged_pct"]),
                "converged_pixels": int(d["converged"]),
                "total_pixels": int(d["total"]),
                "early_exit": bool(d["early_exit"]),
            }
            continue
        m_tl = TLAS_RE.match(line)
        if m_tl:
            d = m_tl.groupdict()
            parsed["tlas"] = {
                "instances": int(d["instances"]),
                "unique_tris": int(d["unique_tris"]),
                "effective_tris": int(d["effective_tris"]),
                "sort_rays": d["sort_rays"],
            }
    return parsed


def _run_inspector(args: list[str]) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, str(INSPECTOR_PATH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    payload: dict[str, Any]
    try:
        payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    except json.JSONDecodeError:
        payload = {"raw_stdout": proc.stdout, "raw_stderr": proc.stderr}
    return proc.returncode, payload


def _extract_flag_value(argv: list[str], flag: str) -> str | None:
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def cmd_init(args: argparse.Namespace) -> int:
    run_id = args.run_id or (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)
    )
    rdir = _run_dir(run_id)
    ev_dir = rdir / "evidence"
    sc_dir = rdir / "scratch"
    ev_dir.mkdir(parents=True, exist_ok=True)
    sc_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "created_utc": _utc_now(),
        "repo_root": str(REPO_ROOT),
        "git": _git_info(),
        "binary_path": str(BINARY_PATH),
        "binary_exists": BINARY_PATH.exists(),
        "binary_mtime": BINARY_PATH.stat().st_mtime if BINARY_PATH.exists() else None,
        "evidence_dir": str(ev_dir),
        "scratch_dir": str(sc_dir),
    }
    (sc_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _save_pids(sc_dir, [])
    print(json.dumps(meta, indent=2))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    errors: list[str] = []
    warnings: list[str] = []

    git = _git_info()
    bin_exists = BINARY_PATH.exists() and BINARY_PATH.stat().st_size > 0
    bin_mtime = BINARY_PATH.stat().st_mtime if bin_exists else 0.0
    newest_src, newest_src_mtime = _newest_src_file()
    stale = bool(bin_exists and newest_src_mtime > bin_mtime + 1.0)

    if not bin_exists:
        errors.append(f"Binary missing or empty: {BINARY_PATH}")
    if stale:
        errors.append(
            f"Binary build/momonga.exe is older than {newest_src}; rebuild before verifying."
        )

    inspector_ok = INSPECTOR_PATH.exists()
    if not inspector_ok:
        errors.append(f"Render inspector missing: {INSPECTOR_PATH}")

    py_deps: dict[str, bool] = {}
    for mod in ("numpy", "PIL"):
        try:
            __import__(mod)
            py_deps[mod] = True
        except ImportError:
            py_deps[mod] = False
            errors.append(f"Missing Python module '{mod}' in {sys.executable}")

    missing_assets = [a for a in REQUIRED_SAMPLE_ASSETS if not (REPO_ROOT / a).exists()]
    if missing_assets:
        errors.append(f"Missing sample assets: {missing_assets}")

    gpu = _query_gpu()
    if not gpu.get("available"):
        errors.append(f"NVIDIA GPU unavailable via nvidia-smi: {gpu.get('error')}")

    running = _list_running_momonga()
    if running:
        warnings.append(
            f"Another momonga.exe process is currently running (PIDs {[p['pid'] for p in running]}); "
            "avoid concurrent GPU contention or driving an existing interactive window."
        )

    run_state: dict[str, Any] | None = None
    if args.run_id:
        rdir = _run_dir(args.run_id)
        run_meta = rdir / "scratch" / "run.json"
        if not run_meta.exists():
            errors.append(f"Run '{args.run_id}' not initialized (missing {run_meta})")
        else:
            run_state = {
                "run_id": args.run_id,
                "evidence_dir": str(rdir / "evidence"),
                "scratch_dir": str(rdir / "scratch"),
            }

    result = {
        "ok": len(errors) == 0,
        "checked_utc": _utc_now(),
        "repo_root": str(REPO_ROOT),
        "git": git,
        "python": sys.executable,
        "python_deps": py_deps,
        "binary": {
            "path": str(BINARY_PATH),
            "exists": bin_exists,
            "size_bytes": BINARY_PATH.stat().st_size if bin_exists else 0,
            "stale": stale,
            "newest_src": newest_src,
        },
        "inspector_exists": inspector_ok,
        "sample_assets_ok": len(missing_assets) == 0,
        "missing_assets": missing_assets,
        "gpu": gpu,
        "running_momonga_pids": running,
        "run": run_state,
        "warnings": warnings,
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_render(args: argparse.Namespace) -> int:
    rdir = _run_dir(args.run_id)
    ev_dir = rdir / "evidence" / args.feature
    sc_dir = rdir / "scratch"
    if not (sc_dir / "run.json").exists():
        print(
            json.dumps({"ok": False, "error": f"Run '{args.run_id}' not initialized. Run 'init' first."}),
            file=sys.stderr,
        )
        return 1
    ev_dir.mkdir(parents=True, exist_ok=True)

    momonga_args = list(args.momonga_args)
    if momonga_args and momonga_args[0] == "--":
        momonga_args = momonga_args[1:]

    if "--headless" not in momonga_args and "--benchmark" not in momonga_args:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Refusing to launch interactive GUI window; pass --headless or --benchmark.",
                }
            ),
            file=sys.stderr,
        )
        return 1

    bvh_cache = _extract_flag_value(momonga_args, "--bvh-cache")
    if bvh_cache is not None:
        if bvh_cache == "auto":
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Refusing '--bvh-cache auto' because it writes next to shared repo assets. "
                        f"Pass an explicit path inside {sc_dir}.",
                    }
                ),
                file=sys.stderr,
            )
            return 1
        cache_path = (REPO_ROOT / bvh_cache).resolve()
        if not _is_within(cache_path, rdir):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"--bvh-cache path {cache_path} escapes run directory {rdir}",
                    }
                ),
                file=sys.stderr,
            )
            return 1
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    out_png = _extract_flag_value(momonga_args, "--output")
    if out_png is None:
        default_png = ev_dir / f"{args.step}.png"
        momonga_args.extend(["--output", str(default_png.relative_to(REPO_ROOT))])
        out_png = str(default_png.relative_to(REPO_ROOT))
    out_png_path = (REPO_ROOT / out_png).resolve()
    if not _is_within(out_png_path, rdir):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"--output path {out_png_path} escapes run directory {rdir}",
                }
            ),
            file=sys.stderr,
        )
        return 1
    out_png_path.parent.mkdir(parents=True, exist_ok=True)

    if "--exr-multilayer" in momonga_args:
        ml_idx = momonga_args.index("--exr-multilayer")
        if ml_idx + 1 < len(momonga_args) and not momonga_args[ml_idx + 1].startswith("-"):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "--exr-multilayer is a boolean flag and takes no value "
                        f"(got '{momonga_args[ml_idx + 1]}'). Pass '--exr <path.exr> --exr-multilayer'.",
                    }
                ),
                file=sys.stderr,
            )
            return 1
        if "--exr" not in momonga_args:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "--exr-multilayer requires '--exr <path.exr>'.",
                    }
                ),
                file=sys.stderr,
            )
            return 1

    out_exr = _extract_flag_value(momonga_args, "--exr")
    if args.aov_sheet and out_exr is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "--aov-sheet requires '--exr <path.exr> --exr-multilayer' in momonga args.",
                }
            ),
            file=sys.stderr,
        )
        return 1
    out_exr_path: Path | None = None
    if out_exr is not None:
        out_exr_path = (REPO_ROOT / out_exr).resolve()
        if not _is_within(out_exr_path, rdir):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"--exr path {out_exr_path} escapes run directory {rdir}",
                    }
                ),
                file=sys.stderr,
            )
            return 1
        out_exr_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(BINARY_PATH), *momonga_args]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    pids = _load_pids(sc_dir)
    pids.append({"pid": proc.pid, "feature": args.feature, "step": args.step, "started_utc": _utc_now()})
    _save_pids(sc_dir, pids)

    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.terminate()
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
    finally:
        rem = [p for p in _load_pids(sc_dir) if p.get("pid") != proc.pid]
        _save_pids(sc_dir, rem)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    exit_code = proc.returncode
    telemetry = _parse_telemetry(stdout)

    errors: list[str] = []
    if timed_out:
        errors.append(f"Process timed out after {args.timeout}s")
    if exit_code != args.expect_exit:
        errors.append(f"Expected exit code {args.expect_exit}, got {exit_code}")

    files_info: dict[str, Any] = {}
    if args.expect_exit == 0 and exit_code == 0:
        if not out_png_path.exists() or out_png_path.stat().st_size == 0:
            errors.append(f"Expected PNG output missing or empty: {out_png_path}")
        else:
            files_info["png"] = {
                "path": str(out_png_path.relative_to(REPO_ROOT)),
                "size_bytes": out_png_path.stat().st_size,
            }
        if out_exr_path is not None:
            if not out_exr_path.exists() or out_exr_path.stat().st_size == 0:
                errors.append(f"Expected EXR output missing or empty: {out_exr_path}")
            else:
                files_info["exr"] = {
                    "path": str(out_exr_path.relative_to(REPO_ROOT)),
                    "size_bytes": out_exr_path.stat().st_size,
                }
        if bvh_cache is not None:
            cp = (REPO_ROOT / bvh_cache).resolve()
            files_info["bvh_cache"] = {
                "path": str(cp.relative_to(REPO_ROOT)),
                "exists": cp.exists(),
                "size_bytes": cp.stat().st_size if cp.exists() else 0,
            }

    stats_info: dict[str, Any] = {}
    if args.stats and args.expect_exit == 0 and exit_code == 0:
        if out_png_path.exists():
            rc, st_png = _run_inspector(["stats", str(out_png_path), "--json"])
            stats_info["png"] = st_png
            defects = st_png.get("defects", {}) if isinstance(st_png, dict) else {}
            if rc != 0:
                errors.append(f"PNG stats failed: {st_png}")
            elif defects.get("nan_pixels", 0) > 0 or defects.get("inf_pixels", 0) > 0:
                errors.append(f"PNG contains NaN/Inf: {defects}")
        if out_exr_path is not None and out_exr_path.exists():
            rc, st_exr = _run_inspector(["stats", str(out_exr_path), "--layer", "beauty", "--json"])
            stats_info["exr_beauty"] = st_exr
            defects_exr = st_exr.get("defects", {}) if isinstance(st_exr, dict) else {}
            if rc != 0:
                errors.append(f"EXR stats failed: {st_exr}")
            elif defects_exr.get("nan_pixels", 0) > 0 or defects_exr.get("inf_pixels", 0) > 0:
                errors.append(f"EXR beauty contains NaN/Inf: {defects_exr}")

    aov_sheet_info: dict[str, Any] | None = None
    if args.aov_sheet and out_exr_path is not None and out_exr_path.exists() and exit_code == 0:
        sheet_path = ev_dir / f"{args.step}_aov_sheet.png"
        rc, sheet_res = _run_inspector(
            ["aov-sheet", str(out_exr_path), "--out", str(sheet_path), "--json"]
        )
        aov_sheet_info = {"rc": rc, "result": sheet_res, "path": str(sheet_path.relative_to(REPO_ROOT))}
        if rc != 0 or not sheet_path.exists():
            errors.append(f"AOV contact sheet generation failed: {sheet_res}")

    transcript = {
        "ok": len(errors) == 0,
        "timestamp_utc": _utc_now(),
        "run_id": args.run_id,
        "feature": args.feature,
        "step": args.step,
        "command": cmd,
        "expect_exit": args.expect_exit,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_ms": elapsed_ms,
        "stdout": stdout,
        "stderr": stderr,
        "telemetry": telemetry,
        "files": files_info,
        "stats": stats_info,
        "aov_sheet": aov_sheet_info,
        "errors": errors,
    }
    transcript_path = ev_dir / f"{args.step}.json"
    transcript_path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    transcript["transcript_path"] = str(transcript_path.relative_to(REPO_ROOT))
    print(json.dumps(transcript, indent=2))
    return 0 if transcript["ok"] else 1


def cmd_diff(args: argparse.Namespace) -> int:
    rdir = _run_dir(args.run_id)
    ev_dir = rdir / "evidence" / args.feature
    ev_dir.mkdir(parents=True, exist_ok=True)

    ref_path = (REPO_ROOT / args.ref).resolve()
    test_path = (REPO_ROOT / args.test).resolve()
    heatmap_path = ev_dir / f"{args.step}_diff.png"

    rc, res = _run_inspector(
        [
            "diff",
            str(ref_path),
            str(test_path),
            "--out",
            str(heatmap_path),
            "--gain",
            str(args.gain),
            "--json",
        ]
    )
    errors: list[str] = []
    if rc != 0:
        errors.append(f"Diff command failed: {res}")
    else:
        ssim = res.get("ssim")
        rmse = res.get("rmse")
        psnr_db = res.get("psnr_db")
        if args.min_ssim is not None and (ssim is None or ssim < args.min_ssim):
            errors.append(f"SSIM {ssim} < min_ssim {args.min_ssim}")
        if args.max_ssim is not None and (ssim is None or ssim > args.max_ssim):
            errors.append(f"SSIM {ssim} > max_ssim {args.max_ssim}")
        if args.min_rmse is not None and (rmse is None or rmse < args.min_rmse):
            errors.append(f"RMSE {rmse} < min_rmse {args.min_rmse}")
        if args.max_psnr is not None and (psnr_db is None or psnr_db > args.max_psnr):
            errors.append(f"PSNR {psnr_db} dB > max_psnr {args.max_psnr} dB")
        if not getattr(args, "allow_black", False):
            rc_ref, st_ref = _run_inspector(["stats", str(ref_path), "--json"])
            rc_tst, st_tst = _run_inspector(["stats", str(test_path), "--json"])
            ref_max = (st_ref.get("luminance") or {}).get("max", 1.0) if rc_ref == 0 and isinstance(st_ref, dict) else 1.0
            tst_max = (st_tst.get("luminance") or {}).get("max", 1.0) if rc_tst == 0 and isinstance(st_tst, dict) else 1.0
            if ref_max <= 1e-6 and tst_max <= 1e-6:
                errors.append(
                    "Degenerate all-black comparison: both ref and test have max luminance <= 1e-6 "
                    "(check scene lighting/winding, or pass --allow-black if intentional)"
                )

    record = {
        "ok": len(errors) == 0,
        "timestamp_utc": _utc_now(),
        "run_id": args.run_id,
        "feature": args.feature,
        "step": args.step,
        "ref": str(ref_path.relative_to(REPO_ROOT)) if _is_within(ref_path, REPO_ROOT) else str(ref_path),
        "test": str(test_path.relative_to(REPO_ROOT)) if _is_within(test_path, REPO_ROOT) else str(test_path),
        "heatmap": str(heatmap_path.relative_to(REPO_ROOT)),
        "diff": res,
        "thresholds": {
            "min_ssim": args.min_ssim,
            "max_ssim": args.max_ssim,
            "min_rmse": args.min_rmse,
            "max_psnr": args.max_psnr,
        },
        "errors": errors,
    }
    out_json = ev_dir / f"{args.step}.json"
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["transcript_path"] = str(out_json.relative_to(REPO_ROOT))
    print(json.dumps(record, indent=2))
    return 0 if record["ok"] else 1


def cmd_check_pbrt(args: argparse.Namespace) -> int:
    rdir = _run_dir(args.run_id)
    ev_dir = rdir / "evidence" / args.feature
    ev_dir.mkdir(parents=True, exist_ok=True)
    scene_path = (REPO_ROOT / args.scene).resolve()

    rc, res = _run_inspector(["check-pbrt", str(scene_path), "--json"])
    ok = rc == 0 and bool(res.get("ok", False))
    record = {
        "ok": ok,
        "timestamp_utc": _utc_now(),
        "run_id": args.run_id,
        "feature": args.feature,
        "step": args.step,
        "result": res,
    }
    out_json = ev_dir / f"{args.step}.json"
    out_json.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["transcript_path"] = str(out_json.relative_to(REPO_ROOT))
    print(json.dumps(record, indent=2))
    return 0 if ok else 1


def _parse_utc_epoch(ts: str) -> float | None:
    if not ts:
        return None
    try:
        parsed = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    except ValueError:
        return None


def cmd_audit(args: argparse.Namespace) -> int:
    rdir = _run_dir(args.run_id)
    ev_dir = rdir / "evidence"
    errors: list[str] = []
    stale_records: list[dict[str, Any]] = []
    missing_files: list[str] = []
    failed_records: list[str] = []

    if not ev_dir.exists():
        errors.append(f"Evidence directory not found: {ev_dir}")

    bin_exists = BINARY_PATH.exists() and BINARY_PATH.stat().st_size > 0
    bin_mtime = BINARY_PATH.stat().st_mtime if bin_exists else 0.0
    newest_src, newest_src_mtime = _newest_src_file()
    if not bin_exists:
        errors.append(f"Binary missing or empty: {BINARY_PATH}")
    elif newest_src_mtime > bin_mtime + 1.0:
        errors.append(
            f"Binary build/momonga.exe is older than {newest_src}; rebuild and re-verify."
        )

    json_files = sorted(ev_dir.rglob("*.json")) if ev_dir.exists() else []
    if not json_files:
        errors.append(f"No evidence JSON transcripts found in {ev_dir}")

    ignored_auxiliary_json: list[str] = []
    checked_transcripts = 0

    for jf in json_files:
        rel = str(jf.relative_to(REPO_ROOT))
        try:
            rec = json.loads(jf.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Unreadable evidence JSON {rel}: {exc}")
            continue

        if not isinstance(rec, dict) or "run_id" not in rec:
            ignored_auxiliary_json.append(rel)
            continue

        checked_transcripts += 1

        if rec.get("ok") is not True:
            failed_records.append(rel)

        rec_ts = _parse_utc_epoch(str(rec.get("timestamp_utc", "")))
        if rec_ts is None:
            rec_ts = jf.stat().st_mtime

        reasons: list[str] = []
        if bin_exists and rec_ts < bin_mtime - 1.0:
            reasons.append("older_than_binary")
        if newest_src_mtime > 0.0 and rec_ts < newest_src_mtime - 1.0:
            reasons.append(f"older_than_src:{newest_src}")
        if reasons:
            stale_records.append(
                {
                    "transcript": rel,
                    "timestamp_utc": rec.get("timestamp_utc"),
                    "reasons": reasons,
                }
            )

        files_map = rec.get("files")
        if isinstance(files_map, dict):
            for fkey, fmeta in files_map.items():
                if fkey == "bvh_cache":
                    continue
                if isinstance(fmeta, dict) and fmeta.get("path"):
                    fp = (REPO_ROOT / str(fmeta["path"])).resolve()
                    if not fp.exists() or fp.stat().st_size == 0:
                        missing_files.append(str(fmeta["path"]))
        heatmap = rec.get("heatmap")
        if isinstance(heatmap, str) and heatmap:
            hp = (REPO_ROOT / heatmap).resolve()
            if not hp.exists() or hp.stat().st_size == 0:
                missing_files.append(heatmap)

    if json_files and checked_transcripts == 0:
        errors.append(f"No verify_momonga evidence transcripts (with 'run_id') found in {ev_dir}")
    if stale_records:
        errors.append(f"{len(stale_records)} evidence record(s) are stale relative to binary or src/")
    if failed_records:
        errors.append(f"{len(failed_records)} evidence record(s) have ok != true")
    if missing_files:
        errors.append(f"{len(missing_files)} referenced output artifact(s) are missing or empty")

    result = {
        "ok": len(errors) == 0,
        "audited_utc": _utc_now(),
        "run_id": args.run_id,
        "checked_count": checked_transcripts,
        "ignored_auxiliary_json": ignored_auxiliary_json,
        "binary_mtime": bin_mtime,
        "newest_src": newest_src,
        "newest_src_mtime": newest_src_mtime,
        "stale_records": stale_records,
        "failed_records": failed_records,
        "missing_files": missing_files,
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_cleanup(args: argparse.Namespace) -> int:
    rdir = _run_dir(args.run_id)
    sc_dir = rdir / "scratch"
    ev_dir = rdir / "evidence"

    killed_pids: list[int] = []
    for entry in _load_pids(sc_dir):
        pid = int(entry.get("pid", 0))
        if pid > 0 and _pid_is_momonga(pid):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
            killed_pids.append(pid)

    scratch_removed = False
    if sc_dir.exists():
        shutil.rmtree(sc_dir)
        scratch_removed = True

    evidence_exists = ev_dir.exists()
    evidence_files: list[str] = []
    evidence_bytes = 0
    if evidence_exists:
        for p in sorted(ev_dir.rglob("*")):
            if p.is_file():
                evidence_files.append(str(p.relative_to(REPO_ROOT)))
                evidence_bytes += p.stat().st_size

    result = {
        "ok": evidence_exists and not sc_dir.exists(),
        "cleaned_utc": _utc_now(),
        "run_id": args.run_id,
        "killed_pids": killed_pids,
        "scratch_removed": scratch_removed,
        "evidence_dir": str(ev_dir.relative_to(REPO_ROOT)),
        "evidence_exists": evidence_exists,
        "evidence_file_count": len(evidence_files),
        "evidence_total_bytes": evidence_bytes,
        "evidence_files": evidence_files,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Isolated verification harness for driving Momonga headless renders."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create isolated scratch and evidence dirs for a run.")
    p_init.add_argument("--run-id", default=None)

    p_doc = sub.add_parser("doctor", help="Read-only preflight check for binary, GPU, and assets.")
    p_doc.add_argument("--run-id", default=None)

    p_ren = sub.add_parser("render", help="Drive build/momonga.exe headless and record proof.")
    p_ren.add_argument("--run-id", required=True)
    p_ren.add_argument("--feature", required=True)
    p_ren.add_argument("--step", required=True)
    p_ren.add_argument("--expect-exit", type=int, default=0)
    p_ren.add_argument("--timeout", type=int, default=120)
    p_ren.add_argument("--stats", action="store_true")
    p_ren.add_argument("--aov-sheet", action="store_true")
    p_ren.add_argument("momonga_args", nargs=argparse.REMAINDER)

    p_diff = sub.add_parser("diff", help="Diff two renders and write amplified heatmap + JSON proof.")
    p_diff.add_argument("--run-id", required=True)
    p_diff.add_argument("--feature", required=True)
    p_diff.add_argument("--step", required=True)
    p_diff.add_argument("--ref", required=True)
    p_diff.add_argument("--test", required=True)
    p_diff.add_argument("--gain", type=float, default=4.0)
    p_diff.add_argument("--min-ssim", type=float, default=None)
    p_diff.add_argument("--max-ssim", type=float, default=None)
    p_diff.add_argument("--min-rmse", type=float, default=None)
    p_diff.add_argument("--max-psnr", type=float, default=None)
    p_diff.add_argument(
        "--allow-black",
        action="store_true",
        help="Permit diffing two all-black images (otherwise rejected to prevent false SSIM=1.0 passes).",
    )

    p_pbrt = sub.add_parser("check-pbrt", help="Validate .pbrt LookAt and area-light winding.")
    p_pbrt.add_argument("--run-id", required=True)
    p_pbrt.add_argument("--feature", required=True)
    p_pbrt.add_argument("--step", required=True)
    p_pbrt.add_argument("--scene", required=True)

    p_audit = sub.add_parser(
        "audit",
        help="Verify all evidence JSON records are newer than build/momonga.exe and src/.",
    )
    p_audit.add_argument("--run-id", required=True)

    p_clean = sub.add_parser("cleanup", help="Terminate run PIDs and delete scratch while keeping evidence.")
    p_clean.add_argument("--run-id", required=True)

    args = parser.parse_args()
    if args.cmd == "init":
        return cmd_init(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "diff":
        return cmd_diff(args)
    if args.cmd == "check-pbrt":
        return cmd_check_pbrt(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "cleanup":
        return cmd_cleanup(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
