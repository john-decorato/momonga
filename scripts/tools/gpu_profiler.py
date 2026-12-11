#!/usr/bin/env python3
"""CUDA ptxas/cuobjdump resource & occupancy analyzer, headless benchmarker, and Nsight wrapper."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_LOG = REPO_ROOT / "build" / "build.log"
DEFAULT_RENDERER = REPO_ROOT / "build" / "momonga.exe"

NCU_CANDIDATE = r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.1\target\windows-desktop-win7-x64\ncu.exe"
NSYS_CANDIDATE = r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe"
CUOBJDUMP_CANDIDATE = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\cuobjdump.exe"


def resolve_tool(candidate: str, name: str) -> str | None:
    if Path(candidate).exists():
        return candidate
    return shutil.which(name)


def demangle_short_name(symbol: str) -> str:
    """Extract a readable short kernel name from Itanium C++ or MSVC mangled names or full signatures."""
    s = symbol.strip()
    if s.startswith("_Z"):
        # Parse nested Itanium parts _ZN<len><name><len><name>...E
        idx = 3 if s.startswith("_ZN") else 2
        parts: list[str] = []
        while idx < len(s):
            if s[idx] == "E":
                break
            m = re.match(r"(\d+)", s[idx:])
            if not m:
                break
            length = int(m.group(1))
            idx += len(m.group(1))
            part = s[idx : idx + length]
            parts.append(part)
            idx += length
        if parts:
            return "::".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    # Unmangled signature e.g. void pbrt::kernels::EvalMatteKernel(...)
    before_paren = s.split("(", 1)[0].strip()
    tokens = before_paren.split()
    return tokens[-1] if tokens else s


def estimate_ampere_occupancy(regs: int) -> dict[str, Any]:
    """Estimate sm_86 register-limited warp occupancy (48 max warps/SM, 65536 regs, 8-reg & 4-warp granularity)."""
    if regs <= 0:
        warps_per_sm = 48
        regs_per_warp = 0
    else:
        alloc_unit = ((regs + 7) // 8) * 8
        regs_per_warp = alloc_unit * 32
        raw_warps = 65536 // regs_per_warp
        warps_per_sm = min(48, (raw_warps // 4) * 4)
    occ_pct = round(100.0 * warps_per_sm / 48.0, 1)
    return {
        "warps_per_sm": int(warps_per_sm),
        "occupancy_pct": occ_pct,
        "regs_per_warp": int(regs_per_warp),
    }


def parse_ptxas_log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    func_re = re.compile(r"Compiling entry function '([^']+)'")
    used_re = re.compile(
        r"Used\s+(\d+)\s+registers"
        r"(?:.*?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads)?"
    )
    stack_spill_re = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
    )
    smem_re = re.compile(r"(\d+)\s+bytes\s+smem")
    cmem_re = re.compile(r"(\d+)\s+bytes\s+cmem")

    kernels: list[dict[str, Any]] = []
    cur_func: str | None = None
    pending_spills: tuple[int, int, int] | None = None

    for line in text.splitlines():
        m_fn = func_re.search(line)
        if m_fn:
            cur_func = m_fn.group(1)
            pending_spills = None
            continue

        m_st = stack_spill_re.search(line)
        if m_st:
            pending_spills = (int(m_st.group(1)), int(m_st.group(2)), int(m_st.group(3)))

        m_us = used_re.search(line)
        if m_us and cur_func is not None:
            regs = int(m_us.group(1))
            if m_us.group(2) is not None and m_us.group(3) is not None:
                spill_stores = int(m_us.group(2))
                spill_loads = int(m_us.group(3))
                stack_bytes = pending_spills[0] if pending_spills else 0
            elif pending_spills is not None:
                stack_bytes, spill_stores, spill_loads = pending_spills
            else:
                stack_bytes = spill_stores = spill_loads = 0

            m_sm = smem_re.search(line)
            m_cm = cmem_re.findall(line)
            smem_bytes = int(m_sm.group(1)) if m_sm else 0
            cmem_bytes = sum(int(x) for x in m_cm)

            entry = {
                "kernel": demangle_short_name(cur_func),
                "symbol": cur_func,
                "registers": regs,
                "stack_bytes": stack_bytes,
                "spill_stores": spill_stores,
                "spill_loads": spill_loads,
                "smem_bytes": smem_bytes,
                "cmem_bytes": cmem_bytes,
                **estimate_ampere_occupancy(regs),
            }
            kernels.append(entry)
            pending_spills = None
    return kernels


def parse_cuobjdump_fallback(exe_path: Path) -> list[dict[str, Any]]:
    cuobj = resolve_tool(CUOBJDUMP_CANDIDATE, "cuobjdump")
    if not cuobj or not exe_path.exists():
        return []
    proc = subprocess.run(
        [cuobj, "-res-usage", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout + "\n" + proc.stderr
    fn_re = re.compile(r"^\s*Function\s+(\S+):\s*$")
    reg_re = re.compile(r"REG:(\d+)")
    stack_re = re.compile(r"STACK:(\d+)")
    shared_re = re.compile(r"SHARED:(\d+)")
    local_re = re.compile(r"LOCAL:(\d+)")
    const_re = re.compile(r"CONSTANT\[\d+\]:(\d+)")

    kernels: list[dict[str, Any]] = []
    cur_sym: str | None = None
    for line in out.splitlines():
        m_fn = fn_re.match(line)
        if m_fn:
            cur_sym = m_fn.group(1)
            continue
        if cur_sym is not None and "REG:" in line:
            regs = int(reg_re.search(line).group(1)) if reg_re.search(line) else 0
            stack_b = int(stack_re.search(line).group(1)) if stack_re.search(line) else 0
            smem_b = int(shared_re.search(line).group(1)) if shared_re.search(line) else 0
            local_b = int(local_re.search(line).group(1)) if local_re.search(line) else 0
            cmem_b = sum(int(x) for x in const_re.findall(line))
            kernels.append(
                {
                    "kernel": demangle_short_name(cur_sym),
                    "symbol": cur_sym,
                    "registers": regs,
                    "stack_bytes": stack_b,
                    "spill_stores": local_b,
                    "spill_loads": local_b,
                    "smem_bytes": smem_b,
                    "cmem_bytes": cmem_b,
                    **estimate_ampere_occupancy(regs),
                }
            )
            cur_sym = None
    return kernels


def parse_launch_bounds_map(root: Path) -> dict[str, tuple[int, int, int]]:
    """Map kernel short name -> (threads_per_block, min_blocks_per_sm, sm86_max_regs_per_thread)."""
    lb_re = re.compile(
        r"__global__\s+__launch_bounds__\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*void\s+([A-Za-z_][A-Za-z0-9_]*)"
    )
    out: dict[str, tuple[int, int, int]] = {}
    gpu_dir = root / "src" / "gpu"
    if not gpu_dir.exists():
        return out
    for p in sorted(gpu_dir.rglob("*.cu")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in lb_re.finditer(txt):
            tpb = int(m.group(1))
            min_blks = int(m.group(2)) if m.group(2) else 1
            kname = m.group(3)
            warps = max(1, ((tpb + 31) // 32) * min_blks)
            regs_per_warp = 65536 // warps
            max_regs = min(255, ((regs_per_warp // 32) // 8) * 8)
            out[kname] = (tpb, min_blks, max_regs)
    return out


def cmd_ptxas(args: argparse.Namespace) -> dict[str, Any]:
    log_path = Path(args.log)
    kernels = parse_ptxas_log(log_path)
    source = "build_log"
    note = None

    if not kernels:
        exe_path = Path(args.exe)
        kernels = parse_cuobjdump_fallback(exe_path)
        if kernels:
            source = "cuobjdump_fallback"
            note = (
                f"No ptxas compilation lines in {log_path} (likely incremental C++ link); "
                f"extracted live resource usage directly from {exe_path.name} via cuobjdump."
            )
        else:
            source = "none"
            note = f"No ptxas lines in {log_path} and cuobjdump fallback unavailable."

    lb_map = parse_launch_bounds_map(REPO_ROOT)
    kernels_sorted = sorted(kernels, key=lambda k: (-k["registers"], k["kernel"]))
    zero_headroom: list[dict[str, Any]] = []
    for k in kernels_sorted:
        short_fn = k["kernel"].split("::")[-1]
        lb = lb_map.get(short_fn)
        if lb is not None:
            tpb, min_blks, ceiling = lb
            headroom = ceiling - k["registers"]
            k["launch_bounds"] = f"({tpb}, {min_blks})"
            k["launch_bounds_ceiling"] = ceiling
            k["reg_headroom"] = headroom
            if headroom <= 0:
                zero_headroom.append(
                    {
                        "kernel": k["kernel"],
                        "registers": k["registers"],
                        "ceiling": ceiling,
                        "launch_bounds": k["launch_bounds"],
                    }
                )
    spill_kernels = [
        k for k in kernels_sorted if k["spill_stores"] > 0 or k["spill_loads"] > 0
    ]
    res: dict[str, Any] = {
        "source": source,
        "log_path": str(log_path),
        "kernel_count": len(kernels_sorted),
        "spill_kernel_count": len(spill_kernels),
        "spills_detected": spill_kernels,
        "zero_headroom_kernels": zero_headroom,
        "max_registers": max((k["registers"] for k in kernels_sorted), default=0),
        "kernels": kernels_sorted,
    }
    if note:
        res["note"] = note

    if args.save_baseline:
        bp = Path(args.save_baseline)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        res["saved_baseline"] = str(bp)

    if args.compare:
        cp = Path(args.compare)
        base = json.loads(cp.read_text(encoding="utf-8-sig"))
        base_map = {k["kernel"]: k for k in base.get("kernels", [])}
        deltas = []
        for k in kernels_sorted:
            b = base_map.get(k["kernel"])
            if b is None:
                continue
            d_reg = k["registers"] - b["registers"]
            d_occ = round(k["occupancy_pct"] - b["occupancy_pct"], 1)
            if d_reg != 0 or d_occ != 0.0:
                deltas.append(
                    {
                        "kernel": k["kernel"],
                        "reg_before": b["registers"],
                        "reg_after": k["registers"],
                        "reg_delta": d_reg,
                        "occ_before": b["occupancy_pct"],
                        "occ_after": k["occupancy_pct"],
                        "occ_delta": d_occ,
                    }
                )
        res["comparison"] = {"baseline": str(cp), "changed_kernels": deltas}
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2), encoding="utf-8")
        res["out"] = str(op)
    return res


def _run_single_bench(exe: Path, scene: str, file_arg: str | None, width: int, height: int,
                      spp: int, denoise: int, extra: str) -> dict[str, Any]:
    out_png = REPO_ROOT / "build" / "bench_tmp.png"
    cmd = [
        str(exe),
        "--headless",
        "--benchmark",
        "--width",
        str(width),
        "--height",
        str(height),
        "--spp",
        str(spp),
        "--denoise",
        str(denoise),
        "--output",
        str(out_png),
    ]
    if file_arg:
        cmd.extend(["--file", str(file_arg)])
    else:
        cmd.extend(["--scene", str(scene)])
    if extra:
        cmd.extend(shlex.split(extra))

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark exited {proc.returncode}:\n{combined.strip()}")

    pat = re.compile(
        r"\[(?P<scene>[^\]]+)\]\s+GPU=(?P<gpu>[^|]+)\|\s+Backend=(?P<backend>[^|]+)\|\s+"
        r"(?P<width>\d+)x(?P<height>\d+)\s+@\s+(?P<spp>\d+)\s+spp\s+\|\s+"
        r"Accel:\s+(?P<nodes>\d+)\s+nodes,\s+(?P<tris>\d+)\s+tris,\s+depth\s+(?P<depth>\d+)\s+\(build\s+(?P<build_ms>[0-9.]+)\s+ms\)\s+\|\s+"
        r".*?\|\s+Rays:\s+(?P<rays>\d+)\s+in\s+(?P<gpu_ms>[0-9.]+)\s+ms\s+\((?P<mrays>[0-9.]+)\s+Mrays/s\)\s+\|\s+"
        r"Denoise:\s+(?P<denoise_backend>.+?)\s*\((?P<denoise_ms>[0-9.]+)\s+ms\)"
    )
    m = pat.search(combined)
    if not m:
        return {"raw_output": combined.strip(), "parsed": False}

    return {
        "parsed": True,
        "scene": m.group("scene").strip(),
        "gpu": m.group("gpu").strip(),
        "backend": m.group("backend").strip(),
        "width": int(m.group("width")),
        "height": int(m.group("height")),
        "spp": int(m.group("spp")),
        "bvh_nodes": int(m.group("nodes")),
        "bvh_tris": int(m.group("tris")),
        "bvh_depth": int(m.group("depth")),
        "bvh_build_ms": float(m.group("build_ms")),
        "rays": int(m.group("rays")),
        "gpu_ms": float(m.group("gpu_ms")),
        "mrays_per_sec": float(m.group("mrays")),
        "denoise_backend": m.group("denoise_backend").strip(),
        "denoise_ms": float(m.group("denoise_ms")),
        "output_png": str(out_png),
    }


def _compare_bench_entry(res: dict[str, Any], base: dict[str, Any], cp: Path,
                         max_reg_pct: float | None) -> dict[str, Any]:
    b_mrays = float(base.get("mrays_per_sec", 0.0))
    b_ms = float(base.get("gpu_ms", 0.0))
    mr_delta = round(((res["mrays_per_sec"] - b_mrays) / b_mrays) * 100.0, 2) if b_mrays > 0 else 0.0
    ms_delta = round(((res["gpu_ms"] - b_ms) / b_ms) * 100.0, 2) if b_ms > 0 else 0.0
    comp: dict[str, Any] = {
        "baseline": str(cp),
        "baseline_mrays_per_sec": b_mrays,
        "mrays_delta_pct": mr_delta,
        "baseline_gpu_ms": b_ms,
        "gpu_ms_delta_pct": ms_delta,
    }
    if max_reg_pct is not None:
        comp["max_regression_pct"] = max_reg_pct
        comp["regression_failed"] = bool(mr_delta < -max_reg_pct)
    return comp


def _run_bench_trials(
    exe: Path,
    scene: str,
    file_arg: str | None,
    width: int,
    height: int,
    spp: int,
    denoise: int,
    extra: str,
    trials: int,
) -> dict[str, Any]:
    n_trials = max(1, int(trials))
    runs: list[dict[str, Any]] = [
        _run_single_bench(exe, scene, file_arg, width, height, spp, denoise, extra)
        for _ in range(n_trials)
    ]
    base = dict(runs[0])
    parsed_runs = [r for r in runs if r.get("parsed")]
    trial_entries = [
        {
            "trial": idx + 1,
            "parsed": bool(r.get("parsed")),
            "gpu_ms": r.get("gpu_ms"),
            "mrays_per_sec": r.get("mrays_per_sec"),
            "rays": r.get("rays"),
            "denoise_ms": r.get("denoise_ms"),
        }
        for idx, r in enumerate(runs)
    ]
    base["trials"] = trial_entries
    if parsed_runs:
        mrays_vals = [float(r["mrays_per_sec"]) for r in parsed_runs]
        gpu_ms_vals = [float(r["gpu_ms"]) for r in parsed_runs]
        med_mrays = round(float(statistics.median(mrays_vals)), 3)
        med_ms = round(float(statistics.median(gpu_ms_vals)), 3)
        base["median_mrays_per_sec"] = med_mrays
        base["min_mrays_per_sec"] = min(mrays_vals)
        base["max_mrays_per_sec"] = max(mrays_vals)
        base["median_gpu_ms"] = med_ms
        if n_trials > 1:
            base["mrays_per_sec"] = med_mrays
            base["gpu_ms"] = med_ms
    return base


def cmd_bench(args: argparse.Namespace) -> dict[str, Any]:
    exe = Path(args.exe)
    if not exe.exists():
        raise FileNotFoundError(f"Renderer binary not found: {exe}")

    n_trials = max(1, int(args.trials))
    if args.scenes:
        scene_list = [s.strip() for s in args.scenes.split(",") if s.strip()]
        results: dict[str, dict[str, Any]] = {}
        for sc in scene_list:
            results[sc] = _run_bench_trials(
                exe, sc, None, args.width, args.height, args.spp, args.denoise, args.extra, n_trials
            )
        out: dict[str, Any] = {
            "mode": "multi_scene",
            "trials_per_scene": n_trials,
            "scenes": results,
            "regression_failed": False,
        }
        if args.save_baseline:
            bp = Path(args.save_baseline)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(json.dumps(out, indent=2), encoding="utf-8")
            out["saved_baseline"] = str(bp)
        if args.compare:
            cp = Path(args.compare)
            base_all = json.loads(cp.read_text(encoding="utf-8-sig"))
            base_scenes = base_all.get("scenes", {})
            any_fail = False
            for sc, r in results.items():
                if sc in base_scenes and r.get("parsed"):
                    comp = _compare_bench_entry(r, base_scenes[sc], cp, args.max_regression_pct)
                    r["comparison"] = comp
                    if comp.get("regression_failed"):
                        any_fail = True
            out["regression_failed"] = any_fail
        if args.out:
            op = Path(args.out)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out, indent=2), encoding="utf-8")
            out["out"] = str(op)
        return out

    res = _run_bench_trials(
        exe,
        str(args.scene),
        args.file,
        args.width,
        args.height,
        args.spp,
        args.denoise,
        args.extra,
        n_trials,
    )
    if args.save_baseline:
        bp = Path(args.save_baseline)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        res["saved_baseline"] = str(bp)

    if args.compare and res.get("parsed"):
        cp = Path(args.compare)
        base = json.loads(cp.read_text(encoding="utf-8-sig"))
        if "scenes" in base and res["scene"] in base["scenes"]:
            base = base["scenes"][res["scene"]]
        comp = _compare_bench_entry(res, base, cp, args.max_regression_pct)
        res["comparison"] = comp
        if comp.get("regression_failed"):
            res["regression_failed"] = True
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2), encoding="utf-8")
        res["out"] = str(op)
    return res


def cmd_ncu(args: argparse.Namespace) -> dict[str, Any]:
    ncu = resolve_tool(NCU_CANDIDATE, "ncu")
    if not ncu:
        return {"ok": False, "error": "ncu.exe not found."}
    exe = Path(args.exe)
    if not exe.exists():
        return {"ok": False, "error": f"Renderer binary not found: {exe}"}

    metrics = (
        "gpu__time_duration.sum,"
        "launch__registers_per_thread,"
        "sm__warps_active.avg.pct_of_peak_sustained_active,"
        "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    )
    out_png = REPO_ROOT / "build" / "ncu_tmp.png"
    cmd = [ncu, "--csv", "--metrics", metrics]
    if args.kernel:
        cmd.extend(["--kernel-name", f"regex:{args.kernel}"])
    cmd.extend(
        [
            str(exe),
            "--headless",
            "--scene",
            str(args.scene),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--spp",
            str(args.spp),
            "--denoise",
            "0",
            "--output",
            str(out_png),
        ]
    )

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if "ERR_NVGPUCTRPERM" in combined or "permission" in combined.lower():
        return {
            "ok": False,
            "error": "ERR_NVGPUCTRPERM: NVIDIA GPU performance counter access is restricted to Administrators.",
            "remedy": (
                "Open NVIDIA Control Panel -> Desktop -> Enable Developer Settings -> "
                "Manage GPU Performance Counters -> Allow access to all users (or run shell as Administrator)."
            ),
            "raw_excerpt": combined.strip()[:800],
        }
    if proc.returncode != 0:
        return {"ok": False, "error": f"ncu exited {proc.returncode}", "raw_excerpt": combined.strip()[:800]}

    # Parse ncu CSV lines starting from header '"ID","Process ID",...'
    lines = proc.stdout.splitlines()
    hdr_idx = next((i for i, l in enumerate(lines) if l.startswith('"ID"') or l.startswith("ID,")), None)
    if hdr_idx is None:
        return {"ok": True, "kernels": [], "note": "No CSV table emitted by ncu.", "raw_excerpt": combined[:500]}

    reader = csv.DictReader(io.StringIO("\n".join(lines[hdr_idx:])))
    agg: dict[str, dict[str, Any]] = {}
    for row in reader:
        kname = row.get("Kernel Name", "")
        mname = row.get("Metric Name", "")
        mval_raw = (row.get("Metric Value") or "0").replace(",", "")
        try:
            mval = float(mval_raw)
        except ValueError:
            continue
        short = demangle_short_name(kname)
        rec = agg.setdefault(short, {"kernel": short, "full_name": kname, "launches": 0, "metrics": {}})
        m_bucket = rec["metrics"].setdefault(mname, [])
        m_bucket.append(mval)
        rec["launches"] = max(rec["launches"], len(m_bucket))

    summary = []
    for rec in agg.values():
        m_avg = {k: round(sum(v) / len(v), 3) for k, v in rec["metrics"].items()}
        summary.append(
            {
                "kernel": rec["kernel"],
                "launches": rec["launches"],
                "metrics_avg": m_avg,
            }
        )
    return {"ok": True, "ncu_exe": ncu, "kernel_count": len(summary), "kernels": summary}


def cmd_nsys(args: argparse.Namespace) -> dict[str, Any]:
    nsys = resolve_tool(NSYS_CANDIDATE, "nsys")
    if not nsys:
        return {"ok": False, "error": "nsys.exe not found."}
    exe = Path(args.exe)
    if not exe.exists():
        return {"ok": False, "error": f"Renderer binary not found: {exe}"}

    out_base = Path(args.out)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    out_png = REPO_ROOT / "build" / "nsys_tmp.png"

    cmd = [
        nsys,
        "profile",
        "--stats=true",
        "--force-overwrite=true",
        "-o",
        str(out_base),
        str(exe),
        "--headless",
        "--scene",
        str(args.scene),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--spp",
        str(args.spp),
        "--denoise",
        "0",
        "--output",
        str(out_png),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return {"ok": False, "error": f"nsys exited {proc.returncode}", "raw_excerpt": combined.strip()[:1000]}

    # Parse cuda_gpu_kern_sum / CUDA GPU Kernel Summary table
    kernels: list[dict[str, Any]] = []
    lines = combined.splitlines()
    in_kern = False
    row_re = re.compile(
        r"^\s*([0-9.]+)\s+([0-9,]+)\s+([0-9,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+([0-9.,]+)\s+(.+)$"
    )
    for line in lines:
        if "cuda_gpu_kern_sum" in line or "CUDA GPU Kernel Summary" in line:
            in_kern = True
            continue
        if in_kern:
            if not line.strip():
                if kernels:
                    break
                continue
            m = row_re.match(line)
            if m:
                sym = m.group(9).strip()
                kernels.append(
                    {
                        "time_pct": float(m.group(1)),
                        "total_time_ns": int(m.group(2).replace(",", "")),
                        "instances": int(m.group(3).replace(",", "")),
                        "avg_ns": float(m.group(4).replace(",", "")),
                        "kernel": demangle_short_name(sym),
                        "symbol": sym,
                    }
                )

    return {
        "ok": True,
        "nsys_exe": nsys,
        "report_base": str(out_base),
        "kernel_count": len(kernels),
        "top_kernels": kernels[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA profiling & benchmark CLI for Momonga.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ptx = sub.add_parser("ptxas", help="Parse ptxas / cuobjdump registers, spills & sm_86 occupancy.")
    p_ptx.add_argument("--log", default=str(DEFAULT_BUILD_LOG))
    p_ptx.add_argument("--exe", default=str(DEFAULT_RENDERER))
    p_ptx.add_argument("--save-baseline", default=None)
    p_ptx.add_argument("--compare", default=None)
    p_ptx.add_argument("--out", default=None, help="Write BOM-free UTF-8 JSON output directly to path.")
    p_ptx.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="Run headless benchmark and parse throughput metrics.")
    p_bench.add_argument("--exe", default=str(DEFAULT_RENDERER))
    p_bench.add_argument("--scene", default="cornell")
    p_bench.add_argument("--scenes", default=None, help="Comma-separated scene list (e.g. cornell,materials)")
    p_bench.add_argument("--file", default=None)
    p_bench.add_argument("--width", type=int, default=800)
    p_bench.add_argument("--height", type=int, default=600)
    p_bench.add_argument("--spp", type=int, default=64)
    p_bench.add_argument("--denoise", type=int, default=1)
    p_bench.add_argument("--extra", default="")
    p_bench.add_argument("--trials", type=int, default=1, help="Number of sequential trials (reports median).")
    p_bench.add_argument("--save-baseline", default=None)
    p_bench.add_argument("--compare", default=None)
    p_bench.add_argument("--max-regression-pct", type=float, default=None)
    p_bench.add_argument("--out", default=None, help="Write BOM-free UTF-8 JSON output directly to path.")
    p_bench.add_argument("--json", action="store_true")

    p_ncu = sub.add_parser("ncu", help="Run Nsight Compute kernel metrics.")
    p_ncu.add_argument("--exe", default=str(DEFAULT_RENDERER))
    p_ncu.add_argument("--scene", default="cornell")
    p_ncu.add_argument("--width", type=int, default=256)
    p_ncu.add_argument("--height", type=int, default=256)
    p_ncu.add_argument("--spp", type=int, default=2)
    p_ncu.add_argument("--kernel", default=None)
    p_ncu.add_argument("--json", action="store_true")

    p_nsys = sub.add_parser("nsys", help="Run Nsight Systems GPU kernel timeline summary.")
    p_nsys.add_argument("--exe", default=str(DEFAULT_RENDERER))
    p_nsys.add_argument("--scene", default="cornell")
    p_nsys.add_argument("--width", type=int, default=256)
    p_nsys.add_argument("--height", type=int, default=256)
    p_nsys.add_argument("--spp", type=int, default=4)
    p_nsys.add_argument("--out", default=str(REPO_ROOT / "build" / "nsys_profile"))
    p_nsys.add_argument("--json", action="store_true")

    args = parser.parse_args()
    try:
        if args.cmd == "ptxas":
            res = cmd_ptxas(args)
        elif args.cmd == "bench":
            res = cmd_bench(args)
        elif args.cmd == "ncu":
            res = cmd_ncu(args)
        elif args.cmd == "nsys":
            res = cmd_nsys(args)
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1

    print(json.dumps(res, indent=2))
    if isinstance(res, dict) and res.get("regression_failed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
