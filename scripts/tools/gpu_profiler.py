#!/usr/bin/env python3
"""CUDA ptxas/cuobjdump resource & occupancy analyzer, headless benchmarker, and Nsight wrapper."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain
from _toolchain import (
    demangle_kernel_base,
    demangle_short_name,
    estimate_ampere_occupancy,
    parse_launch_bounds_map,
    parse_ptxas_log,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_LOG = REPO_ROOT / "build" / "build.log"
DEFAULT_RENDERER = _toolchain.default_momonga_exe(REPO_ROOT)


def parse_cuobjdump_fallback(exe_path: Path) -> list[dict[str, Any]]:
    kernels, _err = _toolchain.parse_cuobjdump(exe_path)
    return kernels


def cmd_ptxas(args: argparse.Namespace) -> dict[str, Any]:
    log_path = Path(args.log)
    kernels = parse_ptxas_log(log_path)
    source = "build_log"
    note = None

    if not kernels:
        exe_list = [Path(e) for e in (args.exe or [str(DEFAULT_RENDERER)])]
        seen_keys: set[tuple[str, str]] = set()
        used_names: list[str] = []
        for exe_path in exe_list:
            parsed_exe = parse_cuobjdump_fallback(exe_path)
            if parsed_exe:
                used_names.append(exe_path.name)
                for k in parsed_exe:
                    key = (k["symbol"], k.get("arch", "unknown"))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        kernels.append(k)
        if kernels:
            source = "cuobjdump_fallback"
            note = (
                f"No ptxas compilation lines in {log_path} (likely incremental C++ link); "
                f"extracted live resource usage directly from {', '.join(used_names)} via cuobjdump."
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
    ncu = _toolchain.find_ncu()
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

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_toolchain.windows_nv_named_pipes_env(_toolchain.NV_COMPUTE_PROFILER_IPC_ENV),
        capture_output=True,
        text=True,
        check=False,
    )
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
    nsys = _toolchain.find_nsys()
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


# ---------------------------------------------------------------------------
# CUDA register-pressure blame diagnostics (`gpu_profiler.py blame`)
# ---------------------------------------------------------------------------

HEAVY_CALLEE_MIN_LINES = 12
HEAVY_LOOP_CALLEE_MIN_LINES = 8

_C_COMMENT_STRING_RE = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
)
_PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function '([^']+)'(?:\s+for\s+'([^']+)')?"
)
_PTXAS_FN_PROP_RE = re.compile(r"Function properties for\s+(\S+)")
_PTXAS_USED_EXT_RE = re.compile(
    r"Used\s+(\d+)\s+registers"
    r"(?:.*?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads)?"
)
_PTXAS_STACK_SPILL_EXT_RE = re.compile(
    r"(?:(\d+)\s+bytes\s+stack\s+frame,\s+)?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_SMEM_EXT_RE = re.compile(r"(\d+)\s+bytes\s+smem")
_PTXAS_LMEM_EXT_RE = re.compile(r"(\d+)\s+bytes\s+lmem")
_PTXAS_CMEM_EXT_RE = re.compile(r"(\d+)\s+bytes\s+cmem")

_CUOBJ_ARCH_LINE_RE = re.compile(r"^\s*arch\s*=\s*(sm_[0-9a-zA-Z]+)\s*$")
_CUOBJ_FUNC_LINE_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:(.*)$")
_CUOBJ_REG_TOKEN_RE = re.compile(r"\bREG:(\d+)")
_CUOBJ_STACK_TOKEN_RE = re.compile(r"\bSTACK:(\d+)")
_CUOBJ_SHARED_TOKEN_RE = re.compile(r"\bSHARED:(\d+)")
_CUOBJ_LOCAL_TOKEN_RE = re.compile(r"\bLOCAL:(\d+)")
_CUOBJ_CONST_TOKEN_RE = re.compile(r"\bCONSTANT(?:\[\d+\])?:(\d+)")

_GLOBAL_KW_RE = re.compile(r"\b__global__\b")
_DEVICE_QUAL_RE = re.compile(
    r"\b(PBRT_HD_NOINLINE|PBRT_D_NOINLINE|PBRT_HD|PBRT_D|"
    r"(?:__host__\s+)?__device__(?:\s+(?:__forceinline__|__noinline__|inline))?)\b"
)
_TEMPLATE_HDR_RE = re.compile(r"template\s*<([^>]*)>\s*$")
_LAUNCH_BOUNDS_KW_RE = re.compile(r"__launch_bounds__\s*\(")
_CALL_SKIP_IDENTS = {
    "if",
    "else",
    "for",
    "while",
    "do",
    "switch",
    "case",
    "return",
    "sizeof",
    "alignof",
    "decltype",
    "static_assert",
    "static_cast",
    "reinterpret_cast",
    "const_cast",
    "dynamic_cast",
    "__launch_bounds__",
    "__syncthreads",
    "__syncwarp",
    "__threadfence",
    "__threadfence_block",
    "__ldg",
    "__ldcg",
    "__stcg",
    "__shfl_sync",
    "__shfl_down_sync",
    "__ballot_sync",
    "__match_any_sync",
    "__popc",
    "__ffs",
    "__clz",
    "atomicAdd",
    "atomicMin",
    "atomicMax",
    "atomicCAS",
    "atomicExch",
    "make_float2",
    "make_float3",
    "make_float4",
    "make_int2",
    "make_int3",
    "make_int4",
    "make_uint2",
    "make_uint3",
    "make_uint4",
    "make_uchar4",
    "fminf",
    "fmaxf",
    "fabsf",
    "sqrtf",
    "rsqrtf",
    "sinf",
    "cosf",
    "tanf",
    "acosf",
    "asinf",
    "atan2f",
    "expf",
    "exp2f",
    "logf",
    "log2f",
    "powf",
    "fmaf",
    "floorf",
    "ceilf",
    "copysignf",
    "isnan",
    "isinf",
    "isfinite",
    "min",
    "max",
    "abs",
    "printf",
}
_OPTIX_ENTRY_PREFIXES = (
    "__raygen__",
    "__closesthit__",
    "__anyhit__",
    "__miss__",
    "__intersection__",
    "__direct_callable__",
    "__continuation_callable__",
)


@dataclass(slots=True)
class DeviceFunctionInfo:
    name: str
    file: str
    line: int
    qualifier: str
    is_noinline: bool
    body_lines: int
    non_empty_lines: int
    has_loops: bool
    branch_count: int

    @property
    def is_heavy(self) -> bool:
        return self.non_empty_lines >= HEAVY_CALLEE_MIN_LINES or (
            self.has_loops and self.non_empty_lines >= HEAVY_LOOP_CALLEE_MIN_LINES
        )


@dataclass(slots=True)
class KernelSourceInfo:
    name: str
    file: str
    line: int
    tpb_expr: str | None = None
    min_blocks_expr: str | None = None
    template_params: list[str] = field(default_factory=list)
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(slots=True)
class CudaSourceIndex:
    kernels: dict[str, KernelSourceInfo] = field(default_factory=dict)
    device_functions: dict[str, list[DeviceFunctionInfo]] = field(default_factory=dict)


def _strip_c_comments_and_strings(text: str) -> str:
    return _C_COMMENT_STRING_RE.sub(
        lambda m: re.sub(r"[^\n]", " ", m.group(0)),
        text,
    )


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(text)
    for i in range(open_idx, n):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _compute_sm86_reg_ceiling(tpb: int, min_blks: int) -> int:
    warps = max(1, ((tpb + 31) // 32) * max(1, min_blks))
    regs_per_warp = 65536 // warps
    return min(255, ((regs_per_warp // 32) // 8) * 8)


def _extract_itanium_template_ints(symbol: str) -> list[int | None]:
    s = symbol.strip()
    if not s.startswith("_Z"):
        return []
    idx = 3 if s.startswith("_ZN") else 2
    last_vals: list[int | None] = []
    while idx < len(s) and s[idx] != "E":
        if s[idx] == "I":
            idx += 1
            vals: list[int | None] = []
            depth = 1
            while idx < len(s) and depth > 0:
                ch = s[idx]
                if ch == "E":
                    depth -= 1
                    idx += 1
                    continue
                if ch == "I":
                    depth += 1
                    idx += 1
                    continue
                if depth == 1 and ch == "L":
                    m_lit = re.match(r"L([bijlmsxy])(n?)(\d+)E", s[idx:])
                    if m_lit:
                        val = int(m_lit.group(3))
                        if m_lit.group(2) == "n":
                            val = -val
                        vals.append(val)
                        idx += len(m_lit.group(0))
                        continue
                idx += 1
            last_vals = vals
            continue
        m = re.match(r"(\d+)", s[idx:])
        if not m:
            break
        length = int(m.group(1))
        idx += len(m.group(1)) + length
    return last_vals


def _parse_template_param_names(params_raw: str) -> list[str]:
    names: list[str] = []
    for part in params_raw.split(","):
        cleaned = part.split("=", 1)[0].strip()
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", cleaned)
        if m:
            names.append(m.group(1))
    return names


def _eval_simple_lb_expr(expr: str, bindings: dict[str, int]) -> int | None:
    s = expr.strip()
    if re.fullmatch(r"\d+", s):
        return int(s)
    if s in bindings:
        return bindings[s]
    m_tern = re.fullmatch(
        r"(!?)\s*([A-Za-z_][A-Za-z0-9_]*)\s*\?\s*(\d+)\s*:\s*(\d+)", s
    )
    if m_tern:
        neg, var, a_s, b_s = m_tern.groups()
        if var in bindings:
            cond = bool(bindings[var])
            if neg == "!":
                cond = not cond
            return int(a_s) if cond else int(b_s)
    return None


def _resolve_kernel_launch_bounds(
    info: KernelSourceInfo | None,
    symbol: str,
) -> tuple[int, int, int] | None:
    if info is None or not info.tpb_expr:
        return None
    tpl_vals = _extract_itanium_template_ints(symbol)
    bindings: dict[str, int] = {}
    for pname, pval in zip(info.template_params, tpl_vals):
        if pval is not None:
            bindings[pname] = pval
    tpb = _eval_simple_lb_expr(info.tpb_expr, bindings)
    if tpb is None or tpb <= 0:
        return None
    if info.min_blocks_expr is None:
        min_blks = 1
    else:
        min_blks = _eval_simple_lb_expr(info.min_blocks_expr, bindings)
        if min_blks is None or min_blks <= 0:
            return None
    return (tpb, min_blks, _compute_sm86_reg_ceiling(tpb, min_blks))


def _extract_body_calls_with_loop_depth(
    body: str,
    body_start_line: int,
) -> dict[str, dict[str, Any]]:
    """Scan a comment/string-stripped C++/CUDA function body for calls and loop depth."""
    calls: dict[str, dict[str, Any]] = {}
    n = len(body)
    i = 0
    line_no = body_start_line
    brace_depth = 0
    loop_stack: list[tuple[int, bool]] = []
    pending_loop_stmt = 0
    pending_is_do = False
    skip_next_while = False

    def skip_ws_and_count_lines(pos: int) -> tuple[int, int]:
        added = 0
        while pos < n and body[pos].isspace():
            if body[pos] == "\n":
                added += 1
            pos += 1
        return pos, added

    while i < n:
        ch = body[i]
        if ch == "\n":
            line_no += 1
            i += 1
            continue
        if ch == "{":
            brace_depth += 1
            if pending_loop_stmt > 0:
                for idx_l in range(pending_loop_stmt):
                    is_do = pending_is_do and (idx_l == pending_loop_stmt - 1)
                    loop_stack.append((brace_depth, is_do))
                pending_loop_stmt = 0
                pending_is_do = False
            i += 1
            continue
        if ch == "}":
            while loop_stack and loop_stack[-1][0] == brace_depth:
                _, popped_do = loop_stack.pop()
                if popped_do:
                    skip_next_while = True
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == ";":
            if pending_loop_stmt > 0:
                pending_loop_stmt = 0
                pending_is_do = False
            skip_next_while = False
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (body[i].isalnum() or body[i] == "_"):
                i += 1
            ident = body[start:i]

            if ident == "do":
                pending_loop_stmt += 1
                pending_is_do = True
                continue
            if ident in ("for", "while"):
                j, nl = skip_ws_and_count_lines(i)
                if j < n and body[j] == "(":
                    end_paren = _find_matching_delim(body, j, "(", ")")
                    if end_paren != -1:
                        line_no += nl + body[j : end_paren + 1].count("\n")
                        i = end_paren + 1
                        if ident == "while" and skip_next_while:
                            skip_next_while = False
                        else:
                            pending_loop_stmt += 1
                            pending_is_do = False
                        continue
                continue

            if ident in _CALL_SKIP_IDENTS:
                continue

            # Ignore member accesses like obj.foo() or ptr->foo(), while keeping ns::foo().
            prev = start - 1
            while prev >= 0 and body[prev] in " \t":
                prev -= 1
            if prev >= 0 and body[prev] == ".":
                continue
            if prev >= 1 and body[prev - 1 : prev + 1] == "->":
                continue

            j, _ = skip_ws_and_count_lines(i)
            if j < n and body[j] == "<":
                # Check for template call `Ident<...>(...)` vs less-than comparison.
                ang_end = _find_matching_delim(body, j, "<", ">")
                if ang_end != -1 and ";" not in body[j:ang_end] and "{" not in body[j:ang_end]:
                    j2, _ = skip_ws_and_count_lines(ang_end + 1)
                    if j2 < n and body[j2] == "(":
                        j = j2
            if j < n and body[j] == "(":
                cur_depth = len(loop_stack) + pending_loop_stmt
                rec = calls.get(ident)
                if rec is None:
                    rec = {
                        "call_count": 0,
                        "in_loop": False,
                        "max_loop_depth": 0,
                        "call_lines": [],
                    }
                    calls[ident] = rec
                rec["call_count"] += 1
                if cur_depth > 0:
                    rec["in_loop"] = True
                    if cur_depth > rec["max_loop_depth"]:
                        rec["max_loop_depth"] = cur_depth
                if line_no not in rec["call_lines"] and len(rec["call_lines"]) < 10:
                    rec["call_lines"].append(line_no)
            continue
        i += 1
    return calls


def _extract_func_name_before_paren(sig_prefix: str) -> str | None:
    cleaned = sig_prefix.strip()
    if not cleaned or "operator" in cleaned:
        return None
    # Remove trailing template argument list on specialization if any.
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", cleaned)
    return m.group(1) if m else None


def scan_cuda_source_index(root: Path) -> CudaSourceIndex:
    """Scan src/ for __global__ kernels, __launch_bounds__, and PBRT_HD/PBRT_D callees."""
    index = CudaSourceIndex()
    src_dir = root / "src"
    if not src_dir.is_dir():
        return index

    exts = {".cu", ".cuh", ".hpp", ".h"}
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        if "__global__" not in raw and "PBRT_HD" not in raw and "PBRT_D" not in raw and "__device__" not in raw:
            continue
        code = _strip_c_comments_and_strings(raw)
        rel = path.relative_to(root).as_posix()
        n = len(code)

        # 1. Scan __global__ kernels
        for m in _GLOBAL_KW_RE.finditer(code):
            line_start = code.rfind("\n", 0, m.start()) + 1
            if code[line_start : m.start()].lstrip().startswith("#"):
                continue

            prefix_window_start = max(0, m.start() - 320)
            prefix_chunk = code[prefix_window_start : m.start()]
            # Restrict template lookup to text after last ';' or '}' or '{'
            last_sep = max(prefix_chunk.rfind(";"), prefix_chunk.rfind("}"), prefix_chunk.rfind("{"))
            if last_sep != -1:
                prefix_chunk = prefix_chunk[last_sep + 1 :]
            # Strip trailing extern "C" (quotes were blanked)
            prefix_trim = re.sub(r"\bextern\s+$", "", prefix_chunk.rstrip()).rstrip()
            m_tpl = _TEMPLATE_HDR_RE.search(prefix_trim)
            tpl_params = _parse_template_param_names(m_tpl.group(1)) if m_tpl else []

            pos = m.end()
            while pos < n and code[pos].isspace():
                pos += 1

            tpb_expr: str | None = None
            min_blks_expr: str | None = None
            m_lb = _LAUNCH_BOUNDS_KW_RE.match(code, pos)
            if m_lb:
                open_lb = m_lb.end() - 1
                close_lb = _find_matching_delim(code, open_lb, "(", ")")
                if close_lb != -1:
                    lb_inner = code[open_lb + 1 : close_lb]
                    lb_parts = [p.strip() for p in lb_inner.split(",", 1)]
                    if lb_parts and lb_parts[0]:
                        tpb_expr = lb_parts[0]
                    if len(lb_parts) > 1 and lb_parts[1]:
                        min_blks_expr = lb_parts[1]
                    pos = close_lb + 1

            # Find '(' of kernel parameter list
            sig_end = pos
            while sig_end < n and code[sig_end] not in "(;{}":
                sig_end += 1
            if sig_end >= n or code[sig_end] != "(":
                continue
            kname = _extract_func_name_before_paren(code[pos:sig_end])
            if not kname:
                continue
            close_paren = _find_matching_delim(code, sig_end, "(", ")")
            if close_paren == -1:
                continue
            body_open = close_paren + 1
            while body_open < n and code[body_open].isspace():
                body_open += 1
            if body_open >= n or code[body_open] != "{":
                continue
            body_close = _find_matching_delim(code, body_open, "{", "}")
            if body_close == -1:
                continue

            line_no = code.count("\n", 0, m.start()) + 1
            body_start_line = code.count("\n", 0, body_open) + 1
            body_text = code[body_open + 1 : body_close]
            calls = _extract_body_calls_with_loop_depth(body_text, body_start_line)
            index.kernels[kname] = KernelSourceInfo(
                name=kname,
                file=rel,
                line=line_no,
                tpb_expr=tpb_expr,
                min_blocks_expr=min_blks_expr,
                template_params=tpl_params,
                calls=calls,
            )

        # 2. Scan PBRT_HD / PBRT_D / PBRT_HD_NOINLINE / PBRT_D_NOINLINE / __device__ functions
        for m in _DEVICE_QUAL_RE.finditer(code):
            line_start = code.rfind("\n", 0, m.start()) + 1
            line_prefix = code[line_start : m.start()]
            if line_prefix.lstrip().startswith("#"):
                continue
            if "__global__" in line_prefix:
                continue

            qual = re.sub(r"\s+", " ", m.group(1)).strip()
            pos = m.end()
            # Scan forward to parameter '(' skipping template angle brackets
            sig_end = pos
            angle_depth = 0
            limit = min(n, pos + 400)
            while sig_end < limit:
                ch = code[sig_end]
                if ch == "<":
                    angle_depth += 1
                elif ch == ">" and angle_depth > 0:
                    angle_depth -= 1
                elif angle_depth == 0 and ch in "(;{}":
                    break
                sig_end += 1
            if sig_end >= limit or code[sig_end] != "(":
                continue
            fname = _extract_func_name_before_paren(code[pos:sig_end])
            if not fname or fname in _CALL_SKIP_IDENTS:
                continue
            close_paren = _find_matching_delim(code, sig_end, "(", ")")
            if close_paren == -1:
                continue

            # Advance past const / noexcept / trailing return / member initializer list to '{' or ';'
            scan = close_paren + 1
            body_open = -1
            scan_limit = min(n, close_paren + 300)
            while scan < scan_limit:
                ch = code[scan]
                if ch == "{":
                    body_open = scan
                    break
                if ch == ";":
                    break
                scan += 1
            if body_open == -1:
                continue
            body_close = _find_matching_delim(code, body_open, "{", "}")
            if body_close == -1:
                continue

            line_no = code.count("\n", 0, m.start()) + 1
            body_text = code[body_open + 1 : body_close]
            body_lines_list = body_text.splitlines()
            body_lines = max(1, body_text.count("\n") + 1)
            non_empty_lines = sum(1 for ln in body_lines_list if ln.strip())
            has_loops = bool(re.search(r"\b(?:for|while|do)\b", body_text))
            branch_count = len(re.findall(r"\b(?:if|switch|case)\b", body_text))
            is_noinline = ("NOINLINE" in qual) or ("__noinline__" in qual)

            info = DeviceFunctionInfo(
                name=fname,
                file=rel,
                line=line_no,
                qualifier=qual,
                is_noinline=is_noinline,
                body_lines=body_lines,
                non_empty_lines=non_empty_lines,
                has_loops=has_loops,
                branch_count=branch_count,
            )
            index.device_functions.setdefault(fname, []).append(info)

    return index


def parse_ptxas_blame_log(
    text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse ptxas -v output into (entry_kernels, abi_device_functions)."""
    entries_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    dev_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    cur_entry: str | None = None
    cur_arch: str = "unknown"
    cur_prop_fn: str | None = None
    pending_entry_props: tuple[int, int, int] | None = None
    cur_abi_callees: list[str] = []

    for line in text.splitlines():
        m_fn = _PTXAS_ENTRY_RE.search(line)
        if m_fn:
            cur_entry = m_fn.group(1)
            cur_arch = m_fn.group(2) or "unknown"
            cur_prop_fn = cur_entry
            pending_entry_props = None
            cur_abi_callees = []
            continue

        m_prop = _PTXAS_FN_PROP_RE.search(line)
        if m_prop:
            cur_prop_fn = m_prop.group(1)
            continue

        m_us = _PTXAS_USED_EXT_RE.search(line)
        if m_us and cur_entry is not None:
            regs = int(m_us.group(1))
            if m_us.group(2) is not None and m_us.group(3) is not None:
                spill_stores = int(m_us.group(2))
                spill_loads = int(m_us.group(3))
                stack_bytes = pending_entry_props[0] if pending_entry_props else 0
            elif pending_entry_props is not None:
                stack_bytes, spill_stores, spill_loads = pending_entry_props
            else:
                stack_bytes = spill_stores = spill_loads = 0

            m_sm = _PTXAS_SMEM_EXT_RE.search(line)
            m_lm = _PTXAS_LMEM_EXT_RE.search(line)
            m_cm = _PTXAS_CMEM_EXT_RE.findall(line)
            local_bytes = int(m_lm.group(1)) if m_lm else 0
            short_name = _display_short_name(cur_entry)

            entries_by_key[(cur_entry, cur_arch)] = {
                "arch": cur_arch,
                "kernel": short_name,
                "name": short_name,
                "symbol": cur_entry,
                "kind": "kernel",
                "registers": regs,
                "stack_bytes": stack_bytes,
                "local_bytes": local_bytes,
                "spill_stores": spill_stores,
                "spill_loads": spill_loads,
                "smem_bytes": int(m_sm.group(1)) if m_sm else 0,
                "cmem_bytes": sum(int(x) for x in m_cm),
                "abi_callees": list(dict.fromkeys(cur_abi_callees)),
                "_has_exact_spills": True,
                **estimate_ampere_occupancy(regs),
            }
            pending_entry_props = None
            cur_abi_callees = []
            continue

        m_st = _PTXAS_STACK_SPILL_EXT_RE.search(line)
        if m_st:
            stack_b = int(m_st.group(1)) if m_st.group(1) is not None else 0
            spill_stores = int(m_st.group(2))
            spill_loads = int(m_st.group(3))
            if cur_prop_fn is None or cur_prop_fn == cur_entry:
                pending_entry_props = (stack_b, spill_stores, spill_loads)
            else:
                dev_sym = cur_prop_fn
                dev_short = _display_short_name(dev_sym)
                if cur_entry is not None:
                    cur_abi_callees.append(dev_short)
                key = (dev_sym, cur_arch)
                rec = dev_by_key.get(key)
                caller_short = _display_short_name(cur_entry) if cur_entry else None
                if rec is None:
                    rec = {
                        "arch": cur_arch,
                        "kernel": dev_short,
                        "name": dev_short,
                        "symbol": dev_sym,
                        "kind": "device_function",
                        "registers": 0,
                        "stack_bytes": stack_b,
                        "local_bytes": 0,
                        "spill_stores": spill_stores,
                        "spill_loads": spill_loads,
                        "smem_bytes": 0,
                        "cmem_bytes": 0,
                        "called_by_kernels": [],
                        "_has_exact_spills": True,
                        **estimate_ampere_occupancy(0),
                    }
                    dev_by_key[key] = rec
                else:
                    rec["stack_bytes"] = max(rec["stack_bytes"], stack_b)
                    rec["spill_stores"] = max(rec["spill_stores"], spill_stores)
                    rec["spill_loads"] = max(rec["spill_loads"], spill_loads)
                if caller_short and caller_short not in rec["called_by_kernels"]:
                    rec["called_by_kernels"].append(caller_short)

    # Remove any symbol from dev_by_key that was also compiled as an entry function
    entry_syms = {sym for sym, _ in entries_by_key}
    dev_list = [v for (sym, _), v in dev_by_key.items() if sym not in entry_syms]
    return list(entries_by_key.values()), dev_list


def parse_cuobjdump_resource_usage(text: str) -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-resource-usage` for all kernels and device functions."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    cur_arch = "unknown"
    cur_sym: str | None = None
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_sym, cur_buf
        if cur_sym is None or not cur_buf:
            cur_sym = None
            cur_buf = []
            return
        joined = " ".join(cur_buf)
        if "REG:" not in joined and "STACK:" not in joined and "LOCAL:" not in joined:
            cur_sym = None
            cur_buf = []
            return
        m_reg = _CUOBJ_REG_TOKEN_RE.search(joined)
        m_stk = _CUOBJ_STACK_TOKEN_RE.search(joined)
        m_shm = _CUOBJ_SHARED_TOKEN_RE.search(joined)
        m_loc = _CUOBJ_LOCAL_TOKEN_RE.search(joined)
        regs = int(m_reg.group(1)) if m_reg else 0
        stack_b = int(m_stk.group(1)) if m_stk else 0
        smem_b = int(m_shm.group(1)) if m_shm else 0
        local_b = int(m_loc.group(1)) if m_loc else 0
        cmem_b = sum(int(x) for x in _CUOBJ_CONST_TOKEN_RE.findall(joined))
        short_name = _display_short_name(cur_sym)
        by_key[(cur_sym, cur_arch)] = {
            "arch": cur_arch,
            "kernel": short_name,
            "name": short_name,
            "symbol": cur_sym,
            "registers": regs,
            "stack_bytes": stack_b,
            "local_bytes": local_b,
            "spill_stores": local_b,
            "spill_loads": local_b,
            "smem_bytes": smem_b,
            "cmem_bytes": cmem_b,
            "_has_exact_spills": False,
            **estimate_ampere_occupancy(regs),
        }
        cur_sym = None
        cur_buf = []

    for line in text.splitlines():
        m_arch = _CUOBJ_ARCH_LINE_RE.match(line)
        if m_arch:
            flush()
            cur_arch = m_arch.group(1)
            continue
        stripped = line.strip()
        if not stripped:
            if cur_sym is not None and cur_buf:
                flush()
            continue
        if stripped.startswith("Fatbin ") or stripped.startswith("Resource usage:") or stripped.startswith("Common:"):
            flush()
            continue
        m_fn = _CUOBJ_FUNC_LINE_RE.match(line)
        if m_fn:
            flush()
            cur_sym = m_fn.group(1)
            tail = m_fn.group(2).strip()
            if tail:
                cur_buf.append(tail)
            continue
        if cur_sym is not None:
            cur_buf.append(stripped)

    flush()
    return list(by_key.values())


def run_cuobjdump_resource_usage_text(exe_path: Path) -> tuple[str | None, str | None]:
    if not exe_path.exists():
        return None, f"Binary not found for cuobjdump: {exe_path}"
    cuobj = _toolchain.find_cuobjdump()
    if not cuobj:
        return None, "cuobjdump executable not found."
    proc = subprocess.run(
        [cuobj, "--dump-resource-usage", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None, f"cuobjdump --dump-resource-usage failed (exit {proc.returncode}) on '{exe_path}'"
    return proc.stdout + "\n" + proc.stderr, None


def run_cuobjdump_resource_usage(exe_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    text, err = run_cuobjdump_resource_usage_text(exe_path)
    if err is not None or text is None:
        return [], err
    return parse_cuobjdump_resource_usage(text), None


_ANON_NS_RE = re.compile(r"_GLOBAL__N_[^:(\s]*")


def _normalize_anon_namespace(name: str) -> str:
    return _ANON_NS_RE.sub("(anon)", name)


def _display_short_name(symbol: str) -> str:
    return _normalize_anon_namespace(demangle_short_name(symbol))


def _is_zero_cost_device_fn(entry: dict[str, Any]) -> bool:
    return (
        int(entry.get("registers", 0)) == 0
        and int(entry.get("stack_bytes", 0)) == 0
        and int(entry.get("local_bytes", 0)) == 0
        and int(entry.get("spill_stores", 0)) == 0
        and int(entry.get("spill_loads", 0)) == 0
    )


def _select_displayed_device_functions(
    filtered_dev_fns: list[dict[str, Any]],
    top_n: int,
) -> tuple[list[dict[str, Any]], int]:
    nonzero = [d for d in filtered_dev_fns if not _is_zero_cost_device_fn(d)]
    hidden_zero_cost = len(filtered_dev_fns) - len(nonzero)
    shown = nonzero[:top_n] if top_n > 0 else nonzero
    return shown, hidden_zero_cost


def _format_top_device_functions(res: dict[str, Any]) -> list[str]:
    raw_dev_fns = res.get("device_functions", [])
    dev_fns = [d for d in raw_dev_fns if not _is_zero_cost_device_fn(d)]
    total_dev = int(res.get("total_device_function_count", len(raw_dev_fns)))
    omitted_zero = int(
        res.get("zero_cost_device_function_count", max(0, len(raw_dev_fns) - len(dev_fns)))
    )
    if not dev_fns and total_dev == 0:
        return []
    lines = ["", "Top Device Functions:"]
    if not dev_fns:
        count = omitted_zero if omitted_zero > 0 else total_dev
        lines.append(
            f"  (none with non-zero registers, stack, or spills; {count} zero-cost omitted)"
        )
        return lines
    lines.append(
        f"  {'Device Function':44s} {'REG':>4s} {'STK':>6s} {'LOC':>5s} {'Spill':>7s} {'SMEM':>6s} {'CMEM':>6s}"
    )
    for d in dev_fns:
        name = _normalize_anon_namespace(str(d["name"]))
        spill = int(d["spill_stores"]) + int(d["spill_loads"])
        lines.append(
            f"  {name[:44]:44s} {d['registers']:4d} {d['stack_bytes']:6d} "
            f"{d['local_bytes']:5d} {spill:7d} {d['smem_bytes']:6d} {d['cmem_bytes']:6d}"
        )
    if omitted_zero > 0:
        lines.append(f"  ({omitted_zero} zero-cost device function(s) omitted)")
    return lines


def _looks_like_kernel_name(base_name: str) -> bool:
    if base_name.startswith(_OPTIX_ENTRY_PREFIXES):
        return True
    return "kernel" in base_name.lower()


def _compare_blame_entries(
    current: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    base_by_sym = {b["symbol"]: b for b in baseline if b.get("symbol")}
    base_by_name = {b.get("kernel", b.get("name", "")): b for b in baseline}
    matched_base_ids: set[int] = set()
    added: list[str] = []
    deltas: list[dict[str, Any]] = []

    for cur in current:
        cname = cur.get("kernel", cur.get("name", ""))
        b = base_by_sym.get(cur.get("symbol", "")) or base_by_name.get(cname)
        if b is None:
            added.append(cname)
            continue
        matched_base_ids.add(id(b))
        reg_before = int(b.get("registers", 0))
        reg_after = int(cur.get("registers", 0))
        d_reg = reg_after - reg_before

        stk_before = int(b.get("stack_bytes", 0))
        stk_after = int(cur.get("stack_bytes", 0))
        d_stk = stk_after - stk_before

        loc_before = int(b.get("local_bytes", 0))
        loc_after = int(cur.get("local_bytes", 0))
        d_loc = loc_after - loc_before

        spill_before = int(b.get("spill_stores", 0)) + int(b.get("spill_loads", 0))
        spill_after = int(cur.get("spill_stores", 0)) + int(cur.get("spill_loads", 0))
        d_spill = spill_after - spill_before

        occ_before = float(b.get("occupancy_pct", 0.0))
        occ_after = float(cur.get("occupancy_pct", 0.0))
        d_occ = round(occ_after - occ_before, 1)

        if d_reg != 0 or d_stk != 0 or d_loc != 0 or d_spill != 0 or d_occ != 0.0:
            regressed = bool(
                d_spill > 0 or d_occ < 0.0 or d_reg > 0 or d_stk > 0 or d_loc > 0
            )
            entry: dict[str, Any] = {
                "kernel": cname,
                "reg_before": reg_before,
                "reg_after": reg_after,
                "reg_delta": d_reg,
                "stack_before": stk_before,
                "stack_after": stk_after,
                "stack_delta": d_stk,
                "local_before": loc_before,
                "local_after": loc_after,
                "local_delta": d_loc,
                "spill_before": spill_before,
                "spill_after": spill_after,
                "spill_delta": d_spill,
                "occ_before": occ_before,
                "occ_after": occ_after,
                "occ_delta": d_occ,
                "regressed": regressed,
            }
            if b.get("reg_headroom") is not None and cur.get("reg_headroom") is not None:
                hb = int(b["reg_headroom"])
                ha = int(cur["reg_headroom"])
                entry["headroom_before"] = hb
                entry["headroom_after"] = ha
                entry["headroom_delta"] = ha - hb
            deltas.append(entry)

    removed = sorted(
        b.get("kernel", b.get("name", ""))
        for b in baseline
        if id(b) not in matched_base_ids
    )
    deltas.sort(
        key=lambda d: (
            -d["spill_delta"],
            d["occ_delta"],
            -d["reg_delta"],
            -d["stack_delta"],
            -d["local_delta"],
            d["kernel"],
        )
    )
    regressions = [d for d in deltas if d["regressed"]]
    return deltas, regressions, sorted(added), removed


def _build_callee_hints_for_kernel(
    k_info: KernelSourceInfo | None,
    src_index: CudaSourceIndex,
    dev_fn_by_base: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (flagged_heavy_loop_callees, all_inline_callee_hints, noinline_callees)."""
    if k_info is None:
        return [], [], []

    inline_hints: list[dict[str, Any]] = []
    noinline_callees: list[dict[str, Any]] = []

    for callee_name, call_meta in k_info.calls.items():
        defs = src_index.device_functions.get(callee_name)
        if not defs:
            continue
        inline_defs = [d for d in defs if not d.is_noinline]
        noinline_defs = [d for d in defs if d.is_noinline]

        if inline_defs:
            heaviest = max(inline_defs, key=lambda d: (d.non_empty_lines, d.body_lines))
            in_loop = bool(call_meta["in_loop"])
            flagged = bool(in_loop and heaviest.is_heavy)
            suggested = (
                "PBRT_HD_NOINLINE"
                if heaviest.qualifier.startswith("PBRT_HD")
                else "PBRT_D_NOINLINE"
            )
            call_lines = call_meta["call_lines"]
            line_hint = f"L{call_lines[0]}" if call_lines else "?"
            if flagged:
                reason = (
                    f"Invoked inside loop body (depth {call_meta['max_loop_depth']}) at {line_hint}; "
                    f"{heaviest.non_empty_lines} lines with {heaviest.qualifier} (forced inline) - "
                    f"consider {suggested}"
                )
            elif heaviest.is_heavy:
                reason = (
                    f"Heavy inline callee ({heaviest.non_empty_lines} lines, {heaviest.qualifier}) "
                    f"invoked at {line_hint} - consider {suggested}"
                )
            else:
                reason = (
                    f"Inline callee ({heaviest.non_empty_lines} lines, {heaviest.qualifier}) "
                    f"invoked at {line_hint}"
                )
            if flagged or heaviest.is_heavy or in_loop:
                inline_hints.append(
                    {
                        "callee": callee_name,
                        "qualifier": heaviest.qualifier,
                        "file": heaviest.file,
                        "line": heaviest.line,
                        "body_lines": heaviest.body_lines,
                        "non_empty_lines": heaviest.non_empty_lines,
                        "callee_has_loops": heaviest.has_loops,
                        "in_loop": in_loop,
                        "loop_depth": int(call_meta["max_loop_depth"]),
                        "call_count": int(call_meta["call_count"]),
                        "call_lines": call_lines,
                        "is_heavy": heaviest.is_heavy,
                        "lacks_noinline": True,
                        "flagged_heavy_loop_callee": flagged,
                        "suggested_qualifier": suggested,
                        "reason": reason,
                    }
                )
        elif noinline_defs:
            heaviest = max(noinline_defs, key=lambda d: (d.non_empty_lines, d.body_lines))
            measured = dev_fn_by_base.get(callee_name)
            item: dict[str, Any] = {
                "callee": callee_name,
                "qualifier": heaviest.qualifier,
                "file": heaviest.file,
                "line": heaviest.line,
                "in_loop": bool(call_meta["in_loop"]),
                "call_count": int(call_meta["call_count"]),
            }
            if measured is not None:
                item["registers"] = measured["registers"]
                item["stack_bytes"] = measured["stack_bytes"]
                item["local_bytes"] = measured["local_bytes"]
            noinline_callees.append(item)

    inline_hints.sort(
        key=lambda h: (
            not h["flagged_heavy_loop_callee"],
            not h["is_heavy"],
            not h["in_loop"],
            -h["non_empty_lines"],
            h["callee"],
        )
    )
    noinline_callees.sort(
        key=lambda c: (-int(c.get("stack_bytes", 0)), -int(c.get("registers", 0)), c["callee"])
    )
    flagged_loop = [h for h in inline_hints if h["flagged_heavy_loop_callee"]]
    return flagged_loop, inline_hints, noinline_callees


def _collect_and_merge_blame_records(
    ptxas_text: str | None,
    cuobjdump_texts: list[tuple[str, str]] | None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], set[str], set[str], list[str]]:
    ptxas_kernels: list[dict[str, Any]] = []
    ptxas_dev_fns: list[dict[str, Any]] = []
    cuobj_entries: list[dict[str, Any]] = []
    sources_used: list[str] = []

    if ptxas_text:
        pk, pd = parse_ptxas_blame_log(ptxas_text)
        if pk or pd:
            ptxas_kernels.extend(pk)
            ptxas_dev_fns.extend(pd)
            sources_used.append("ptxas_log")
        else:
            fallback_cuobj = parse_cuobjdump_resource_usage(ptxas_text)
            if fallback_cuobj:
                cuobj_entries.extend(fallback_cuobj)
                sources_used.append("cuobjdump_log")

    if cuobjdump_texts:
        for _label, ctext in cuobjdump_texts:
            parsed = parse_cuobjdump_resource_usage(ctext)
            if parsed:
                cuobj_entries.extend(parsed)
                if "cuobjdump" not in sources_used:
                    sources_used.append("cuobjdump")

    ptxas_entry_syms = {k["symbol"] for k in ptxas_kernels}
    ptxas_dev_syms = {d["symbol"] for d in ptxas_dev_fns}

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    by_sym_index: dict[str, tuple[str, str]] = {}

    for rec in (*ptxas_kernels, *ptxas_dev_fns):
        key = (rec["symbol"], rec.get("arch", "unknown"))
        merged[key] = dict(rec)
        by_sym_index[rec["symbol"]] = key

    for rec in cuobj_entries:
        sym = rec["symbol"]
        arch = rec.get("arch", "unknown")
        key = (sym, arch)
        existing_key = key if key in merged else by_sym_index.get(sym)
        if existing_key is not None:
            ex = merged[existing_key]
            if ex.get("arch", "unknown") == "unknown" and arch != "unknown":
                ex["arch"] = arch
            if ex["registers"] == 0 and rec["registers"] > 0:
                ex["registers"] = rec["registers"]
                ex.update(estimate_ampere_occupancy(ex["registers"]))
            ex["stack_bytes"] = max(int(ex["stack_bytes"]), int(rec["stack_bytes"]))
            ex["local_bytes"] = max(int(ex["local_bytes"]), int(rec["local_bytes"]))
            ex["smem_bytes"] = max(int(ex["smem_bytes"]), int(rec["smem_bytes"]))
            ex["cmem_bytes"] = max(int(ex["cmem_bytes"]), int(rec["cmem_bytes"]))
            if not ex.get("_has_exact_spills"):
                ex["spill_stores"] = max(int(ex["spill_stores"]), int(rec["spill_stores"]))
                ex["spill_loads"] = max(int(ex["spill_loads"]), int(rec["spill_loads"]))
        else:
            merged[key] = dict(rec)
            by_sym_index[sym] = key

    return merged, ptxas_entry_syms, ptxas_dev_syms, sources_used


def _classify_blame_records(
    merged: dict[tuple[str, str], dict[str, Any]],
    ptxas_entry_syms: set[str],
    ptxas_dev_syms: set[str],
    src_index: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    provisional_kinds: dict[tuple[str, str], str | None] = {}
    any_kernel_known = False
    for key, rec in merged.items():
        sym = rec["symbol"]
        base = demangle_kernel_base(sym)
        if rec.get("kind") == "kernel" or sym in ptxas_entry_syms or base in src_index.kernels:
            provisional_kinds[key] = "kernel"
            any_kernel_known = True
        elif rec.get("kind") == "device_function" or sym in ptxas_dev_syms or base in src_index.device_functions:
            provisional_kinds[key] = "device_function"
        elif _looks_like_kernel_name(base):
            provisional_kinds[key] = "kernel"
            any_kernel_known = True
        else:
            provisional_kinds[key] = None

    all_kernels: list[dict[str, Any]] = []
    all_dev_fns: list[dict[str, Any]] = []
    for key, rec in merged.items():
        rec.pop("_has_exact_spills", None)
        kind = provisional_kinds[key]
        if kind is None:
            kind = "device_function" if any_kernel_known else "kernel"
        rec["kind"] = kind
        rec.setdefault("name", rec["kernel"])
        rec.setdefault("local_bytes", 0)
        rec["has_spills"] = bool(
            int(rec["spill_stores"]) > 0
            or int(rec["spill_loads"]) > 0
            or int(rec["local_bytes"]) > 0
        )
        base = demangle_kernel_base(rec["symbol"])
        if kind == "kernel":
            k_info = src_index.kernels.get(base)
            if k_info is not None:
                rec["source_file"] = k_info.file
                rec["source_line"] = k_info.line
            lb = _resolve_kernel_launch_bounds(k_info, rec["symbol"])
            if lb is not None:
                tpb, min_blks, ceiling = lb
                headroom = ceiling - int(rec["registers"])
                rec["launch_bounds"] = f"({tpb}, {min_blks})"
                rec["launch_bounds_ceiling"] = ceiling
                rec["reg_headroom"] = headroom
                rec["zero_headroom"] = bool(headroom <= 0)
            else:
                rec["zero_headroom"] = False
            rec.setdefault("abi_callees", [])
            all_kernels.append(rec)
        else:
            defs = src_index.device_functions.get(base)
            if defs:
                primary_def = max(defs, key=lambda d: (d.is_noinline, d.non_empty_lines))
                rec["source_file"] = primary_def.file
                rec["source_line"] = primary_def.line
                rec["qualifier"] = primary_def.qualifier
            rec.setdefault("called_by_kernels", [])
            all_dev_fns.append(rec)

    return all_kernels, all_dev_fns


def _attach_kernel_blame_hints(
    all_kernels: list[dict[str, Any]],
    all_dev_fns: list[dict[str, Any]],
    src_index: Any,
    kernel_filter: str | None,
) -> list[dict[str, Any]]:
    dev_fn_by_base = {demangle_kernel_base(d["symbol"]): d for d in all_dev_fns}
    blame_summary: list[dict[str, Any]] = []
    for k in all_kernels:
        base = demangle_kernel_base(k["symbol"])
        k_info = src_index.kernels.get(base)
        flagged_loop, inline_hints, noinline_callees = _build_callee_hints_for_kernel(
            k_info, src_index, dev_fn_by_base
        )
        should_blame = bool(k["has_spills"] or k["zero_headroom"] or kernel_filter is not None)
        k["flagged_heavy_loop_callees"] = flagged_loop if should_blame else []
        k["callee_hints"] = inline_hints[:15] if should_blame else []
        k["noinline_callees"] = noinline_callees

        if k["has_spills"] or k["zero_headroom"]:
            reasons = []
            if k["has_spills"]:
                reasons.append("spills")
            if k["zero_headroom"]:
                reasons.append("zero_headroom")
            blame_summary.append(
                {
                    "kernel": k["kernel"],
                    "reasons": reasons,
                    "registers": k["registers"],
                    "launch_bounds": k.get("launch_bounds"),
                    "launch_bounds_ceiling": k.get("launch_bounds_ceiling"),
                    "reg_headroom": k.get("reg_headroom"),
                    "stack_bytes": k["stack_bytes"],
                    "local_bytes": k["local_bytes"],
                    "spill_stores": k["spill_stores"],
                    "spill_loads": k["spill_loads"],
                    "source_file": k.get("source_file"),
                    "source_line": k.get("source_line"),
                    "flagged_heavy_loop_callees": flagged_loop,
                    "other_heavy_inline_callees": [
                        h for h in inline_hints if h["is_heavy"] and not h["flagged_heavy_loop_callee"]
                    ][:10],
                    "abi_callees": k.get("abi_callees", []),
                }
            )
    return blame_summary


def _sort_blame_results(
    all_kernels: list[dict[str, Any]],
    all_dev_fns: list[dict[str, Any]],
    blame_summary: list[dict[str, Any]],
) -> None:
    def kernel_sort_key(k: dict[str, Any]) -> tuple[Any, ...]:
        spill_total = int(k["spill_stores"]) + int(k["spill_loads"]) + int(k["local_bytes"])
        headroom = k.get("reg_headroom")
        headroom_rank = headroom if headroom is not None else 9999
        return (
            -spill_total,
            0 if k.get("zero_headroom") else 1,
            headroom_rank,
            -int(k["registers"]),
            -int(k["stack_bytes"]),
            k["kernel"],
        )

    def dev_sort_key(d: dict[str, Any]) -> tuple[Any, ...]:
        spill_total = int(d["spill_stores"]) + int(d["spill_loads"]) + int(d["local_bytes"])
        return (-spill_total, -int(d["stack_bytes"]), -int(d["registers"]), d["name"])

    all_kernels.sort(key=kernel_sort_key)
    all_dev_fns.sort(key=dev_sort_key)
    blame_summary.sort(
        key=lambda b: (
            -(int(b["spill_stores"]) + int(b["spill_loads"]) + int(b["local_bytes"])),
            -len(b["flagged_heavy_loop_callees"]),
            -int(b["registers"]),
            b["kernel"],
        )
    )


def _filter_blame_results(
    all_kernels: list[dict[str, Any]],
    all_dev_fns: list[dict[str, Any]],
    blame_summary: list[dict[str, Any]],
    kernel_filter: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not kernel_filter:
        return all_kernels, all_dev_fns, blame_summary
    rx = re.compile(kernel_filter)
    filtered_kernels = [
        k for k in all_kernels if rx.search(k["kernel"]) or rx.search(k["symbol"])
    ]
    matched_abi = {c for k in filtered_kernels for c in k.get("abi_callees", [])}
    filtered_dev_fns = [
        d
        for d in all_dev_fns
        if rx.search(d["name"]) or rx.search(d["symbol"]) or d["name"] in matched_abi
    ]
    filtered_blame_summary = [b for b in blame_summary if rx.search(b["kernel"])]
    return filtered_kernels, filtered_dev_fns, filtered_blame_summary


def analyze_blame(
    *,
    ptxas_text: str | None = None,
    cuobjdump_texts: list[tuple[str, str]] | None = None,
    root: Path = REPO_ROOT,
    kernel_filter: str | None = None,
    top: int = 20,
    baseline_data: dict[str, Any] | None = None,
    baseline_path: str | None = None,
    log_path: str | None = None,
    exe_paths: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full register-pressure blame analysis. Returns (report_dict, full_baseline_dict)."""
    src_index = scan_cuda_source_index(root)
    merged, ptxas_entry_syms, ptxas_dev_syms, sources_used = _collect_and_merge_blame_records(
        ptxas_text, cuobjdump_texts
    )
    all_kernels, all_dev_fns = _classify_blame_records(
        merged, ptxas_entry_syms, ptxas_dev_syms, src_index
    )
    blame_summary = _attach_kernel_blame_hints(
        all_kernels, all_dev_fns, src_index, kernel_filter
    )
    _sort_blame_results(all_kernels, all_dev_fns, blame_summary)

    full_baseline: dict[str, Any] = {
        "source": "+".join(sources_used) if sources_used else "none",
        "kernel_count": len(all_kernels),
        "device_function_count": len(all_dev_fns),
        "kernels": all_kernels,
        "device_functions": all_dev_fns,
    }

    filtered_kernels, filtered_dev_fns, filtered_blame_summary = _filter_blame_results(
        all_kernels, all_dev_fns, blame_summary, kernel_filter
    )

    top_n = int(top)
    shown_kernels = filtered_kernels[:top_n] if top_n > 0 else filtered_kernels
    shown_dev_fns, zero_cost_dev_count = _select_displayed_device_functions(
        filtered_dev_fns, top_n
    )

    spill_kernels = [k for k in filtered_kernels if k["has_spills"]]
    spill_dev_fns = [d for d in filtered_dev_fns if d["has_spills"]]
    zero_headroom = [
        {
            "kernel": k["kernel"],
            "registers": k["registers"],
            "ceiling": k["launch_bounds_ceiling"],
            "launch_bounds": k["launch_bounds"],
            "reg_headroom": k["reg_headroom"],
            "flagged_heavy_loop_callee_count": len(k["flagged_heavy_loop_callees"]),
        }
        for k in filtered_kernels
        if k.get("zero_headroom")
    ]

    report: dict[str, Any] = {
        "source": "+".join(sources_used) if sources_used else "none",
        "log_path": log_path,
        "exe_paths": exe_paths or [],
        "kernel_filter": kernel_filter,
        "total_kernel_count": len(filtered_kernels),
        "kernel_count": len(shown_kernels),
        "total_device_function_count": len(filtered_dev_fns),
        "device_function_count": len(shown_dev_fns),
        "zero_cost_device_function_count": zero_cost_dev_count,
        "spill_kernel_count": len(spill_kernels),
        "spill_device_function_count": len(spill_dev_fns),
        "zero_headroom_count": len(zero_headroom),
        "max_registers": max((int(k["registers"]) for k in filtered_kernels), default=0),
        "max_stack_bytes": max(
            (int(x["stack_bytes"]) for x in (*filtered_kernels, *filtered_dev_fns)),
            default=0,
        ),
        "spills_detected": spill_kernels,
        "zero_headroom_kernels": zero_headroom,
        "kernels": shown_kernels,
        "device_functions": shown_dev_fns,
        "callee_blame_summary": filtered_blame_summary,
    }

    if baseline_data is not None:
        base_kernels = baseline_data.get("kernels", [])
        base_devs = baseline_data.get("device_functions", [])
        k_deltas, k_regs, k_added, k_removed = _compare_blame_entries(
            filtered_kernels, base_kernels
        )
        d_deltas, d_regs, _d_added, _d_removed = _compare_blame_entries(
            filtered_dev_fns, base_devs
        )
        report["comparison"] = {
            "baseline": baseline_path or "<memory>",
            "regression_count": len(k_regs) + len(d_regs),
            "changed_kernels": k_deltas,
            "regressions": k_regs,
            "changed_device_functions": d_deltas,
            "device_function_regressions": d_regs,
            "added_kernels": k_added,
            "removed_kernels": k_removed,
        }

    return report, full_baseline


def format_blame_report(res: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"CUDA Register-Pressure Blame ({res.get('source', 'none')}): "
        f"{res.get('total_kernel_count', 0)} kernels, "
        f"{res.get('total_device_function_count', 0)} device functions, "
        f"{res.get('spill_kernel_count', 0)} spilling kernels, "
        f"{res.get('zero_headroom_count', 0)} zero-headroom kernels, "
        f"max REG={res.get('max_registers', 0)}, max STACK={res.get('max_stack_bytes', 0)} B"
    )
    if res.get("note"):
        lines.append(f"Note: {res['note']}")

    kernels = res.get("kernels", [])
    if kernels:
        lines.append("")
        lines.append("Top Kernels:")
        lines.append(
            f"  {'Kernel':44s} {'REG':>4s} {'Head':>5s} {'Occ%':>5s} {'STK':>6s} {'LOC':>5s} {'Spill':>7s} {'SMEM':>6s} {'CMEM':>6s}"
        )
        for k in kernels:
            hr = str(k["reg_headroom"]) if k.get("reg_headroom") is not None else "-"
            spill = int(k["spill_stores"]) + int(k["spill_loads"])
            kname = _normalize_anon_namespace(str(k["kernel"]))
            lines.append(
                f"  {kname[:44]:44s} {k['registers']:4d} {hr:>5s} {k['occupancy_pct']:5.1f} "
                f"{k['stack_bytes']:6d} {k['local_bytes']:5d} {spill:7d} {k['smem_bytes']:6d} {k['cmem_bytes']:6d}"
            )

    lines.extend(_format_top_device_functions(res))

    blame_items = res.get("callee_blame_summary", [])
    if blame_items:
        lines.append("")
        lines.append("Source-Level Callee Blame (Zero-Headroom / Spilling Kernels):")
        for item in blame_items:
            reasons = ",".join(item.get("reasons", []))
            loc = (
                f" ({item['source_file']}:{item['source_line']})"
                if item.get("source_file")
                else ""
            )
            lines.append(
                f"  * {item['kernel']}{loc} [{reasons}] REG={item['registers']} "
                f"headroom={item.get('reg_headroom')} stack={item['stack_bytes']}B"
            )
            for h in item.get("flagged_heavy_loop_callees", []):
                lines.append(
                    f"      [LOOP-HEAVY] {h['callee']} ({h['file']}:{h['line']}): {h['reason']}"
                )
            for h in item.get("other_heavy_inline_callees", [])[:5]:
                lines.append(
                    f"      [HEAVY]      {h['callee']} ({h['file']}:{h['line']}): {h['reason']}"
                )

    comp = res.get("comparison")
    if comp:
        lines.append("")
        lines.append(
            f"Baseline Comparison vs {comp['baseline']} "
            f"(regressions={comp['regression_count']}):"
        )
        for d in comp.get("changed_kernels", []):
            tag = "REGR" if d["regressed"] else "IMPR"
            lines.append(
                f"  [{tag}] {d['kernel']}: REG {d['reg_before']}->{d['reg_after']} ({d['reg_delta']:+d}), "
                f"STK {d['stack_before']}->{d['stack_after']} ({d['stack_delta']:+d}B), "
                f"SPILL {d['spill_before']}->{d['spill_after']} ({d['spill_delta']:+d}B), "
                f"OCC {d['occ_before']:.1f}%->{d['occ_after']:.1f}% ({d['occ_delta']:+.1f}%)"
            )
    return "\n".join(lines)


def cmd_blame(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root).resolve()
    explicit_log = args.log is not None
    explicit_exe = bool(args.exe)

    ptxas_text: str | None = None
    used_log: str | None = None
    cuobj_texts: list[tuple[str, str]] = []
    used_exes: list[str] = []
    notes: list[str] = []

    if explicit_log:
        lp = Path(args.log)
        used_log = str(lp)
        if lp.exists():
            ptxas_text = lp.read_text(encoding="utf-8", errors="replace")
        else:
            notes.append(f"Build log not found: {lp}")
    elif not explicit_exe:
        default_log = root / "build" / "build.log"
        if default_log.exists():
            used_log = str(default_log)
            ptxas_text = default_log.read_text(encoding="utf-8", errors="replace")

    exe_candidates: list[Path] = []
    if explicit_exe:
        exe_candidates = [Path(e) for e in args.exe]
    elif not explicit_log:
        default_exe = _toolchain.default_momonga_exe(root)
        if default_exe.exists():
            exe_candidates = [default_exe]

    for ep in exe_candidates:
        ctext, err = run_cuobjdump_resource_usage_text(ep)
        if err is not None or ctext is None:
            notes.append(err or f"cuobjdump failed on {ep}")
            continue
        cuobj_texts.append((ep.name, ctext))
        used_exes.append(str(ep))

    baseline_data: dict[str, Any] | None = None
    baseline_path: str | None = None
    if args.compare:
        cp = Path(args.compare)
        baseline_path = str(cp)
        baseline_data = json.loads(cp.read_text(encoding="utf-8-sig"))

    report, full_baseline = analyze_blame(
        ptxas_text=ptxas_text,
        cuobjdump_texts=cuobj_texts,
        root=root,
        kernel_filter=args.kernel,
        top=args.top,
        baseline_data=baseline_data,
        baseline_path=baseline_path,
        log_path=used_log,
        exe_paths=used_exes,
    )
    if notes:
        report["note"] = "; ".join(notes)

    if args.save_baseline:
        bp = Path(args.save_baseline)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(json.dumps(full_baseline, indent=2), encoding="utf-8")
        report["saved_baseline"] = str(bp)

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["out"] = str(op)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA profiling & benchmark CLI for Momonga.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ptx = sub.add_parser("ptxas", help="Parse ptxas / cuobjdump registers, spills & sm_86 occupancy.")
    p_ptx.add_argument("--log", default=str(DEFAULT_BUILD_LOG))
    p_ptx.add_argument("--exe", action="append", default=None, help="Binary for cuobjdump fallback (repeatable; defaults to build/momonga.exe).")
    p_ptx.add_argument("--save-baseline", default=None)
    p_ptx.add_argument("--compare", default=None)
    p_ptx.add_argument("--out", default=None, help="Write BOM-free UTF-8 JSON output directly to path.")
    p_ptx.add_argument("--json", action="store_true")

    p_blame = sub.add_parser(
        "blame",
        help="Register-pressure blame combining ptxas/cuobjdump kernel & device-function usage, launch_bounds headroom, and source callee hints.",
    )
    p_blame.add_argument("--exe", action="append", default=None, help="Binary to inspect via cuobjdump --dump-resource-usage (repeatable).")
    p_blame.add_argument("--log", default=None, help="Path to build/ptxas log (or saved cuobjdump output).")
    p_blame.add_argument("--root", default=str(REPO_ROOT), help="Repository root for source/launch_bounds scanning.")
    p_blame.add_argument("--kernel", default=None, help="Regex filter for kernel / device function names.")
    p_blame.add_argument("--top", type=int, default=20, help="Limit displayed top kernels & device functions (0 = all).")
    p_blame.add_argument(
        "--compare",
        "--compare-baseline",
        dest="compare",
        default=None,
        help="Baseline JSON file to compare register/stack/spill/occupancy regressions against.",
    )
    p_blame.add_argument("--save-baseline", default=None, help="Write full blame baseline JSON to path.")
    p_blame.add_argument("--out", default=None, help="Write BOM-free UTF-8 JSON report directly to path.")
    p_blame.add_argument("--json", action="store_true", help="Emit JSON output.")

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
        elif args.cmd == "blame":
            res = cmd_blame(args)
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

    if args.cmd == "blame" and not args.json:
        print(format_blame_report(res))
    else:
        print(json.dumps(res, indent=2))
    if isinstance(res, dict) and res.get("regression_failed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
