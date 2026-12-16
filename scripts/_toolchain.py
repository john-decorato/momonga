#!/usr/bin/env python3
"""Shared Windows/POSIX toolchain discovery and CUDA ptxas/cuobjdump/symbol helpers."""

from __future__ import annotations

import csv
import functools
import io
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_LAUNCH_BOUNDS_RE = re.compile(
    r"__global__\s+__launch_bounds__\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*void\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_PROP_RE = re.compile(r"Function properties for\s+(\S+)")
_PTXAS_USED_RE = re.compile(
    r"Used\s+(\d+)\s+registers"
    r"(?:.*?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads)?"
)
_PTXAS_STACK_SPILL_RE = re.compile(
    r"(?:(\d+)\s+bytes\s+stack\s+frame,\s+)?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem")

_CUOBJ_ARCH_RE = re.compile(r"^\s*arch\s*=\s*(sm_[0-9a-zA-Z]+)\s*$")
_CUOBJ_FN_RE = re.compile(r"^\s*Function\s+(\S+):\s*$")
_CUOBJ_REG_RE = re.compile(r"REG:(\d+)")
_CUOBJ_STACK_RE = re.compile(r"STACK:(\d+)")
_CUOBJ_SHARED_RE = re.compile(r"SHARED:(\d+)")
_CUOBJ_LOCAL_RE = re.compile(r"LOCAL:(\d+)")
_CUOBJ_CONST_RE = re.compile(r"CONSTANT\[\d+\]:(\d+)")


def _version_sort_key(path: Path) -> tuple[tuple[int, ...], str]:
    nums = tuple(int(n) for n in re.findall(r"\d+", path.name))
    return (nums, path.name)


def _program_files_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val)
            if p not in dirs and p.exists():
                dirs.append(p)
    return dirs


@functools.lru_cache(maxsize=1)
def find_vs_install_dir() -> Path | None:
    if os.name != "nt":
        return None
    vswhere_candidates: list[Path] = []
    which_vswhere = shutil.which("vswhere")
    if which_vswhere:
        vswhere_candidates.append(Path(which_vswhere))
    for base in _program_files_dirs():
        vswhere_candidates.append(base / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")
    for vswhere in vswhere_candidates:
        if not vswhere.exists():
            continue
        proc = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                inst = line.strip()
                if inst:
                    cand = Path(inst)
                    if (cand / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").exists():
                        return cand

    discovered: list[Path] = []
    for base in _program_files_dirs():
        vs_root = base / "Microsoft Visual Studio"
        if vs_root.exists():
            for bat in vs_root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"):
                discovered.append(bat.parents[3])
    if discovered:
        discovered.sort(key=_version_sort_key, reverse=True)
        return discovered[0]
    return None


def find_vcvars64() -> Path | None:
    vs_dir = find_vs_install_dir()
    if vs_dir is None:
        return None
    cand = vs_dir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    return cand if cand.exists() else None


def find_ninja_dir() -> Path | None:
    which_ninja = shutil.which("ninja")
    if which_ninja:
        return Path(which_ninja).resolve().parent
    vs_dir = find_vs_install_dir()
    if vs_dir is not None:
        cand = vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja"
        if (cand / "ninja.exe").exists():
            return cand
    return None


@functools.lru_cache(maxsize=1)
def find_cuda_root() -> Path | None:
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val)
            if p.exists():
                return p
    for tool in ("nvcc", "cuobjdump"):
        hit = shutil.which(tool)
        if hit:
            parent = Path(hit).resolve().parent
            return parent.parent if parent.name.lower() == "bin" else parent
    if os.name == "nt":
        for base in _program_files_dirs():
            cuda_parent = base / "NVIDIA GPU Computing Toolkit" / "CUDA"
            if cuda_parent.exists():
                versions = sorted(
                    (p for p in cuda_parent.glob("v*") if p.is_dir()),
                    key=_version_sort_key,
                    reverse=True,
                )
                if versions:
                    return versions[0]
    else:
        for cand in (Path("/usr/local/cuda"), Path("/opt/cuda")):
            if cand.exists():
                return cand
    return None


def find_cuda_bin() -> Path | None:
    root = find_cuda_root()
    if root is None:
        return None
    cand = root / "bin"
    return cand if cand.exists() else None


def _exe(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name


def find_python() -> str:
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            cand = Path(local_app) / "Python" / "bin" / "python.exe"
            if cand.exists():
                return str(cand)
        if sys.executable and "windowsapps" not in sys.executable.lower():
            return sys.executable
        for name in ("python3", "python"):
            hit = shutil.which(name)
            if hit and "windowsapps" not in hit.lower():
                return hit
    return sys.executable or shutil.which("python3") or "python3"


def find_cmake() -> str | None:
    hit = shutil.which("cmake")
    if hit:
        return hit
    if os.name == "nt":
        vs_dir = find_vs_install_dir()
        if vs_dir is not None:
            cand = vs_dir / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
            if cand.exists():
                return str(cand)
        for base in _program_files_dirs():
            cand = base / "CMake" / "bin" / "cmake.exe"
            if cand.exists():
                return str(cand)
    return None


def _find_cuda_tool(name: str, extra_subdirs: tuple[str, ...] = ()) -> str | None:
    hit = shutil.which(name)
    if hit and (os.name != "nt" or hit.lower().endswith(".exe")):
        return hit
    exe_name = _exe(name)
    cuda_root = find_cuda_root()
    if cuda_root is not None:
        for sub in (*extra_subdirs, "bin"):
            cand = cuda_root / sub / exe_name
            if cand.exists():
                return str(cand)
    return hit


def find_nvcc() -> str | None:
    return _find_cuda_tool("nvcc")


def find_cuobjdump() -> str | None:
    return _find_cuda_tool("cuobjdump")


NV_COMPUTE_SANITIZER_IPC_ENV = "NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE"
NV_COMPUTE_PROFILER_IPC_ENV = "NV_COMPUTE_PROFILER_LOCAL_CONNECTION_OVERRIDE"


def windows_nv_named_pipes_env(
    var_name: str,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a subprocess env dict that defaults NVIDIA local IPC to named-pipes on Windows."""
    env = dict(os.environ if base_env is None else base_env)
    if os.name == "nt" and not env.get(var_name):
        env[var_name] = "named-pipes"
    return env


def find_compute_sanitizer() -> str | None:
    return _find_cuda_tool("compute-sanitizer", extra_subdirs=("compute-sanitizer",))


def find_llvm_tool(name: str) -> str | None:
    hit = shutil.which(name)
    if hit:
        return hit
    if os.name == "nt":
        exe_name = _exe(name)
        vs_dir = find_vs_install_dir()
        if vs_dir is not None:
            cand = vs_dir / "VC" / "Tools" / "Llvm" / "x64" / "bin" / exe_name
            if cand.exists():
                return str(cand)
        for base in _program_files_dirs():
            cand = base / "LLVM" / "bin" / exe_name
            if cand.exists():
                return str(cand)
    return None


def find_clang_format() -> str | None:
    return find_llvm_tool("clang-format")


def find_clang_tidy() -> str | None:
    return find_llvm_tool("clang-tidy")


def _find_nsight_tool(name: str, dir_glob: str, rel_subpath: str) -> str | None:
    hit = shutil.which(name)
    if hit and (os.name != "nt" or hit.lower().endswith(".exe")):
        return hit
    if os.name == "nt":
        exe_name = _exe(name)
        for base in _program_files_dirs():
            nv_dir = base / "NVIDIA Corporation"
            if not nv_dir.exists():
                continue
            installs = sorted(
                (p for p in nv_dir.glob(dir_glob) if p.is_dir()),
                key=_version_sort_key,
                reverse=True,
            )
            for inst in installs:
                cand = inst / rel_subpath / exe_name
                if cand.exists():
                    return str(cand)
    return hit


def find_ncu() -> str | None:
    return _find_nsight_tool("ncu", "Nsight Compute*", "target/windows-desktop-win7-x64")


def find_nsys() -> str | None:
    return _find_nsight_tool("nsys", "Nsight Systems*", "target-windows-x64")


def default_momonga_exe(root: Path) -> Path:
    return root / "build" / _exe("momonga")


def load_msvc_env() -> dict[str, str]:
    if os.name != "nt":
        return dict(os.environ)
    vcvars = find_vcvars64()
    if vcvars is None:
        raise RuntimeError("vcvars64.bat not found")
    proc = subprocess.run(
        f'call "{vcvars}" > nul && set',
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"vcvars64.bat failed ({proc.returncode})")
    env = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
    if not any(k.upper() == "INCLUDE" for k in env):
        raise RuntimeError("vcvars64.bat did not set INCLUDE")
    return env


def msvc_shell_command(root: Path, command: str) -> str:
    resolved_root = str(root.resolve())
    if os.name != "nt":
        return f'export SCCACHE_BASEDIRS="{resolved_root}" && cd "{root}" && {command}'
    prefix_parts: list[str] = []
    path_entries = [str(p) for p in (find_cuda_bin(), find_ninja_dir()) if p is not None]
    if path_entries:
        prefix_parts.append(f'set "PATH={";".join(path_entries)};%PATH%"')
    prefix_parts.append(f'set "SCCACHE_BASEDIRS={resolved_root}"')
    vcvars = find_vcvars64()
    if vcvars is not None:
        prefix_parts.append(f'call "{vcvars}" > nul')
    prefix_parts.append(f'cd /d "{root}"')
    prefix_parts.append(command)
    return " && ".join(prefix_parts)


def demangle_itanium_parts(symbol: str) -> list[str]:
    s = symbol.strip()
    if not s.startswith("_Z"):
        return []
    idx = 3 if s.startswith("_ZN") else 2
    parts: list[str] = []
    while idx < len(s) and s[idx] != "E":
        m = re.match(r"(\d+)", s[idx:])
        if not m:
            break
        length = int(m.group(1))
        idx += len(m.group(1))
        parts.append(s[idx : idx + length])
        idx += length
    return parts


def demangle_short_name(symbol: str) -> str:
    """Extract a readable short kernel name from Itanium C++ mangled names or full signatures."""
    s = symbol.strip()
    parts = demangle_itanium_parts(s)
    if parts:
        return "::".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    before_paren = s.split("(", 1)[0].strip()
    tokens = before_paren.split()
    return tokens[-1] if tokens else s


def demangle_kernel_base(symbol: str) -> str:
    """Extract the bare function identifier from a mangled or qualified kernel symbol."""
    parts = demangle_itanium_parts(symbol)
    if parts:
        return parts[-1]
    return demangle_short_name(symbol).split("::")[-1]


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
    return {
        "warps_per_sm": int(warps_per_sm),
        "occupancy_pct": round(100.0 * warps_per_sm / 48.0, 1),
        "regs_per_warp": int(regs_per_warp),
    }


@dataclass(slots=True)
class PtxasLogResult:
    kernels: list[dict[str, Any]]
    spills: list[dict[str, Any]]
    compiled_entries: list[str]


def parse_ptxas_log_details(log_path: Path) -> PtxasLogResult:
    if not log_path.exists():
        return PtxasLogResult(kernels=[], spills=[], compiled_entries=[])

    text = log_path.read_text(encoding="utf-8", errors="replace")
    kernels: list[dict[str, Any]] = []
    spills: list[dict[str, Any]] = []
    compiled_entries: list[str] = []
    cur_entry: str | None = None
    cur_prop_fn: str | None = None
    pending_spills: tuple[int, int, int] | None = None

    for line in text.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            cur_entry = m_fn.group(1)
            cur_prop_fn = cur_entry
            pending_spills = None
            compiled_entries.append(cur_entry)
            continue

        m_prop = _PTXAS_PROP_RE.search(line)
        if m_prop:
            cur_prop_fn = m_prop.group(1)
            continue

        m_us = _PTXAS_USED_RE.search(line)
        if m_us and cur_entry is not None:
            regs = int(m_us.group(1))
            if m_us.group(2) is not None and m_us.group(3) is not None:
                spill_stores = int(m_us.group(2))
                spill_loads = int(m_us.group(3))
                stack_bytes = pending_spills[0] if pending_spills else 0
                if spill_stores > 0 or spill_loads > 0:
                    spills.append(
                        {
                            "symbol": cur_entry,
                            "spill_stores": spill_stores,
                            "spill_loads": spill_loads,
                            "registers": regs,
                        }
                    )
            elif pending_spills is not None:
                stack_bytes, spill_stores, spill_loads = pending_spills
            else:
                stack_bytes = spill_stores = spill_loads = 0

            m_sm = _PTXAS_SMEM_RE.search(line)
            m_cm = _PTXAS_CMEM_RE.findall(line)
            kernels.append(
                {
                    "kernel": demangle_short_name(cur_entry),
                    "symbol": cur_entry,
                    "registers": regs,
                    "stack_bytes": stack_bytes,
                    "spill_stores": spill_stores,
                    "spill_loads": spill_loads,
                    "smem_bytes": int(m_sm.group(1)) if m_sm else 0,
                    "cmem_bytes": sum(int(x) for x in m_cm),
                    **estimate_ampere_occupancy(regs),
                }
            )
            pending_spills = None
            continue

        m_st = _PTXAS_STACK_SPILL_RE.search(line)
        if m_st:
            stack_b = int(m_st.group(1)) if m_st.group(1) is not None else 0
            spill_stores = int(m_st.group(2))
            spill_loads = int(m_st.group(3))
            if cur_prop_fn == cur_entry:
                pending_spills = (stack_b, spill_stores, spill_loads)
            if spill_stores > 0 or spill_loads > 0:
                spills.append(
                    {
                        "symbol": cur_prop_fn or cur_entry or "<unknown>",
                        "spill_stores": spill_stores,
                        "spill_loads": spill_loads,
                        "registers": None,
                    }
                )

    return PtxasLogResult(kernels=kernels, spills=spills, compiled_entries=compiled_entries)


def parse_ptxas_log(log_path: Path) -> list[dict[str, Any]]:
    return parse_ptxas_log_details(log_path).kernels


def parse_cuobjdump_text(text: str) -> list[dict[str, Any]]:
    kernels: list[dict[str, Any]] = []
    cur_arch = "unknown"
    cur_sym: str | None = None
    for line in text.splitlines():
        m_arch = _CUOBJ_ARCH_RE.match(line)
        if m_arch:
            cur_arch = m_arch.group(1)
            cur_sym = None
            continue
        m_fn = _CUOBJ_FN_RE.match(line)
        if m_fn:
            cur_sym = m_fn.group(1)
            continue
        if cur_sym is not None and "REG:" in line:
            m_reg = _CUOBJ_REG_RE.search(line)
            m_stk = _CUOBJ_STACK_RE.search(line)
            m_shm = _CUOBJ_SHARED_RE.search(line)
            m_loc = _CUOBJ_LOCAL_RE.search(line)
            regs = int(m_reg.group(1)) if m_reg else 0
            stack_b = int(m_stk.group(1)) if m_stk else 0
            smem_b = int(m_shm.group(1)) if m_shm else 0
            local_b = int(m_loc.group(1)) if m_loc else 0
            cmem_b = sum(int(x) for x in _CUOBJ_CONST_RE.findall(line))
            kernels.append(
                {
                    "arch": cur_arch,
                    "kernel": demangle_short_name(cur_sym),
                    "symbol": cur_sym,
                    "registers": regs,
                    "stack_bytes": stack_b,
                    "local_bytes": local_b,
                    "spill_stores": local_b,
                    "spill_loads": local_b,
                    "smem_bytes": smem_b,
                    "cmem_bytes": cmem_b,
                    **estimate_ampere_occupancy(regs),
                }
            )
            cur_sym = None
    return kernels


def parse_cuobjdump(exe_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not exe_path.exists():
        return [], f"cuobjdump fallback binary not found: {exe_path}"
    cuobj = find_cuobjdump()
    if not cuobj:
        return [], "cuobjdump not found for incremental --require-ptxas fallback"
    proc = subprocess.run(
        [cuobj, "-res-usage", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [], f"cuobjdump failed (exit {proc.returncode}) on '{exe_path}'"
    return parse_cuobjdump_text(proc.stdout + "\n" + proc.stderr), None


def parse_launch_bounds_map(
    root: Path,
    cu_texts: Iterable[str] | None = None,
) -> dict[str, tuple[int, int, int]]:
    """Map kernel short name -> (threads_per_block, min_blocks_per_sm, sm86_max_regs_per_thread)."""
    out: dict[str, tuple[int, int, int]] = {}
    if cu_texts is None:
        gpu_dir = root / "src" / "gpu"
        if not gpu_dir.exists():
            return out
        texts: Iterable[str] = (
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(gpu_dir.rglob("*.cu"))
        )
    else:
        texts = cu_texts

    for txt in texts:
        for m in _LAUNCH_BOUNDS_RE.finditer(txt):
            tpb = int(m.group(1))
            min_blks = int(m.group(2)) if m.group(2) else 1
            kname = m.group(3)
            warps = max(1, ((tpb + 31) // 32) * min_blks)
            regs_per_warp = 65536 // warps
            max_regs = min(255, ((regs_per_warp // 32) // 8) * 8)
            out[kname] = (tpb, min_blks, max_regs)
    return out


def _sample_ptxas_windows() -> list[tuple[int, float]]:
    """Return list of (pid, working_set_mb) for active ptxas.exe processes on Windows."""
    proc = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq ptxas.exe", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    hits: list[tuple[int, float]] = []
    for row in csv.reader(io.StringIO(proc.stdout)):
        if len(row) < 5 or row[0].strip().lower() != "ptxas.exe":
            continue
        try:
            pid = int(row[1].strip())
            mem_digits = re.sub(r"[^0-9]", "", row[4])
            mem_mb = int(mem_digits) / 1024.0 if mem_digits else 0.0
            hits.append((pid, mem_mb))
        except ValueError:
            continue
    return hits


def _ptxas_cmdline_windows(pid: int) -> str:
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _drain_stream(stream: Any, sink: list[str]) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            sink.append(chunk)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _close_process_streams(proc: subprocess.Popen[str]) -> None:
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def run_build_with_ptxas_watchdog(
    cmd: str,
    cwd: Path,
    max_ptxas_ram_mb: float = 12288.0,
    max_ptxas_wall_s: float = 300.0,
    poll_interval_s: float = 3.0,
) -> tuple[int, str, str, str | None]:
    """Run a shell build command while aborting runaway ptxas compilations."""
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    out_thread = threading.Thread(
        target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True
    )
    err_thread = threading.Thread(
        target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True
    )
    out_thread.start()
    err_thread.start()

    first_seen: dict[int, float] = {}
    watchdog_err: str | None = None

    while proc.poll() is None:
        if os.name == "nt":
            now = time.monotonic()
            active = _sample_ptxas_windows()
            active_pids = {pid for pid, _ in active}
            for stale in list(first_seen):
                if stale not in active_pids:
                    del first_seen[stale]
            for pid, mem_mb in active:
                first_seen.setdefault(pid, now)
                elapsed = now - first_seen[pid]
                if mem_mb > max_ptxas_ram_mb or elapsed > max_ptxas_wall_s:
                    cmdline = _ptxas_cmdline_windows(pid)
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        capture_output=True,
                        check=False,
                    )
                    subprocess.run(
                        ["taskkill", "/F", "/PID", str(pid)],
                        capture_output=True,
                        check=False,
                    )
                    watchdog_err = (
                        f"ptxas watchdog aborted runaway compile (pid={pid}, "
                        f"ram={mem_mb:.0f}MB/{max_ptxas_ram_mb:.0f}MB, "
                        f"elapsed={elapsed:.0f}s/{max_ptxas_wall_s:.0f}s"
                        + (f", cmd={cmdline}" if cmdline else "")
                        + ")"
                    )
                    break
            if watchdog_err is not None:
                break
        try:
            proc.wait(timeout=poll_interval_s)
            break
        except subprocess.TimeoutExpired:
            continue

    if watchdog_err is not None:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        join_timeout = 2.0
    else:
        proc.wait()
        join_timeout = 10.0

    out_thread.join(timeout=join_timeout)
    err_thread.join(timeout=join_timeout)
    _close_process_streams(proc)

    stdout = "".join(list(stdout_chunks))
    stderr = "".join(list(stderr_chunks))
    rc = 1 if watchdog_err is not None else int(proc.returncode or 0)
    return rc, stdout, stderr, watchdog_err


def find_sccache() -> str | None:
    hit = shutil.which("sccache")
    if hit:
        return hit
    exe_name = _exe("sccache")
    candidates: list[Path] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name)
    candidates.append(Path.home() / ".local" / "bin" / exe_name)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _norm_dir_key(path: Path | str) -> str:
    norm = str(path).replace("\\", "/").rstrip("/")
    return norm.lower() if os.name == "nt" else norm


def resolve_git_common_cache_dir(root: Path) -> Path | None:
    """Return a shared repo-scoped cache directory inside the git common dir (shared by all worktrees)."""
    resolved = root.resolve()
    proc = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    raw = proc.stdout.strip()
    common_dir = Path(raw)
    if not common_dir.is_absolute():
        common_dir = (resolved / common_dir).resolve()
    else:
        common_dir = common_dir.resolve()
    if not common_dir.is_dir():
        return None
    return common_dir / "momonga-cache"


def _parse_sccache_basedirs(stats_text: str) -> set[str]:
    m = re.search(r"(?m)^Base directories\s+(.+?)\r?$", stats_text)
    if not m:
        return set()
    raw = m.group(1).strip()
    if not raw or raw.lower() == "(none)":
        return set()
    return {_norm_dir_key(part.strip()) for part in raw.split(",") if part.strip()}


def ensure_sccache_basedirs(
    root: Path,
    *,
    default_cache_size: str = "20G",
    quiet: bool = False,
) -> dict[str, Any]:
    """Ensure the sccache daemon is started and report client SCCACHE_BASEDIRS for root."""
    sccache_exe = find_sccache()
    if not sccache_exe:
        return {"status": "missing", "basedirs": []}

    resolved_root = str(root.resolve())
    env = dict(os.environ)
    env["SCCACHE_BASEDIRS"] = resolved_root
    env.setdefault("SCCACHE_CACHE_SIZE", default_cache_size)

    stats = subprocess.run(
        [sccache_exe, "--show-stats"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if stats.returncode != 0:
        if not quiet:
            detail = (stats.stderr or stats.stdout).strip()
            print(f"[sccache] Warning: sccache status check failed ({detail})")
        return {"status": "error", "basedirs": []}

    active_keys = _parse_sccache_basedirs(stats.stdout + "\n" + stats.stderr)
    return {"status": "ready", "basedirs": sorted(active_keys) or [resolved_root]}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Momonga toolchain helper CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_sc = sub.add_parser("ensure-sccache", help="Configure sccache SCCACHE_BASEDIRS for all worktrees.")
    p_sc.add_argument("--root", type=Path, default=Path("."))
    p_sc.add_argument("--quiet", action="store_true")
    cli_args = ap.parse_args()
    if cli_args.cmd == "ensure-sccache":
        ensure_sccache_basedirs(cli_args.root, quiet=cli_args.quiet)
        raise SystemExit(0)
