#!/usr/bin/env python3
"""Parallel clang-tidy runner with strict WarningsAsErrors."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLANG_TIDY = r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin\clang-tidy.exe"
VCVARS64 = r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"


def load_msvc_env() -> dict[str, str]:
    proc = subprocess.run(f'call "{VCVARS64}" > nul && set', shell=True, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"vcvars64.bat failed ({proc.returncode})")
    env = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line)
    if not any(k.upper() == "INCLUDE" for k in env):
        raise RuntimeError("vcvars64.bat did not set INCLUDE")
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count() or 8, 16)))
    args = ap.parse_args()

    root = args.root.resolve()
    build_dir = root / "build"
    files = sorted((root / "src").rglob("*.cpp"))
    if not files or not (build_dir / "compile_commands.json").exists():
        print("ERROR: missing src/*.cpp or build/compile_commands.json", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    env = load_msvc_env()

    def check_one(p: Path) -> tuple[Path, int, str]:
        cmd = [
            CLANG_TIDY, "-p", str(build_dir), "--quiet", "--warnings-as-errors=*",
            "--extra-arg=-Wno-unused-command-line-argument",
            "--extra-arg=-D_CRT_USE_BUILTIN_OFFSETOF", str(p),
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        return p, pr.returncode, (pr.stdout + "\n" + pr.stderr).strip()

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        failures = [r for r in pool.map(check_one, files) if r[1] != 0]

    elapsed = time.perf_counter() - t0
    if failures:
        print(f"clang-tidy failed on {len(failures)}/{len(files)} file(s) in {elapsed:.2f}s:", file=sys.stderr)
        for p, rc, out in failures:
            print(f"\n--- {p.relative_to(root)} (exit {rc}) ---\n{out[:2500]}", file=sys.stderr)
        return 1

    print(f"clang-tidy: OK ({len(files)} files, {args.jobs} jobs, {elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
