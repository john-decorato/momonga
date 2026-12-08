#!/usr/bin/env python3
"""Custom GPU performance & safety linter for pbrt-wavefront."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

CUDA_EXTS = {".cu", ".cuh"}
CPP_EXTS = {".cu", ".cuh", ".cpp", ".hpp", ".h"}

STRUCT_HEADERS = {
    "bvh_common.cuh",
    "material.cuh",
    "light_bvh.cuh",
    "extra_primitives.cuh",
    "medium.cuh",
    "procedural_shader.cuh",
    "path_guiding.cuh",
}

UNCHECKED_CUDA_CALLS = [
    "cudaMalloc",
    "cudaMallocManaged",
    "cudaMallocArray",
    "cudaMallocMipmappedArray",
    "cudaMalloc3DArray",
    "cudaMemcpy",
    "cudaMemcpyAsync",
    "cudaMemcpy2DToArray",
    "cudaMemcpy3D",
    "cudaMemset",
    "cudaMemsetAsync",
    "cudaFree",
    "cudaFreeArray",
    "cudaFreeMipmappedArray",
    "cudaCreateTextureObject",
    "cudaDestroyTextureObject",
    "cudaGetMipmappedArrayLevel",
    "cudaStreamCreate",
    "cudaStreamCreateWithFlags",
    "cudaStreamDestroy",
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaGetLastError",
    "cudaEventCreate",
    "cudaEventDestroy",
    "cudaEventRecord",
    "cudaEventSynchronize",
    "cudaEventElapsedTime",
    "cudaGraphicsGLRegisterBuffer",
    "cudaGraphicsUnregisterResource",
    "cudaGraphicsMapResources",
    "cudaGraphicsUnmapResources",
    "cudaGraphicsResourceGetMappedPointer",
]

# Matches bare floating literals (e.g. 0.5, 1., .5, 1e-4) not followed by f/F/l/L or digits/ident chars
BARE_FLOAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)"
    r"(?:[eE][+-]?\d+)?"
    r"(?![fFlLuU0-9_A-Za-z.])"
)

DOUBLE_KW_RE = re.compile(r"\bdouble\b")
CUDA_CALL_RE = re.compile(r"\b(" + "|".join(UNCHECKED_CUDA_CALLS) + r")\s*\(")
PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
PTXAS_PROP_RE = re.compile(r"Function properties for\s+(\S+)")
PTXAS_SPILL_RE = re.compile(
    r"Used\s+(\d+)\s+registers.*?(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
PTXAS_SPILL_LINE_RE = re.compile(
    r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
WARNING_RE = re.compile(r"(?:\bwarning\s+(?:C\d+|#\d+(?:-[A-Za-z])?)\s*:|:\s*warning:)")


def strip_comments_and_strings(text: str) -> list[tuple[int, str, str]]:
    """Return list of (1-based line_num, stripped_code, raw_line)."""
    raw_lines = text.splitlines()
    results: list[tuple[int, str, str]] = []
    in_block_comment = False

    for idx, raw in enumerate(raw_lines, start=1):
        out: list[str] = []
        i = 0
        n = len(raw)
        in_str = False
        str_char = ""
        while i < n:
            if in_block_comment:
                if raw[i : i + 2] == "*/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if in_str:
                if raw[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if raw[i] == str_char:
                    in_str = False
                i += 1
                continue
            if raw[i : i + 2] == "//":
                break
            if raw[i : i + 2] == "/*":
                in_block_comment = True
                i += 2
                continue
            if raw[i] in ('"', "'"):
                in_str = True
                str_char = raw[i]
                out.append(" ")
                i += 1
                continue
            out.append(raw[i])
            i += 1
        results.append((idx, "".join(out), raw))
    return results


def check_file(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"{path}: failed to read file: {exc}"]

    ext = path.suffix.lower()
    if ext not in CPP_EXTS:
        return []

    is_cuda_file = ext in CUDA_EXTS
    is_cuda_check_header = path.name == "cuda_check.cuh"
    lines = strip_comments_and_strings(text)

    for line_no, code, raw in lines:
        stripped = code.strip()
        if not stripped:
            continue

        # Check CUDA API calls (all C++/CUDA files except cuda_check.cuh)
        if not is_cuda_check_header:
            for m in CUDA_CALL_RE.finditer(code):
                prefix = code[: m.start()]
                if "CUDA_CHECK" not in prefix and "cuda_check" not in raw.lower():
                    errors.append(
                        f"{path}:{line_no}: unchecked CUDA API call '{m.group(1)}' "
                        "(wrap in CUDA_CHECK(...))"
                    )

        if not is_cuda_file:
            continue

        if "// gpu-lint: allow-fp64" in raw:
            continue
        if stripped.startswith("#") or "static_assert" in stripped:
            continue

        if DOUBLE_KW_RE.search(code):
            errors.append(
                f"{path}:{line_no}: forbidden 'double' in CUDA file "
                "(use float, or add '// gpu-lint: allow-fp64' if justified)"
            )

        for m in BARE_FLOAT_RE.finditer(code):
            # Ignore array/struct member numbers or version macros if any slipped through
            errors.append(
                f"{path}:{line_no}: bare FP64 literal '{m.group(0)}' in CUDA file "
                "(append 'f' suffix for FP32)"
            )

    if path.name in STRUCT_HEADERS and "static_assert" not in text:
        errors.append(
            f"{path}:1: GPU shared struct header must contain static_assert size/alignment checks"
        )

    return errors


def check_ptxas_log(log_path: Path, require_ptxas: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    summary: list[str] = []
    if not log_path.exists():
        return [f"ptxas log not found: {log_path}"], []

    text = log_path.read_text(encoding="utf-8", errors="replace")
    current_entry = "<unknown>"
    current_prop_fn = "<unknown>"
    pending_spills = (0, 0)
    for line in text.splitlines():
        m_fn = PTXAS_FUNC_RE.search(line)
        if m_fn:
            current_entry = m_fn.group(1)
            current_prop_fn = current_entry
            pending_spills = (0, 0)
            continue
        m_prop = PTXAS_PROP_RE.search(line)
        if m_prop:
            current_prop_fn = m_prop.group(1)
            continue
        m_sp = PTXAS_SPILL_RE.search(line)
        if m_sp:
            regs = int(m_sp.group(1))
            spill_stores = int(m_sp.group(2))
            spill_loads = int(m_sp.group(3))
            summary.append(
                f"  {current_entry}: {regs} regs, {spill_stores}B spill stores, {spill_loads}B spill loads"
            )
            if spill_stores > 0 or spill_loads > 0:
                errors.append(
                    f"ptxas register spill in '{current_entry}': "
                    f"{spill_stores}B stores / {spill_loads}B loads ({regs} regs)"
                )
            continue
        m_spl = PTXAS_SPILL_LINE_RE.search(line)
        if m_spl:
            spill_stores = int(m_spl.group(1))
            spill_loads = int(m_spl.group(2))
            if current_prop_fn == current_entry:
                pending_spills = (spill_stores, spill_loads)
            if spill_stores > 0 or spill_loads > 0:
                fn_label = current_prop_fn or current_entry
                errors.append(
                    f"ptxas register spill in '{fn_label}': "
                    f"{spill_stores}B stores / {spill_loads}B loads"
                )
            continue
        m_rg = PTXAS_REGS_RE.search(line)
        if m_rg:
            regs = int(m_rg.group(1))
            summary.append(
                f"  {current_entry}: {regs} regs, {pending_spills[0]}B spill stores, {pending_spills[1]}B spill loads"
            )
            pending_spills = (0, 0)

    if not summary:
        msg = f"0 ptxas kernel entries found in '{log_path}' (incremental build skipped .cu compilation)"
        if require_ptxas:
            errors.append(msg)
        else:
            print(f"[WARN] check_gpu_rules: {msg} (pass --require-ptxas after a .cu rebuild to enforce)", file=sys.stderr)

    return errors, summary


def check_warnings_log(log_path: Path) -> list[str]:
    if not log_path.exists():
        return [f"build log not found for warning check: {log_path}"]
    errors: list[str] = []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not WARNING_RE.search(raw):
            continue
        low = raw.lower()
        if "third_party" in low and ("src" not in low and "tests" not in low):
            continue
        errors.append(f"{log_path}:{line_no}: compiler warning: {raw.strip()}")
    return errors


def collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for sub in ("src", "tests"):
        base = root / sub
        if not base.exists():
            continue
        for dirpath, _, filenames in os.walk(base):
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() in CPP_EXTS:
                    files.append(p)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Check CUDA/C++ GPU lint rules.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root.")
    parser.add_argument("--file", type=Path, default=None, help="Check a single file.")
    parser.add_argument("--check-ptxas", type=Path, default=None, help="Check build log for spills.")
    parser.add_argument(
        "--require-ptxas",
        action="store_true",
        help="Fail if --check-ptxas finds 0 ptxas kernel entries.",
    )
    parser.add_argument(
        "--check-warnings",
        type=Path,
        default=None,
        help="Fail if build log contains compiler warnings.",
    )
    args = parser.parse_args()

    all_errors: list[str] = []

    if args.file is not None:
        all_errors.extend(check_file(args.file))
    else:
        for f in collect_files(args.root):
            all_errors.extend(check_file(f))

    if args.check_ptxas is not None:
        ptx_errors, ptx_summary = check_ptxas_log(args.check_ptxas, require_ptxas=args.require_ptxas)
        if ptx_summary:
            print("ptxas kernel summary:")
            for line in ptx_summary:
                print(line)
        all_errors.extend(ptx_errors)

    if args.check_warnings is not None:
        all_errors.extend(check_warnings_log(args.check_warnings))

    if all_errors:
        print(f"GPU lint failed with {len(all_errors)} violation(s):", file=sys.stderr)
        for err in all_errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    print("check_gpu_rules: OK (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
