#!/usr/bin/env python3
"""Custom GPU performance & safety linter for pbrt-wavefront."""

from __future__ import annotations

import argparse
import bisect
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CUDA_EXTS = {".cu", ".cuh"}
CPP_EXTS = {".cu", ".cuh", ".cpp", ".hpp", ".h"}

CUOBJDUMP_CANDIDATE = (
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\cuobjdump.exe"
)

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

AOV_DOWNLOAD_RE = re.compile(
    r"\b(linearColor|linearAlbedo|linearNormal)\s*\.\s*DownloadVector\s*\("
)
RESOLVE_AOV_RE = re.compile(r"\bResolveAOVs(?:Async|TileAsync)?\s*\(")

CUOBJ_FN_RE = re.compile(r"^\s*Function\s+(\S+):\s*$")
CUOBJ_REG_RE = re.compile(r"REG:(\d+)")
CUOBJ_LOCAL_RE = re.compile(r"LOCAL:(\d+)")

STOCHASTIC_SEED_SINK_RE = re.compile(
    r"\b(EvalLayeredLevel0|EvalLayeredLevel1|EvalLayeredBSDF|EvalLayeredBSDFWithBottom|"
    r"SampleLayeredBSDF|SampleLayeredBSDFWithBottom|LayeredSpecCall)\s*[({]"
)
UINT32_DECL_RE = re.compile(r"\buint32_t\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);")


def check_stochastic_rng_seeds(path: Path, lines: list[tuple[int, str, str]]) -> list[str]:
    """Catch QMC scramble seeds (missing sampleIdx) passed into stochastic layered PRNG sinks."""
    parts_low = [part.lower() for part in path.parts]
    if "gpu" not in parts_low:
        return []

    errors: list[str] = []
    # Scan multi-line statements grouped by ';' within each __global__ kernel body
    in_global = False
    brace_depth = 0
    static_seeds: set[str] = set()
    stmt_buf: list[str] = []
    stmt_start_line = 1

    def flush_stmt(stmt: str, start_line: int) -> None:
        m_decl = UINT32_DECL_RE.search(stmt)
        if m_decl:
            var_name = m_decl.group(1)
            rhs = m_decl.group(2)
            if "seed" in var_name.lower():
                if "sampleidx" in rhs.lower() or "samplekey" in rhs.lower():
                    static_seeds.discard(var_name)
                else:
                    static_seeds.add(var_name)
        if static_seeds:
            m_sink = STOCHASTIC_SEED_SINK_RE.search(stmt)
            if m_sink:
                args_part = stmt[m_sink.end() :]
                for s_var in sorted(static_seeds):
                    if re.search(rf"(?<![A-Za-z0-9_.>]){re.escape(s_var)}(?![A-Za-z0-9_])", args_part):
                        errors.append(
                            f"{path}:{start_line}: static per-pixel seed '{s_var}' (no sampleIdx) "
                            f"passed into stochastic '{m_sink.group(1)}'; mix sampleIdx into a "
                            "per-sample seed"
                        )

    for line_no, code, _raw in lines:
        stripped = code.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "__global__" in code:
            in_global = True
            brace_depth = 0
            static_seeds.clear()
            stmt_buf.clear()
        if not in_global:
            continue

        if not stmt_buf:
            stmt_start_line = line_no
        stmt_buf.append(stripped)
        if ";" in stripped:
            full_stmt = " ".join(stmt_buf)
            flush_stmt(full_stmt, stmt_start_line)
            stmt_buf.clear()

        brace_depth += code.count("{") - code.count("}")
        if brace_depth <= 0 and "}" in code:
            in_global = False
            static_seeds.clear()
            stmt_buf.clear()

    return errors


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


def _classify_scope_header(hdr: str) -> str | None:
    """Return 'lambda' or 'func:<name>' if hdr introduces a function/lambda body, else None."""
    h = hdr.strip()
    if not h:
        return None
    if re.search(
        r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:mutable\s*)?(?:noexcept\s*)?(?:->\s*[^{;]+)?$",
        h,
    ):
        if not re.match(r"^(?:if|for|while|switch|catch|else\s+if)\b", h):
            return "lambda"

    h2 = re.sub(
        r"(?:\bconst\b|\bnoexcept\b(?:\([^)]*\))?|\boverride\b|\bfinal\b|->\s*[^{;]+|\s)+$",
        "",
        h,
    )
    if not h2.endswith(")"):
        return None

    depth = 0
    open_idx = -1
    for j in range(len(h2) - 1, -1, -1):
        if h2[j] == ")":
            depth += 1
        elif h2[j] == "(":
            depth -= 1
            if depth == 0:
                open_idx = j
                break
    if open_idx < 0:
        return None

    before_paren = h2[:open_idx].strip()
    if before_paren.endswith("]"):
        return "lambda"

    m_name = re.search(r"([A-Za-z_]\w*)\s*$", before_paren)
    if not m_name:
        return None
    name = m_name.group(1)
    if name in {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "sizeof",
        "alignas",
        "decltype",
        "static_assert",
    }:
        return None
    if re.match(r"^(?:if|for|while|switch|catch|else)\b", before_paren):
        return None
    return f"func:{name}"


def check_test_aov_downloads(
    path: Path, lines: list[tuple[int, str, str]]
) -> list[str]:
    """Flag linearColor/linearAlbedo/linearNormal.DownloadVector() in tests/ without ResolveAOVs."""
    errors: list[str] = []
    code_full = "\n".join(code for _, code, _ in lines)
    if not AOV_DOWNLOAD_RE.search(code_full):
        return errors

    line_starts = [0]
    for _, code, _ in lines:
        line_starts.append(line_starts[-1] + len(code) + 1)

    stack: list[tuple[int, str | None]] = []
    scopes: list[tuple[int, int, str]] = []
    last_delim = 0
    for idx, ch in enumerate(code_full):
        if ch == "{":
            kind = _classify_scope_header(code_full[last_delim:idx])
            stack.append((idx, kind))
            last_delim = idx + 1
        elif ch == "}":
            if stack:
                open_off, kind = stack.pop()
                if kind is not None:
                    scopes.append((open_off, idx, kind))
            last_delim = idx + 1
        elif ch == ";":
            last_delim = idx + 1

    for m in AOV_DOWNLOAD_RE.finditer(code_full):
        pos = m.start()
        line_no = bisect.bisect_right(line_starts, pos)
        raw_line = lines[line_no - 1][2] if 1 <= line_no <= len(lines) else ""
        if "// gpu-lint: allow-unresolved-aov" in raw_line:
            continue

        enclosing = [s for s in scopes if s[0] < pos < s[1]]
        enclosing.sort(key=lambda s: s[1] - s[0])
        if not enclosing:
            errors.append(
                f"{path}:{line_no}: '{m.group(1)}.DownloadVector()' called without an "
                "enclosing function/lambda calling ResolveAOVs()"
            )
            continue
        open_off, _close_off, kind = enclosing[0]
        if not RESOLVE_AOV_RE.search(code_full[open_off:pos]):
            errors.append(
                f"{path}:{line_no}: '{m.group(1)}.DownloadVector()' in {kind} without "
                "prior ResolveAOVs() call (linear AOV buffers are populated by ResolveAOVs)"
            )

    return errors


def check_unwired_material_ext_fields(root: Path) -> list[str]:
    """Fail if any GpuMaterialExt field (excl pad*) is written/remapped in src/scene/ but unread in src/gpu/ or src/materials/."""
    mat_header = root / "src" / "materials" / "material.cuh"
    if not mat_header.exists():
        return []

    mat_text = mat_header.read_text(encoding="utf-8", errors="replace")
    mat_code = "\n".join(c for _, c, _ in strip_comments_and_strings(mat_text))
    m_struct = re.search(
        r"struct\s+(?:alignas\s*\([^)]*\)\s+)?GpuMaterialExt\s*\{(.*?)\}\s*;",
        mat_code,
        re.DOTALL,
    )
    if not m_struct:
        return []

    fields: list[str] = []
    for stmt in m_struct.group(1).split(";"):
        s = stmt.strip()
        if not s or "static_assert" in s:
            continue
        m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", s)
        if m_field:
            fname = m_field.group(1)
            if not fname.startswith("pad"):
                fields.append(fname)

    if not fields:
        return []

    write_patterns = {
        f: (
            re.compile(r"(?:\.|->)\s*" + re.escape(f) + r"\s*(?:[+\-*/%&|^]?=)(?!=)"),
            re.compile(r"&\s*[A-Za-z0-9_\[\].>-]+(?:\.|->)\s*" + re.escape(f) + r"\b"),
        )
        for f in fields
    }
    read_patterns = {
        f: re.compile(r"(?:\.|->)\s*" + re.escape(f) + r"\b") for f in fields
    }

    written_in_scene: dict[str, list[str]] = {}
    scene_dir = root / "src" / "scene"
    if scene_dir.exists():
        for dirpath, _, filenames in os.walk(scene_dir):
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() not in CPP_EXTS:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                for line_no, code, _ in strip_comments_and_strings(txt):
                    if not code.strip():
                        continue
                    for f, (assign_re, addr_re) in write_patterns.items():
                        if assign_re.search(code) or addr_re.search(code):
                            written_in_scene.setdefault(f, []).append(f"{p}:{line_no}")

    if not written_in_scene:
        return []

    referenced_in_consumers: set[str] = set()
    for sub in ("src/gpu", "src/materials"):
        base = root / sub
        if not base.exists():
            continue
        for dirpath, _, filenames in os.walk(base):
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() not in CPP_EXTS:
                    continue
                if p.resolve() == mat_header.resolve():
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                code_full = "\n".join(c for _, c, _ in strip_comments_and_strings(txt))
                for f in list(written_in_scene.keys()):
                    if f not in referenced_in_consumers and read_patterns[f].search(code_full):
                        referenced_in_consumers.add(f)

    errors: list[str] = []
    for f in sorted(written_in_scene.keys()):
        if f not in referenced_in_consumers:
            first_site = written_in_scene[f][0]
            errors.append(
                f"{first_site}: GpuMaterialExt::{f} is written/remapped in src/scene/ "
                "but never referenced in src/gpu/ or src/materials/"
            )
    return errors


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
        if not is_cuda_check_header and "// gpu-lint: allow-unchecked-cuda" not in raw:
            for m in CUDA_CALL_RE.finditer(code):
                prefix = code[: m.start()]
                if "CUDA_CHECK" not in prefix:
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
            errors.append(
                f"{path}:{line_no}: bare FP64 literal '{m.group(0)}' in CUDA file "
                "(append 'f' suffix for FP32)"
            )

    if path.name in STRUCT_HEADERS and "static_assert" not in text:
        errors.append(
            f"{path}:1: GPU shared struct header must contain static_assert size/alignment checks"
        )

    if "tests" in [part.lower() for part in path.parts]:
        errors.extend(check_test_aov_downloads(path, lines))

    if is_cuda_file:
        errors.extend(check_stochastic_rng_seeds(path, lines))

    return errors


def _resolve_cuobjdump() -> str | None:
    if Path(CUOBJDUMP_CANDIDATE).exists():
        return CUOBJDUMP_CANDIDATE
    return shutil.which("cuobjdump")


def _is_production_kernel(symbol: str) -> bool:
    return "_ZN4pbrt7kernels" in symbol or "pbrt::kernels::" in symbol


def check_cuobjdump_exe(exe_path: Path) -> tuple[list[str], list[str]]:
    """Inspect compiled CUDA kernels inside an executable using cuobjdump -res-usage."""
    errors: list[str] = []
    summary: list[str] = []
    if not exe_path.exists():
        return [f"cuobjdump fallback binary not found: {exe_path}"], []

    cuobj = _resolve_cuobjdump()
    if not cuobj:
        return ["cuobjdump.exe not found for incremental --require-ptxas fallback"], []

    proc = subprocess.run(
        [cuobj, "-res-usage", str(exe_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return [f"cuobjdump failed (exit {proc.returncode}) on '{exe_path}'"], []

    kernels: list[tuple[str, int, int]] = []
    cur_sym: str | None = None
    for line in out.splitlines():
        m_fn = CUOBJ_FN_RE.match(line)
        if m_fn:
            cur_sym = m_fn.group(1)
            continue
        if cur_sym is not None and "REG:" in line:
            m_reg = CUOBJ_REG_RE.search(line)
            m_loc = CUOBJ_LOCAL_RE.search(line)
            regs = int(m_reg.group(1)) if m_reg else 0
            local_b = int(m_loc.group(1)) if m_loc else 0
            kernels.append((cur_sym, regs, local_b))
            if local_b > 0:
                errors.append(
                    f"cuobjdump register spill in '{cur_sym}': {local_b}B local/spill ({regs} regs)"
                )
            cur_sym = None

    prod_kernels = [k for k in kernels if _is_production_kernel(k[0])]
    if not prod_kernels:
        errors.append(
            f"0 production wavefront kernels found in '{exe_path}' via cuobjdump -res-usage"
        )
        return errors, summary

    max_regs = max(k[1] for k in prod_kernels)
    total_spills = sum(k[2] for k in prod_kernels)
    summary.append(
        f"  [cuobjdump fallback: {exe_path.name}] {len(prod_kernels)} production kernels inspected, "
        f"max {max_regs} regs, {total_spills}B spills"
    )
    for sym, regs, local_b in sorted(prod_kernels, key=lambda x: (-x[1], x[0]))[:8]:
        summary.append(f"    {sym}: {regs} regs, {local_b}B local/spill")
    return errors, summary


def check_ptxas_log(
    log_path: Path,
    require_ptxas: bool = False,
    ptxas_exe: Path | None = None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    summary: list[str] = []
    if not log_path.exists():
        return [f"ptxas log not found: {log_path}"], []

    text = log_path.read_text(encoding="utf-8", errors="replace")
    current_entry = "<unknown>"
    current_prop_fn = "<unknown>"
    pending_spills = (0, 0)
    compiled_entries: list[str] = []
    for line in text.splitlines():
        m_fn = PTXAS_FUNC_RE.search(line)
        if m_fn:
            current_entry = m_fn.group(1)
            current_prop_fn = current_entry
            pending_spills = (0, 0)
            compiled_entries.append(current_entry)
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

    has_prod_kernels = any(_is_production_kernel(e) for e in compiled_entries)
    if require_ptxas:
        if ptxas_exe is not None:
            # Always inspect the full linked production binary via cuobjdump so a partial
            # incremental rebuild (e.g. 1 of 5 wavefront_*.cu files) cannot hide spills in
            # uncompiled translation units.
            fb_errors, fb_summary = check_cuobjdump_exe(ptxas_exe)
            errors.extend(fb_errors)
            summary.extend(fb_summary)
        elif not has_prod_kernels:
            msg = (
                f"0 production wavefront_*.cu ptxas entries found in '{log_path}' "
                "(pass --ptxas-exe build/momonga.exe or rebuild wavefront_*.cu)"
            )
            errors.append(msg)
    elif not has_prod_kernels and not summary:
        msg = f"0 ptxas kernel entries found in '{log_path}' (incremental build skipped .cu compilation)"
        print(
            f"[WARN] check_gpu_rules: {msg} (pass --require-ptxas after a .cu rebuild to enforce)",
            file=sys.stderr,
        )

    return errors, summary


TEST_FUNC_DEF_RE = re.compile(
    r"^\s*(?:static\s+)?bool\s+((?:Test|Oracle)[A-Za-z0-9_]*)\s*\(\s*\)\s*\{", re.MULTILINE
)
RUNNER_REG_RE = re.compile(r'runner\.Run\s*\(\s*"([^"]+)"\s*,\s*([A-Za-z0-9_]+)\s*\)')


def check_test_and_gate_integrity(root: Path) -> list[str]:
    """Prevent silent test skips, orphan/duplicate tests, artifact dumps, and gate-skirting flags."""
    errors: list[str] = []

    tests_dir = root / "tests"
    if tests_dir.exists():
        defined: dict[str, list[str]] = {}
        registered: dict[str, list[str]] = {}
        for p in sorted(tests_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in CPP_EXTS:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            rel = p.relative_to(root).as_posix()

            # 1. Forbid silent skip markers and hardcoded user paths in tests
            for ln, raw in enumerate(txt.splitlines(), start=1):
                if "[SKIP]" in raw or "skipped)" in raw:
                    errors.append(
                        f"{rel}:{ln}: silent test skip marker forbidden; assert required runtime/hardware"
                    )
                if "C:/Users/" in raw or "C:\\Users\\" in raw:
                    errors.append(
                        f"{rel}:{ln}: hardcoded user path forbidden in test source"
                    )
                if re.search(r"build/p\d+_after", raw):
                    errors.append(
                        f"{rel}:{ln}: untracked milestone PNG dump directory forbidden in tests"
                    )

            # 2. Track test function definitions and registrations (on comment-stripped code)
            code_only = "\n".join(c for _, c, _ in strip_comments_and_strings(txt))
            for m in TEST_FUNC_DEF_RE.finditer(code_only):
                defined.setdefault(m.group(1), []).append(rel)
            # Match runner.Run on comment-stripped text with string literals intact
            no_comments = re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL)
            no_comments = re.sub(r"//[^\n]*", "", no_comments)
            for m in RUNNER_REG_RE.finditer(no_comments):
                registered.setdefault(m.group(2), []).append(rel)

        for fn, files in sorted(defined.items()):
            regs = registered.get(fn, [])
            if not regs:
                errors.append(
                    f"{files[0]}: test function '{fn}' is defined but never registered in test_host_main.cpp or test_core_main.cpp"
                )
            elif len(regs) > 1:
                errors.append(
                    f"{', '.join(regs)}: test function '{fn}' is registered {len(regs)} times (duplicate execution)"
                )

    # 3. Forbid gate-skirting switches/param blocks in verify.ps1 and pbrt_mcp_server.py
    verify_ps1 = root / "scripts" / "verify.ps1"
    if verify_ps1.exists():
        vtxt = verify_ps1.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^param\s*\(", vtxt, re.MULTILINE | re.IGNORECASE):
            errors.append("scripts/verify.ps1: top-level param(...) bypass switches are forbidden")
        for forbidden in ("FastKernelGate", "SkipSanitizer", "SkipTests", "SkipTidy"):
            if forbidden in vtxt:
                errors.append(
                    f"scripts/verify.ps1: gate-skirting switch '{forbidden}' is forbidden"
                )

    mcp_py = root / "scripts" / "tools" / "pbrt_mcp_server.py"
    if mcp_py.exists():
        mtxt = mcp_py.read_text(encoding="utf-8", errors="replace")
        for forbidden in ('"run_tests"', '"run_gpu_lint"', "args.get(\"run_tests\"", "args.get(\"run_gpu_lint\""):
            if forbidden in mtxt:
                errors.append(
                    f"scripts/tools/pbrt_mcp_server.py: gate-skirting option {forbidden} is forbidden"
                )

    # 4. Require explicit WarningsAsErrors: '*' in .clang-tidy
    tidy_cfg = root / ".clang-tidy"
    if tidy_cfg.exists():
        ttxt = tidy_cfg.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^\s*WarningsAsErrors\s*:\s*['\"]\*['\"]\s*$", ttxt, re.MULTILINE):
            errors.append(".clang-tidy: must explicitly set WarningsAsErrors: '*'")

    return errors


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
        help="Fail if --check-ptxas finds no production wavefront kernels (falls back to --ptxas-exe via cuobjdump).",
    )
    parser.add_argument(
        "--ptxas-exe",
        type=Path,
        default=None,
        help="Binary to inspect via cuobjdump -res-usage when --require-ptxas sees an incremental build without wavefront_*.cu (defaults to <root>/build/momonga.exe).",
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
        all_errors.extend(check_unwired_material_ext_fields(args.root))
        all_errors.extend(check_test_and_gate_integrity(args.root))

    if args.check_ptxas is not None:
        fallback_exe = args.ptxas_exe
        if fallback_exe is None and args.require_ptxas:
            fallback_exe = args.root / "build" / "momonga.exe"
        ptx_errors, ptx_summary = check_ptxas_log(
            args.check_ptxas,
            require_ptxas=args.require_ptxas,
            ptxas_exe=fallback_exe,
        )
        if ptx_summary:
            print("ptxas kernel summary:")
            for line in ptx_summary:
                print(line)
        all_errors.extend(ptx_errors)
    elif args.require_ptxas:
        fallback_exe = args.ptxas_exe or (args.root / "build" / "momonga.exe")
        ptx_errors, ptx_summary = check_cuobjdump_exe(fallback_exe)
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
