#!/usr/bin/env python3
"""Custom GPU performance & safety linter for pbrt-wavefront."""

from __future__ import annotations

import argparse
import bisect
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain

CUDA_EXTS = {".cu", ".cuh"}
CPP_EXTS = {".cu", ".cuh", ".cpp", ".hpp", ".h"}

GPU_ALIGNAS16_STRUCT_RE = re.compile(
    r"\bstruct\s+alignas\s*\(\s*16\s*\)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

HEADLESS_ONLY_CLI_FIELDS = {
    "launch",
    "headless",
    "benchmark",
    "bench",
    "hasDenoiseFlag",
    "hasRestirFlag",
    "filterRadiusSpecified",
    "spp",
    "exrMultilayer",
    "outputPng",
    "outputExr",
}

SCENE_MERGE_SKIP_VECTORS: set[str] = set()

UNCHECKED_CUDA_CALLS = [
    "cudaMalloc",
    "cudaMallocAsync",
    "cudaMallocManaged",
    "cudaMallocArray",
    "cudaMallocMipmappedArray",
    "cudaMalloc3DArray",
    "cudaHostAlloc",
    "cudaMemcpy",
    "cudaMemcpyAsync",
    "cudaMemcpy2DToArray",
    "cudaMemcpy3D",
    "cudaMemset",
    "cudaMemsetAsync",
    "cudaFree",
    "cudaFreeAsync",
    "cudaFreeHost",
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
WARNING_RE = re.compile(
    r"(?:\bwarning\s+(?:C\d+|#\d+(?:-[A-Za-z])?)\s*:|:\s*warning:|\bptxas\b[^\n]*\bwarning\s*:)"
)

AOV_DOWNLOAD_RE = re.compile(
    r"\b(linearColor|linearAlbedo|linearNormal)\s*\.\s*DownloadVector\s*\("
)
RESOLVE_AOV_RE = re.compile(r"\bResolveAOVs(?:Async|TileAsync)?\s*\(")

STOCHASTIC_SEED_SINK_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*Layered[A-Za-z0-9_]*)\s*(?:<[^;{}()]*>)?\s*[({]"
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
            var_low = var_name.lower()
            rhs_low = rhs.lower()
            if "seed" in var_low:
                has_per_sample = (
                    "sampleidx" in rhs_low or "samplekey" in rhs_low or "iteridx" in rhs_low
                )
                if has_per_sample:
                    static_seeds.discard(var_name)
                else:
                    static_seeds.add(var_name)
                    if "layer" in var_low or "stochastic" in var_low:
                        errors.append(
                            f"{path}:{start_line}: stochastic seed '{var_name}' is missing sampleIdx; "
                            "mix sampleIdx into a per-sample seed (e.g. HashCombine(seed, sampleIdx * 0x9E3779B9u + ...))"
                        )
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


MUTATING_RNG_CALL_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*(?:NextRng|NextLcg|Rand01|RandFloat|Rand2D)|"
    r"NextFloat|Next2D|NextU32|NextUint|Get1D|Get2D)\s*\("
)
CALL_OPEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^;{}()]*>)?\s*\(")
UNSEQUENCED_CALL_SKIP = {
    "if",
    "while",
    "for",
    "switch",
    "catch",
    "sizeof",
    "alignof",
    "decltype",
    "static_assert",
    "return",
}


def check_unsequenced_mutating_rng_calls(entry: IndexedFile) -> list[str]:
    """Flag multiple mutating RNG calls in unsequenced call argument lists (MSVC vs NVCC order drift)."""
    parts_low = [part.lower() for part in entry.path.parts]
    if "src" not in parts_low:
        return []
    if not MUTATING_RNG_CALL_RE.search(entry.code):
        return []

    errors: list[str] = []
    code = entry.code
    n = len(code)
    line_starts = entry.line_starts
    reported_lines: set[int] = set()

    for m in CALL_OPEN_RE.finditer(code):
        callee = m.group(1)
        if callee in UNSEQUENCED_CALL_SKIP:
            continue
        open_idx = m.end() - 1
        depth = 1
        j = open_idx + 1
        while j < n and depth > 0:
            ch = code[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            j += 1
        if depth != 0:
            continue
        args_str = code[open_idx + 1 : j - 1]
        rng_hits = list(MUTATING_RNG_CALL_RE.finditer(args_str))
        if len(rng_hits) < 2:
            continue
        tail = code[j : j + 40].lstrip()
        if tail.startswith("{") or tail.startswith("const {"):
            continue
        if "&&" in args_str or "||" in args_str:
            continue
        ln = bisect.bisect_right(line_starts, open_idx)
        if ln in reported_lines:
            continue
        raw_line = entry.lines[ln - 1][2] if 1 <= ln <= len(entry.lines) else ""
        if "// gpu-lint: allow-unsequenced-rng" in raw_line:
            continue
        reported_lines.add(ln)
        names = ", ".join(h.group(0).rstrip("(").strip() for h in rng_hits)
        errors.append(
            f"{entry.rel}:{ln}: unsequenced mutating RNG calls ({names}) inside arguments to "
            f"'{callee}(...)'; sequence draws into separate statements before the call "
            "(MSVC host and NVCC device evaluate arguments in opposite order)"
        )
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


@dataclass(slots=True)
class IndexedFile:
    path: Path
    rel: str
    ext: str
    text: str
    lines: list[tuple[int, str, str]]
    code: str
    _line_starts: list[int] | None = None

    @property
    def line_starts(self) -> list[int]:
        if self._line_starts is None:
            starts = [0]
            for _, c, _ in self.lines:
                starts.append(starts[-1] + len(c) + 1)
            self._line_starts = starts
        return self._line_starts


def _index_file(path: Path, rel: str) -> IndexedFile:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = strip_comments_and_strings(text)
    code = "\n".join(c for _, c, _ in lines)
    return IndexedFile(
        path=path,
        rel=rel,
        ext=path.suffix.lower(),
        text=text,
        lines=lines,
        code=code,
    )


class SourceIndex:
    """Single-pass cache of all src/ and tests/ C++/CUDA files, stripped once per run."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.resolved_root = root.resolve()
        self.files: list[IndexedFile] = []
        self.src_files: list[IndexedFile] = []
        self.test_files: list[IndexedFile] = []
        self.by_rel: dict[str, IndexedFile] = {}
        self.by_path: dict[Path, IndexedFile] = {}
        self._gpu_struct_headers: list[IndexedFile] | None = None

        for sub, bucket in (("src", self.src_files), ("tests", self.test_files)):
            base = root / sub
            if not base.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d != "third_party")
                for name in sorted(filenames):
                    p = Path(dirpath) / name
                    if p.suffix.lower() not in CPP_EXTS:
                        continue
                    pres = p.resolve()
                    rel = pres.relative_to(self.resolved_root).as_posix()
                    entry = _index_file(p, rel)
                    self.files.append(entry)
                    bucket.append(entry)
                    self.by_rel[rel] = entry
                    self.by_path[pres] = entry

    def get(self, rel: str) -> IndexedFile | None:
        return self.by_rel.get(rel)

    def gpu_struct_headers(self) -> list[IndexedFile]:
        if self._gpu_struct_headers is None:
            self._gpu_struct_headers = [
                f
                for f in self.src_files
                if f.ext in {".cuh", ".hpp"} and GPU_ALIGNAS16_STRUCT_RE.search(f.code)
            ]
        return self._gpu_struct_headers


def _collect_scopes(code_full: str) -> list[tuple[int, int, str, str]]:
    """Return list of (open_brace_off, close_brace_off, kind, header) for function/lambda scopes."""
    stack: list[tuple[int, str | None, str]] = []
    scopes: list[tuple[int, int, str, str]] = []
    last_delim = 0
    for idx, ch in enumerate(code_full):
        if ch == "{":
            hdr = code_full[last_delim:idx]
            stack.append((idx, _classify_scope_header(hdr), hdr))
            last_delim = idx + 1
        elif ch == "}":
            if stack:
                open_off, kind, hdr = stack.pop()
                if kind is not None:
                    scopes.append((open_off, idx, kind, hdr))
            last_delim = idx + 1
        elif ch == ";":
            last_delim = idx + 1
    return scopes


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


def check_test_aov_downloads(entry: IndexedFile) -> list[str]:
    """Flag linearColor/linearAlbedo/linearNormal.DownloadVector() in tests/ without ResolveAOVs."""
    errors: list[str] = []
    code_full = entry.code
    if not AOV_DOWNLOAD_RE.search(code_full):
        return errors

    line_starts = entry.line_starts
    scopes = _collect_scopes(code_full)

    for m in AOV_DOWNLOAD_RE.finditer(code_full):
        pos = m.start()
        line_no = bisect.bisect_right(line_starts, pos)
        raw_line = entry.lines[line_no - 1][2] if 1 <= line_no <= len(entry.lines) else ""
        if "// gpu-lint: allow-unresolved-aov" in raw_line:
            continue

        enclosing = [s for s in scopes if s[0] < pos < s[1]]
        enclosing.sort(key=lambda s: s[1] - s[0])
        if not enclosing:
            errors.append(
                f"{entry.path}:{line_no}: '{m.group(1)}.DownloadVector()' called without an "
                "enclosing function/lambda calling ResolveAOVs()"
            )
            continue
        open_off, _close_off, kind, _hdr = enclosing[0]
        if not RESOLVE_AOV_RE.search(code_full[open_off:pos]):
            errors.append(
                f"{entry.path}:{line_no}: '{m.group(1)}.DownloadVector()' in {kind} without "
                "prior ResolveAOVs() call (linear AOV buffers are populated by ResolveAOVs)"
            )

    return errors


def _extract_brace_body(text: str, start_after_open_brace: int) -> tuple[str, int]:
    """Return (body_inside_braces, index_after_closing_brace) or ('', -1) if unmatched."""
    depth = 1
    idx = start_after_open_brace
    n = len(text)
    while idx < n and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return "", -1
    return text[start_after_open_brace : idx - 1], idx


def _extract_top_level_statements(body: str) -> list[str]:
    """Split a struct/class body into top-level ';' statements, stripping nested '{...}' blocks."""
    chunks: list[str] = []
    depth = 0
    seg_start = 0
    for pos, ch in enumerate(body):
        if ch == "{":
            if depth == 0:
                chunks.append(body[seg_start:pos])
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                seg_start = pos + 1
        elif ch == ";" and depth == 0:
            chunks.append(body[seg_start : pos + 1])
            seg_start = pos + 1
    if seg_start < len(body) and depth == 0:
        chunks.append(body[seg_start:])
    return [s.strip() for s in "".join(chunks).split(";") if s.strip()]


def _extract_struct_field_names(code_only: str, struct_name: str) -> list[str]:
    """Extract top-level member variable names from 'struct <struct_name> { ... }'."""
    m = re.search(rf"\bstruct\s+(?:alignas\s*\([^)]*\)\s+)?{re.escape(struct_name)}\s*\{{", code_only)
    if not m:
        return []
    body, _ = _extract_brace_body(code_only, m.end())
    fields: list[str] = []
    for s in _extract_top_level_statements(body):
        if "static_assert" in s or "using " in s or "(" in s:
            continue
        s_no_init = re.split(r"=", s, maxsplit=1)[0].strip()
        m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", s_no_init)
        if not m_field:
            continue
        fname = m_field.group(1)
        if fname in {"const", "static", "constexpr", "inline", "struct", "enum"}:
            continue
        fields.append(fname)
    return fields


def _extract_gpu_structs(
    entry: IndexedFile,
    alignas16_only: bool = True,
) -> tuple[list[tuple[str, list[tuple[str, list[str]]]]], str]:
    """Return ([(struct_name, [(field_name, [getter_method_names]), ...]), ...], code_outside_structs)."""
    allow_host_fields: set[str] = set()
    for _ln, code, raw in entry.lines:
        if "// gpu-lint: allow-host-only" in raw:
            m_f = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*(?:=[^;]+)?;", code)
            if m_f:
                allow_host_fields.add(m_f.group(1))
    full_code = entry.code

    results: list[tuple[str, list[tuple[str, list[str]]]]] = []
    struct_spans: list[tuple[int, int]] = []
    if alignas16_only:
        struct_hdr_re = re.compile(
            r"\bstruct\s+alignas\s*\(\s*16\s*\)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
        )
    else:
        struct_hdr_re = re.compile(
            r"\bstruct\s+(?:alignas\s*\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\{"
        )
    for m in struct_hdr_re.finditer(full_code):
        sname = m.group(1)
        start = m.end()
        body, end_idx = _extract_brace_body(full_code, start)
        if end_idx < 0:
            continue
        struct_spans.append((m.start(), end_idx))

        # Extract inline methods inside the struct body (at brace depth 0 -> 1)
        methods: list[tuple[str, str]] = []
        top_level_chunks: list[str] = []
        cur_depth = 0
        seg_start = 0
        method_hdr_start = 0
        cur_mname = ""
        cur_mbody_start = 0
        for pos, ch in enumerate(body):
            if ch == "{":
                if cur_depth == 0:
                    hdr = body[method_hdr_start:pos]
                    if "(" in hdr:
                        m_fn = re.search(
                            r"([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*(?:const\s*)?$", hdr.strip()
                        )
                        cur_mname = m_fn.group(1) if m_fn else ""
                        cur_mbody_start = pos + 1
                    else:
                        cur_mname = ""
                        cur_mbody_start = pos + 1
                        top_level_chunks.append(body[seg_start:pos])
                cur_depth += 1
            elif ch == "}":
                cur_depth -= 1
                if cur_depth == 0:
                    if cur_mname:
                        methods.append((cur_mname, body[cur_mbody_start:pos]))
                    seg_start = pos + 1
                    method_hdr_start = pos + 1
            elif ch == ";" and cur_depth == 0:
                top_level_chunks.append(body[seg_start : pos + 1])
                seg_start = pos + 1
                method_hdr_start = pos + 1
        if seg_start < len(body) and cur_depth == 0:
            top_level_chunks.append(body[seg_start:])

        top_level = "".join(top_level_chunks)
        fields: list[tuple[str, list[str]]] = []
        for stmt in top_level.split(";"):
            s = stmt.strip()
            if not s or "static_assert" in s or "using " in s or "(" in s:
                continue
            s_no_init = re.split(r"=", s, maxsplit=1)[0].strip()
            m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", s_no_init)
            if not m_field:
                continue
            fname = m_field.group(1)
            if fname in allow_host_fields or fname.startswith("pad") or fname.endswith("Pad"):
                continue
            if fname in {"const", "static", "constexpr", "inline", "struct", "enum"}:
                continue
            getters = [
                mname
                for mname, mbody in methods
                if re.search(rf"\b{re.escape(fname)}\b", mbody)
                and not re.search(rf"\b{re.escape(fname)}\s*(?:[+\-*/%&|^]?=)(?!=)", mbody)
            ]
            fields.append((fname, getters))
        if fields:
            results.append((sname, fields))

    # Build header code with struct definitions blanked out so helper functions in the same header count as consumers
    outside_chunks: list[str] = []
    cursor = 0
    for s_start, s_end in sorted(struct_spans):
        if s_start > cursor:
            outside_chunks.append(full_code[cursor:s_start])
        cursor = max(cursor, s_end)
    if cursor < len(full_code):
        outside_chunks.append(full_code[cursor:])
    return results, "\n".join(outside_chunks)


def check_unwired_gpu_struct_fields(index: SourceIndex) -> list[str]:
    """Fail if any GPU struct field in auto-discovered alignas(16) headers is written on host but never read on GPU."""
    header_entries = index.gpu_struct_headers()
    struct_fields: list[tuple[str, IndexedFile, str, list[str]]] = []
    outside_code_by_rel: dict[str, str] = {}
    for hp in header_entries:
        structs, outside_code = _extract_gpu_structs(hp, alignas16_only=True)
        outside_code_by_rel[hp.rel] = outside_code
        for sname, fields in structs:
            for fname, getters in fields:
                struct_fields.append((sname, hp, fname, getters))
    if not struct_fields:
        return []

    host_dirs = {"scene", "lights", "accel", "media", "camera", "gpu", "display"}
    device_dirs = {
        "gpu",
        "materials",
        "lights",
        "media",
        "sampling",
        "spectral",
        "camera",
        "accel",
        "scene",
        "core",
    }

    unique_names = {f for _, _, f, _ in struct_fields}
    assign_any_re = re.compile(r"(?:\.|->)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:[+\-*/%&|^]?=)(?!=)")
    addr_any_re = re.compile(r"&\s*[A-Za-z0-9_\[\].>-]+(?:\.|->)\s*([A-Za-z_][A-Za-z0-9_]*)\b")
    read_any_re = re.compile(r"(?:\.|->)\s*([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*=(?!=))")
    call_any_re = re.compile(r"(?:\.|->)\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")

    written_sites: dict[str, list[str]] = {}
    device_reads: set[str] = set()
    device_calls: set[str] = set()

    for entry in index.src_files:
        rel_parts = entry.rel.split("/")[1:]
        top_sub = rel_parts[0] if rel_parts else ""
        if entry.ext == ".cpp" and (top_sub in host_dirs or entry.path.name == "main.cpp"):
            for line_no, code, _ in entry.lines:
                if not code.strip():
                    continue
                for fn in assign_any_re.findall(code):
                    if fn in unique_names:
                        written_sites.setdefault(fn, []).append(f"{entry.path}:{line_no}")
                for fn in addr_any_re.findall(code):
                    if fn in unique_names:
                        written_sites.setdefault(fn, []).append(f"{entry.path}:{line_no}")
        if entry.ext in CUDA_EXTS and top_sub in device_dirs:
            dev_code = outside_code_by_rel.get(entry.rel, entry.code)
            device_reads.update(read_any_re.findall(dev_code))
            device_calls.update(call_any_re.findall(dev_code))

    if not written_sites:
        return []

    errors: list[str] = []
    grandfathered_allow_host_only = {
        ("src/lights/physical_sky.cuh", "power"),
        ("src/lights/env_map.cuh", "power"),
        ("src/lights/light_bvh.cuh", "power"),
        ("src/materials/material.cuh", "proceduralNodeIdx"),
    }
    for hp in header_entries:
        for ln, _code, raw in hp.lines:
            if "// gpu-lint: allow-host-only" not in raw:
                continue
            code_part = raw.split("//", 1)[0].split("=", 1)[0].strip().rstrip(";")
            m_fn = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", code_part)
            fname = m_fn.group(1) if m_fn else ""
            if (hp.rel, fname) not in grandfathered_allow_host_only:
                errors.append(
                    f"{hp.rel}:{ln}: new '// gpu-lint: allow-host-only' on '{fname}' is forbidden; "
                    "split host-only authoring fields out of the alignas(16) GPU struct instead"
                )

    seen_field_err: set[tuple[str, str]] = set()
    for sname, hp, fname, getters in struct_fields:
        if fname not in written_sites:
            continue
        is_read = (fname in device_reads) or any(g in device_calls for g in getters)
        if not is_read and (sname, fname) not in seen_field_err:
            seen_field_err.add((sname, fname))
            errors.append(
                f"{written_sites[fname][0]}: {sname}::{fname} ({hp.rel}) "
                "is written on host but never read in any GPU/device consumer "
                "(split host-only fields out of the alignas(16) GPU struct)"
            )
    return errors


def check_cli_interactive_parity(index: SourceIndex) -> list[str]:
    """Enforce structural composition: CliOptions embeds LaunchOptions, LaunchOptions embeds RenderSettings."""
    main_cpp = index.get("src/main.cpp")
    preview_hpp = index.get("src/display/preview_window.hpp")
    wf_hpp = index.get("src/gpu/wavefront_integrator.hpp")
    if not main_cpp or not preview_hpp or not wf_hpp:
        return []

    cli_fields = _extract_struct_field_names(main_cpp.code, "CliOptions")
    launch_fields = _extract_struct_field_names(preview_hpp.code, "LaunchOptions")
    render_fields = set(_extract_struct_field_names(wf_hpp.code, "RenderSettings"))
    if not cli_fields or not launch_fields or not render_fields:
        return [
            "src/main.cpp: could not parse CliOptions, LaunchOptions, or RenderSettings for parity check"
        ]

    errors: list[str] = []
    if "launch" not in cli_fields:
        errors.append(
            "src/main.cpp: CliOptions must embed 'pbrt::LaunchOptions launch;' "
            "instead of duplicating interactive options"
        )
    if "render" not in launch_fields:
        errors.append(
            "src/display/preview_window.hpp: LaunchOptions must embed 'RenderSettings render;' "
            "instead of duplicating RenderSettings fields"
        )

    for fname in launch_fields:
        if fname in render_fields:
            errors.append(
                f"src/display/preview_window.hpp: LaunchOptions::{fname} duplicates "
                f"RenderSettings::{fname}; use LaunchOptions::render.{fname} instead"
            )

    for fname in cli_fields:
        if fname in HEADLESS_ONLY_CLI_FIELDS:
            continue
        errors.append(
            f"src/main.cpp: CliOptions::{fname} is declared flatly on CliOptions; "
            "place shared options on LaunchOptions (src/display/preview_window.hpp) or "
            "RenderSettings (src/gpu/wavefront_integrator.hpp)"
        )

    for line_no, code, _ in main_cpp.lines:
        if re.search(r"\bParseEnumDescriptor\s*\(", code):
            errors.append(
                f"src/main.cpp:{line_no}: silent fallback ParseEnumDescriptor() is forbidden in CLI parsing; "
                "use ParseCliEnumStrict() or TryParseEnumDescriptor() and exit on unknown values"
            )
    return errors


def check_scene_merge_coverage(index: SourceIndex) -> list[str]:
    """Fail if any std::vector member of SceneData is not referenced inside AppendSceneFromFile."""
    scene_hpp = index.get("src/scene/scene.hpp")
    loader_cpp = index.get("src/scene/scene_loader.cpp")
    if not scene_hpp or not loader_cpp:
        return []

    m_sd = re.search(r"\bstruct\s+SceneData\s*\{", scene_hpp.code)
    if not m_sd:
        return ["src/scene/scene.hpp: could not locate struct SceneData"]
    sd_body, _ = _extract_brace_body(scene_hpp.code, m_sd.end())

    vec_fields: list[str] = []
    for stmt in _extract_top_level_statements(sd_body):
        if "std::vector<" not in stmt:
            continue
        s_no_init = re.split(r"=", stmt, maxsplit=1)[0].strip()
        m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", s_no_init)
        if m_field:
            vec_fields.append(m_field.group(1))

    m_fn = re.search(r"\bbool\s+AppendSceneFromFile\s*\([^)]*\)\s*\{", loader_cpp.code)
    if not m_fn:
        return ["src/scene/scene_loader.cpp: could not locate AppendSceneFromFile"]
    fn_body, _ = _extract_brace_body(loader_cpp.code, m_fn.end())

    errors: list[str] = []
    for vname in vec_fields:
        if vname in SCENE_MERGE_SKIP_VECTORS:
            continue
        if not re.search(rf"\b{re.escape(vname)}\b", fn_body):
            errors.append(
                f"src/scene/scene.hpp: SceneData::{vname} (std::vector) is not referenced in "
                "AppendSceneFromFile (src/scene/scene_loader.cpp); merge and remap it for multi-file scenes"
            )
    return errors


def check_no_unconditional_tile_sync(index: SourceIndex) -> list[str]:
    """Fail if cudaStreamSynchronize/cudaDeviceSynchronize sits unguarded inside EnqueueTileBounceRange."""
    wf_cpp = index.get("src/gpu/wavefront_integrator.cpp")
    if not wf_cpp:
        return []

    stripped_lines = wf_cpp.lines
    code_full = wf_cpp.code
    line_starts = wf_cpp.line_starts

    m_fn = re.search(r"\bWavefrontIntegrator::EnqueueTileBounceRange\s*\([^)]*\)\s*\{", code_full)
    if not m_fn:
        return [
            "src/gpu/wavefront_integrator.cpp: could not locate WavefrontIntegrator::EnqueueTileBounceRange"
        ]
    body_start = m_fn.end()
    body, _ = _extract_brace_body(code_full, body_start)
    if not body:
        return []

    sync_re = re.compile(r"\b(cudaStreamSynchronize|cudaDeviceSynchronize)\s*\(")
    if not sync_re.search(body):
        return []

    scope_stack: list[str] = []
    errors: list[str] = []
    last_delim = 0
    sync_matches = list(sync_re.finditer(body))
    sync_idx = 0

    def classify_block(hdr: str) -> str:
        h = hdr.strip()
        if re.match(r"^(?:else\s+)?if\s*\(", h) or re.match(r"^else\b", h):
            return "if"
        if re.match(r"^(?:for|while)\s*\(", h) or h == "do":
            return "loop"
        if _classify_scope_header(h) == "lambda":
            return "lambda"
        return "block"

    for pos, ch in enumerate(body):
        while sync_idx < len(sync_matches) and sync_matches[sync_idx].start() == pos:
            sm = sync_matches[sync_idx]
            sync_idx += 1
            abs_pos = body_start + sm.start()
            line_no = bisect.bisect_right(line_starts, abs_pos)
            raw_line = stripped_lines[line_no - 1][2] if 1 <= line_no <= len(stripped_lines) else ""
            if "// gpu-lint: allow-tile-sync" in raw_line:
                continue
            last_loop = -1
            for si, kind in enumerate(scope_stack):
                if kind == "loop":
                    last_loop = si
            inner_scopes = scope_stack[last_loop + 1 :]
            stmt_prefix = body[last_delim:pos].strip()
            inline_if = bool(re.match(r"^(?:else\s+)?if\s*\(", stmt_prefix))
            if "if" not in inner_scopes and not inline_if:
                errors.append(
                    f"src/gpu/wavefront_integrator.cpp:{line_no}: unconditional '{sm.group(1)}' "
                    "inside WavefrontIntegrator::EnqueueTileBounceRange without an enclosing "
                    "'if (...)' guard at current loop/function depth "
                    "(or annotate '// gpu-lint: allow-tile-sync')"
                )
        if ch == "{":
            scope_stack.append(classify_block(body[last_delim:pos]))
            last_delim = pos + 1
        elif ch == "}":
            if scope_stack:
                scope_stack.pop()
            last_delim = pos + 1
        elif ch == ";":
            last_delim = pos + 1

    return errors


def check_optix_cwbvh_parity_guards(index: SourceIndex) -> list[str]:
    """Enforce OptiX/CWBVH8 extra-prim visibility helper usage and OptiX payload count headroom."""
    errors: list[str] = []
    optix_cu = index.get("src/accel/optix_programs.cu")
    optix_cpp = index.get("src/accel/optix_backend.cpp")
    if not optix_cu or not optix_cpp:
        return errors

    cu_code = optix_cu.code
    cpp_code = optix_cpp.code

    skip_funcs = {"__anyhit__sss_local", "__anyhit__sss_ignore"}
    prog_re = re.compile(
        r"\b(__intersection__[A-Za-z0-9_]+|__anyhit__sss_[A-Za-z0-9_]+)\s*\([^)]*\)\s*\{"
    )
    matched_extra_progs = 0
    for m in prog_re.finditer(cu_code):
        fn_name = m.group(1)
        if fn_name in skip_funcs:
            continue
        matched_extra_progs += 1
        body, end_idx = _extract_brace_body(cu_code, m.end())
        if end_idx < 0:
            errors.append(
                f"src/accel/optix_programs.cu: could not parse body of '{fn_name}' "
                "for IsExtraPrimVisible check (src/accel/extra_primitives.cuh)"
            )
            continue
        if not re.search(r"\bIsExtraPrimVisible\s*\(", body):
            errors.append(
                f"src/accel/optix_programs.cu: '{fn_name}' is missing IsExtraPrimVisible(...) "
                "from src/accel/extra_primitives.cuh; use IsExtraPrimVisible to maintain OptiX/CWBVH8 parity"
            )
    if matched_extra_progs == 0:
        errors.append(
            "src/accel/optix_programs.cu: found 0 extra-prim __intersection__*/__anyhit__sss_* "
            "programs for IsExtraPrimVisible parity check"
        )

    m_np = re.search(r"\bpipeCompileOpts\s*\.\s*numPayloadValues\s*=\s*(\d+)\s*u?\s*;", cpp_code)
    if not m_np:
        errors.append(
            "src/accel/optix_backend.cpp: could not parse pipeCompileOpts.numPayloadValues"
        )
    else:
        num_payload = int(m_np.group(1))
        used_slots = [int(k) for k in re.findall(r"\boptix(?:Get|Set)Payload_(\d+)\s*\(", cu_code)]
        if used_slots:
            max_slot = max(used_slots)
            if num_payload <= max_slot:
                errors.append(
                    f"src/accel/optix_backend.cpp: pipeCompileOpts.numPayloadValues={num_payload} "
                    f"must be > max payload slot {max_slot} used by optixGet/SetPayload_{max_slot} "
                    "in src/accel/optix_programs.cu"
                )

    raw_trace_re = re.compile(r"\boptixTrace\s*\([^;]*,\s*\d+u?\s*,\s*\d+u?\s*,\s*\d+u?\s*,", re.DOTALL)
    for m in raw_trace_re.finditer(cu_code):
        errors.append(
            "src/accel/optix_programs.cu: optixTrace(...) uses raw numeric SBT offset/stride/miss literals; "
            "use kOptixRay*, kOptixRayTypeCount, and kOptixMiss* from src/accel/optix_launch_params.cuh"
        )

    sentinel_re = re.compile(r"\bconstexpr\s+uint32_t\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*0xFFFFFFF[0-9A-Ea-e]u?\s*;")
    for entry in index.src_files:
        if entry.rel == "src/accel/bvh_common.cuh":
            continue
        for m in sentinel_re.finditer(entry.code):
            errors.append(
                f"{entry.rel}: sentinel constant '{m.group(1)}' duplicates a raw 0xFFFFFFF*u sentinel; "
                "alias the canonical kHitInst* constant from src/accel/bvh_common.cuh"
            )

    return errors


def check_threadfence_l1_coherence(index: SourceIndex) -> list[str]:
    """Fail if a CUDA function combines cross-CTA __threadfence() + atomics without L1-bypassing ops."""
    fence_re = re.compile(r"\b__threadfence\s*\(")
    atomic_re = re.compile(
        r"\b(?:atomicAdd|atomicSub|atomicExch|atomicCAS|atomicInc|atomicDec)\s*\("
    )
    ldcg_re = re.compile(r"\b__ldcg\s*\(")
    stcg_re = re.compile(r"\b__stcg\s*\(")
    volatile_re = re.compile(r"\bvolatile\b")
    cuda_atomic_re = re.compile(r"\bcuda::atomic\b")

    errors: list[str] = []
    for entry in index.src_files:
        if entry.ext not in CUDA_EXTS or not fence_re.search(entry.code):
            continue
        line_starts = entry.line_starts
        scopes = [s for s in _collect_scopes(entry.code) if s[2].startswith("func:")]
        for open_off, close_off, kind, _hdr in scopes:
            body = entry.code[open_off + 1 : close_off]
            if not fence_re.search(body) or not atomic_re.search(body):
                continue
            start_line = bisect.bisect_right(line_starts, open_off)
            end_line = bisect.bisect_right(line_starts, close_off)
            raw_span = "\n".join(
                entry.lines[ln - 1][2]
                for ln in range(max(1, start_line), min(len(entry.lines), end_line) + 1)
            )
            if "// gpu-lint: allow-threadfence-l1" in raw_span:
                continue
            has_cg = bool(ldcg_re.search(body)) and bool(stcg_re.search(body))
            has_bypass = has_cg or bool(volatile_re.search(body)) or bool(
                cuda_atomic_re.search(body)
            )
            if not has_bypass:
                fn_name = kind[len("func:") :]
                errors.append(
                    f"{entry.rel}:{start_line}: '{fn_name}' uses cross-CTA __threadfence() with atomics "
                    "without L1-bypassing global memory ops; use __ldcg/__stcg (or volatile / cuda::atomic) "
                    "to bypass sm_86 L1 cache on cross-CTA producer/consumer buffers "
                    "(or mark '// gpu-lint: allow-threadfence-l1')"
                )
    return errors


def check_scene_invalidation_and_anim_merge(index: SourceIndex) -> list[str]:
    """Enforce animation merge coverage, mesh topology invalidation, and atomic MaterialX append."""
    errors: list[str] = []

    anim_hpp = index.get("src/scene/animation.hpp")
    anim_cpp = index.get("src/scene/animation.cpp")
    if anim_hpp and anim_cpp:
        hpp_code = anim_hpp.code
        cpp_code = anim_cpp.code
        m_fn = re.search(r"\bvoid\s+AppendSceneAnimation\s*\([^)]*\)\s*\{", cpp_code)
        if not m_fn:
            errors.append("src/scene/animation.cpp: could not locate AppendSceneAnimation")
        else:
            fn_body, _ = _extract_brace_body(cpp_code, m_fn.end())

            m_sad = re.search(r"\bstruct\s+SceneAnimationData\s*\{", hpp_code)
            if not m_sad:
                errors.append("src/scene/animation.hpp: could not locate struct SceneAnimationData")
            else:
                sad_body, _ = _extract_brace_body(hpp_code, m_sad.end())
                for stmt in _extract_top_level_statements(sad_body):
                    if "std::vector<" not in stmt:
                        continue
                    s_no_init = re.split(r"=", stmt, maxsplit=1)[0].strip()
                    m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", s_no_init)
                    if m_field:
                        vname = m_field.group(1)
                        if not re.search(rf"\b{re.escape(vname)}\b", fn_body):
                            errors.append(
                                f"src/scene/animation.hpp: SceneAnimationData::{vname} (std::vector) "
                                "is not referenced in AppendSceneAnimation (src/scene/animation.cpp)"
                            )

            m_node = re.search(r"\bstruct\s+AnimNode\s*\{", hpp_code)
            if not m_node:
                errors.append("src/scene/animation.hpp: could not locate struct AnimNode")
            else:
                node_body, _ = _extract_brace_body(hpp_code, m_node.end())
                node_index_vecs: list[str] = []
                for stmt in _extract_top_level_statements(node_body):
                    if "std::vector<" not in stmt:
                        continue
                    s_no_init = re.split(r"=", stmt, maxsplit=1)[0].strip()
                    m_field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", s_no_init)
                    if m_field and m_field.group(1).endswith("Indices"):
                        node_index_vecs.append(m_field.group(1))
                for required_idx in ("instanceIndices", "cameraIndices", "punctualLightIndices"):
                    if required_idx not in node_index_vecs:
                        node_index_vecs.append(required_idx)
                for iname in node_index_vecs:
                    if not re.search(rf"\b{re.escape(iname)}\b", fn_body):
                        errors.append(
                            f"src/scene/animation.hpp: AnimNode::{iname} is not remapped in "
                            "AppendSceneAnimation (src/scene/animation.cpp)"
                        )

    scene_hpp = index.get("src/scene/scene.hpp")
    if scene_hpp:
        m_inv = re.search(
            r"\bvoid\s+InvalidateMeshTopologyDerivedData\s*\([^)]*\)\s*\{", scene_hpp.code
        )
        if not m_inv:
            errors.append(
                "src/scene/scene.hpp: SceneData::InvalidateMeshTopologyDerivedData(...) not found"
            )
        else:
            inv_body, _ = _extract_brace_body(scene_hpp.code, m_inv.end())
            required_clears = (
                "deformBindings",
                "triMotion",
                "triNormalMotion",
                "triKeyVerts",
                "triKeyNormals",
                "blasTriMotion",
                "blasTriNormalMotion",
            )
            for fname in required_clears:
                if not re.search(rf"\b{re.escape(fname)}\s*\.\s*clear\s*\(", inv_body):
                    errors.append(
                        f"src/scene/scene.hpp: SceneData::InvalidateMeshTopologyDerivedData "
                        f"must call '{fname}.clear()' when mesh topology changes"
                    )

    mtlx_load_re = re.compile(r"\bLoadMaterialX(?:File|String)\s*\(")
    mtlx_append_re = re.compile(r"\bAppendMaterialXResult\s*\(")
    for entry in index.src_files:
        if (
            not entry.rel.startswith("src/scene/loaders/")
            or entry.ext != ".cpp"
            or entry.path.name == "mtlx_loader.cpp"
        ):
            continue
        if mtlx_load_re.search(entry.code) and not mtlx_append_re.search(entry.code):
            errors.append(
                f"{entry.rel}: calls LoadMaterialXFile/LoadMaterialXString without "
                "AppendMaterialXResult(...); use AppendMaterialXResult (src/scene/loaders/mtlx_loader.hpp) "
                "to atomically append materials, extraMaterials, and materialExt"
            )

    return errors


def check_material_sidecar_encapsulation(index: SourceIndex) -> list[str]:
    """Forbid raw mutations of SceneData parallel material arrays outside SceneData methods and AppendSceneFromFile."""
    raw_mat_re = re.compile(
        r"(?:\.|->)\s*(?:materials\s*\.\s*(?:push_back|emplace_back|insert)"
        r"|materialExt\s*\.\s*(?:push_back|emplace_back|resize|insert)"
        r"|materialSpectral\s*\.\s*(?:push_back|emplace_back|resize|insert))\s*\("
    )
    errors: list[str] = []
    for entry in index.src_files:
        if entry.rel == "src/scene/scene.hpp":
            continue
        skip_range: tuple[int, int] | None = None
        if entry.rel == "src/scene/scene_loader.cpp":
            m_fn = re.search(r"\bbool\s+AppendSceneFromFile\s*\([^)]*\)\s*\{", entry.code)
            if m_fn:
                _body, end_off = _extract_brace_body(entry.code, m_fn.end())
                if end_off > 0:
                    line_starts = entry.line_starts
                    skip_range = (
                        bisect.bisect_right(line_starts, m_fn.start()),
                        bisect.bisect_right(line_starts, end_off),
                    )
        for line_no, code, _raw in entry.lines:
            if skip_range is not None and skip_range[0] <= line_no <= skip_range[1]:
                continue
            m = raw_mat_re.search(code)
            if m:
                errors.append(
                    f"{entry.rel}:{line_no}: direct parallel material vector mutation '{m.group(0).strip()}'; "
                    "use SceneData::AddMaterial / EnsureMaterialExt / CloneMaterial (src/scene/scene.hpp) "
                    "so materials, materialExt, and materialSpectral stay aligned"
                )
    return errors


def check_gpu_struct_zero_padding(index: SourceIndex) -> list[str]:
    """Enforce default member initializers on all pad*/*Pad fields of alignas(16) GPU structs."""
    errors: list[str] = []
    pad_re = re.compile(r"\b(pad[A-Za-z0-9_]*|[A-Za-z0-9_]+Pad)\s*(?:\[[^\]]*\])?\s*$")
    for hp in index.gpu_struct_headers():
        for m in re.finditer(
            r"\bstruct\s+alignas\s*\(\s*16\s*\)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", hp.code
        ):
            sname = m.group(1)
            body, _ = _extract_brace_body(hp.code, m.end())
            for stmt in _extract_top_level_statements(body):
                if "(" in stmt or "static_assert" in stmt or "using " in stmt:
                    continue
                s = stmt.rstrip(";").strip()
                if "=" in s or "{" in s:
                    continue
                m_pad = pad_re.search(s)
                if m_pad:
                    errors.append(
                        f"{hp.rel}: {sname}::{m_pad.group(1)} lacks a default zero initializer "
                        "(add '= 0u' / '= 0.0f' / '{0.0f, 0.0f}' so raw-byte hashing/memcpy never reads garbage)"
                    )
    return errors


def check_canonical_helpers(index: SourceIndex) -> list[str]:
    """Forbid local redefinitions of canonical math/IO/noinline helpers outside their single source of truth."""
    errors: list[str] = []
    noinline_macro_re = re.compile(
        r"^\s*#\s*define\s+(PBRT_[A-Z0-9_]*NOINLINE|PBRT_DEVICE_COLD)\b"
    )
    local_color_fp16_re = re.compile(
        r"\b(?:float|uint16_t)\s+(HalfToFloat|FloatToHalf|FloatToHalfBits|SRGBToLinear[A-Za-z0-9_]*|LinearToSRGB[A-Za-z0-9_]*)\s*\("
    )
    local_io_re = re.compile(
        r"\bstd::string\s+(ToLowerStr|ToLowerAscii|ToUpperAscii|TrimStr|TrimWhitespace|TrimAscii|LowerExt)\s*\("
    )
    local_normal_decode_re = re.compile(
        r"\bfloat\s+nx\s*=\s*[A-Za-z_][A-Za-z0-9_]*\.x\s*\*\s*2\.0f\s*-\s*1\.0f\b"
    )
    local_warp_atomic_re = re.compile(r"\buint32_t\s+(WarpAtomicInc[A-Za-z0-9_]*)\s*\(")
    for entry in index.src_files:
        rel = entry.rel
        for line_no, code, raw in entry.lines:
            if rel != "src/core/cuda_check.cuh":
                m_mac = noinline_macro_re.match(raw)
                if m_mac:
                    errors.append(
                        f"{rel}:{line_no}: duplicate noinline macro '{m_mac.group(1)}'; "
                        "use PBRT_HD_NOINLINE or PBRT_D_NOINLINE from src/core/cuda_check.cuh"
                    )
            if rel != "src/core/math.cuh":
                m_cf = local_color_fp16_re.search(code)
                if m_cf:
                    errors.append(
                        f"{rel}:{line_no}: duplicate FP16/sRGB helper '{m_cf.group(1)}'; "
                        "use HalfToFloat/FloatToHalf/SRGBToLinear/LinearToSRGB from src/core/math.cuh"
                    )
            if rel != "src/core/io_utils.hpp":
                m_io = local_io_re.search(code)
                if m_io:
                    errors.append(
                        f"{rel}:{line_no}: duplicate string/path helper '{m_io.group(1)}'; "
                        "use ToLowerAscii/ToUpperAscii/TrimAscii/LowerExtension from src/core/io_utils.hpp"
                    )
            if rel != "src/materials/material.cuh":
                if local_normal_decode_re.search(code):
                    errors.append(
                        f"{rel}:{line_no}: duplicated tangent-space normal decode; "
                        "use DecodeTangentNormalTexel() from src/materials/material.cuh so BC5S signed and 2-channel normals stay in sync"
                    )
            if rel != "src/gpu/wavefront_hit_shade.cuh":
                m_wa = local_warp_atomic_re.search(code)
                if m_wa:
                    errors.append(
                        f"{rel}:{line_no}: duplicate warp-atomic helper '{m_wa.group(1)}'; "
                        "use pointer-partitioned WarpAtomicInc() from src/gpu/wavefront_hit_shade.cuh"
                    )
    hit_shade = index.get("src/gpu/wavefront_hit_shade.cuh")
    if hit_shade:
        m_wa_fn = re.search(r"\bWarpAtomicInc\s*\([^)]*\)\s*\{", hit_shade.code)
        if m_wa_fn:
            wa_body, _ = _extract_brace_body(hit_shade.code, m_wa_fn.end())
            if "__match_any_sync" not in wa_body:
                errors.append(
                    "src/gpu/wavefront_hit_shade.cuh: WarpAtomicInc() must partition active lanes "
                    "by counter pointer with __match_any_sync to prevent divergent warp counter corruption"
                )
    return errors


QMC_CALL_RE = re.compile(
    r"\b(SampleQmc[12]D|SobolSample[12]D|ZSobolSample[12]D)\s*\("
)
RAW_QMC_FORMULA_RE = re.compile(
    r"\b(?:basePair|qmcBase)\s*=\s*(?:\d+u?\s*\+\s*depth\s*\*\s*\d+u?|depth\s*\*\s*\d+u?)"
)


def _split_top_level_args(args_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(args_str):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(args_str[start:idx].strip())
            start = idx + 1
    tail = args_str[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def check_qmc_dim_layout(index: SourceIndex) -> list[str]:
    """Enforce typed QmcDim1D/QmcDim2D layout helpers in src/gpu/ to prevent QMC dim/pair collisions."""
    errors: list[str] = []
    for entry in index.src_files:
        if not entry.rel.startswith("src/gpu/") or entry.ext not in CUDA_EXTS:
            continue
        code = entry.code
        n = len(code)
        line_starts = entry.line_starts
        for ln, line_code, raw in entry.lines:
            if "// gpu-lint: allow-raw-qmc-dim" in raw:
                continue
            if RAW_QMC_FORMULA_RE.search(line_code):
                errors.append(
                    f"{entry.rel}:{ln}: raw bounce/SSS QMC basePair formula is forbidden; "
                    "use QmcBounce(depth) / QmcEquiangular(depth) / QmcSss(depth, sssStep) "
                    "from src/sampling/sampler.cuh"
                )
        for m in QMC_CALL_RE.finditer(code):
            fn_name = m.group(1)
            open_idx = m.end() - 1
            depth = 1
            j = open_idx + 1
            while j < n and depth > 0:
                ch = code[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                continue
            args = _split_top_level_args(code[open_idx + 1 : j - 1])
            if len(args) < 2:
                continue
            dim_arg = args[1]
            ln = bisect.bisect_right(line_starts, open_idx)
            raw_line = entry.lines[ln - 1][2] if 1 <= ln <= len(entry.lines) else ""
            if "// gpu-lint: allow-raw-qmc-dim" in raw_line:
                continue
            is_raw_lit = bool(re.fullmatch(r"\d+[uUlL]*", dim_arg))
            has_raw_arith = bool(re.search(r"[+\-*/]", dim_arg))
            if is_raw_lit or has_raw_arith:
                errors.append(
                    f"{entry.rel}:{ln}: raw QMC dimension expression '{dim_arg}' in {fn_name}(...); "
                    "use QmcPrimaryDims / QmcBounce / QmcEquiangular / QmcSss / QmcSmsDims / "
                    "QmcRestirDims from src/sampling/sampler.cuh"
                )
    return errors


def check_shadow_ray_sidecar_writes(index: SourceIndex) -> list[str]:
    """Ensure every direct PushShadowRaySlot() caller outside wavefront_common.cuh writes both shadowLinkMask and shadowPassTag."""
    errors: list[str] = []
    call_re = re.compile(r"\bPushShadowRaySlot\s*\(")
    for entry in index.src_files:
        if entry.ext not in CUDA_EXTS or entry.rel == "src/gpu/wavefront_common.cuh":
            continue
        call_lines = [ln for ln, code, _ in entry.lines if call_re.search(code)]
        if not call_lines:
            continue
        for call_ln in call_lines:
            window_lines = [
                code for ln, code, _ in entry.lines if call_ln <= ln <= call_ln + 30
            ]
            window = "\n".join(window_lines)
            missing = [
                field
                for field in ("shadowLinkMask", "shadowPassTag")
                if field not in window
            ]
            if missing:
                errors.append(
                    f"{entry.rel}:{call_ln}: direct PushShadowRaySlot() missing {', '.join(missing)} initialization; "
                    "use PushShadowRay() or initialize both shadowLinkMask and shadowPassTag immediately after PushShadowRaySlot()"
                )
    return errors


def check_optix_cmake_depends(index: SourceIndex) -> list[str]:
    """Verify every workspace header transitively included by optix_programs.cu is listed in CMakeLists.txt DEPENDS."""
    optix_src = index.get("src/accel/optix_programs.cu")
    cmake_path = index.root / "CMakeLists.txt"
    if not optix_src or not cmake_path.exists():
        return []

    inc_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
    src_root = index.resolved_root / "src"
    visited: set[Path] = set()
    stack: list[Path] = [optix_src.path.resolve()]
    included_rel: set[str] = set()

    while stack:
        cur = stack.pop()
        if cur in visited or not cur.exists():
            continue
        visited.add(cur)
        cached = index.by_path.get(cur)
        txt = cached.text if cached is not None else cur.read_text(encoding="utf-8", errors="replace")
        for m in inc_re.finditer(txt):
            inc = m.group(1)
            cand = (src_root / inc).resolve()
            if not cand.exists():
                cand = (cur.parent / inc).resolve()
            if cand.exists():
                try:
                    rel = cand.relative_to(index.resolved_root).as_posix()
                except ValueError:
                    continue
                if rel.startswith("src/"):
                    included_rel.add(rel)
                    if cand not in visited:
                        stack.append(cand)

    cmake_txt = cmake_path.read_text(encoding="utf-8", errors="replace")
    m_cmd = re.search(
        r'add_custom_command\s*\(\s*OUTPUT\s+"\$\{OPTIX_IR_FILE\}".*?DEPENDS(.*?)COMMENT',
        cmake_txt,
        re.DOTALL,
    )
    if not m_cmd:
        return ["CMakeLists.txt: could not locate OPTIX_IR_FILE DEPENDS block"]

    dep_block = m_cmd.group(1)
    listed = set(re.findall(r"\$\{CMAKE_SOURCE_DIR\}/(src/[^\s\"')]+)", dep_block))
    missing = sorted(included_rel - listed)
    return [
        f"CMakeLists.txt: OPTIX_IR_FILE DEPENDS is missing transitively included header '{m}'"
        for m in missing
    ]


def check_decisions_and_repo_hygiene(root: Path) -> list[str]:
    """Validate decisions.tsv format and warn on mixed timezone offsets or untracked source files."""
    errors: list[str] = []
    decisions_path = root / "decisions.tsv"
    if decisions_path.exists():
        raw_lines = decisions_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if raw_lines:
            expected_hdr = "ts\tphase\tdecision\twhy\tevidence\tresult"
            if raw_lines[0].strip() != expected_hdr:
                errors.append(
                    f"decisions.tsv:1: invalid header (expected '{expected_hdr}')"
                )
            iso_re = re.compile(
                r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})$"
            )
            latest_start_idx = 1
            for idx in range(1, len(raw_lines)):
                ln = raw_lines[idx]
                if not ln.strip():
                    continue
                cols = ln.split("\t")
                if len(cols) != 6:
                    errors.append(
                        f"decisions.tsv:{idx + 1}: expected 6 tab-separated columns, got {len(cols)}"
                    )
                    continue
                ts, phase, decision, why, evidence, result = cols
                if not iso_re.match(ts):
                    errors.append(
                        f"decisions.tsv:{idx + 1}: invalid ISO8601 timestamp '{ts}'"
                    )
                if not all(c.strip() for c in (phase, decision, why, evidence, result)):
                    errors.append(f"decisions.tsv:{idx + 1}: empty required cell")
                if phase.strip() == "start":
                    latest_start_idx = idx

            tz_set: set[str] = set()
            for idx in range(latest_start_idx, len(raw_lines)):
                ln = raw_lines[idx]
                if not ln.strip():
                    errors.append(
                        f"decisions.tsv:{idx + 1}: blank line inside latest run stretch is forbidden "
                        "(append rows without leading extra newlines)"
                    )
                    continue
                cols = ln.split("\t")
                if len(cols) == 6 and iso_re.match(cols[0]):
                    tz_set.add("Z" if cols[0].endswith("Z") else cols[0][-6:])
            if len(tz_set) > 1:
                print(
                    f"[WARN] decisions.tsv: mixed timestamp offsets in latest run stretch: {sorted(tz_set)} (prefer uniform UTC 'Z')",
                    file=sys.stderr,
                )

    roadmap_path = root / "docs" / "ROADMAP.md"
    if roadmap_path.exists():
        rtxt = roadmap_path.read_text(encoding="utf-8", errors="replace")
        has_uncommitted_done = "| Done | `main` |" in rtxt
        try:
            proc = subprocess.run(
                ["git", "status", "--porcelain", "--", "src", "tests"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                untracked = [
                    line[3:].strip()
                    for line in proc.stdout.splitlines()
                    if line.startswith("?? ")
                    and Path(line[3:].strip()).suffix.lower() in CPP_EXTS
                ]
                if untracked and has_uncommitted_done:
                    print(
                        f"[WARN] repo-hygiene: docs/ROADMAP.md marks a milestone Done while untracked source files exist: {untracked}",
                        file=sys.stderr,
                    )
        except OSError:
            pass

    try:
        ref_proc = subprocess.run(
            ["git", "for-each-ref", "--format=%(refname)", "refs/heads/origin"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if ref_proc.returncode == 0:
            for full_ref in [s.strip() for s in ref_proc.stdout.splitlines() if s.strip()]:
                branch_name = full_ref.removeprefix("refs/heads/")
                errors.append(
                    f"git: local branch '{branch_name}' shadows remote tracking ref "
                    f"'refs/remotes/{branch_name}'; delete it with 'git branch -D {branch_name}'"
                )
    except OSError:
        pass

    claude_md = root / "CLAUDE.md"
    if claude_md.exists():
        ctxt = claude_md.read_text(encoding="utf-8", errors="replace")
        if "_Add your build and test commands here_" in ctxt or "# npm install" in ctxt:
            errors.append(
                "CLAUDE.md: contains unedited template placeholder text; delegate to AGENTS.md instead"
            )

    return errors


FAST_MATH_FLAG_RE = re.compile(
    r"(?:--?use_fast_math|--?ftz\s*=\s*true|--?prec-div\s*=\s*false|--?prec-sqrt\s*=\s*false)\b"
)
DEVICE_HEAP_RE = re.compile(r"(?<![.\w>])\b(malloc|calloc|realloc|free)\s*\(")
DEVICE_NEW_RE = re.compile(r"\bnew\s+(?:\([^)]*\)\s*)?[A-Za-z_]")
DEVICE_FN_QUAL_RE = re.compile(r"\b(?:__device__|__global__|PBRT_HD|PBRT_D|PBRT_HD_NOINLINE|PBRT_D_NOINLINE)\b")


def check_no_fast_math(root: Path) -> list[str]:
    """Forbid global NVCC fast-math flags in build config (breaks OffsetRayOrigin error bounds & NaN/Inf guards)."""
    errors: list[str] = []
    candidates = [root / "CMakeLists.txt", root / "CMakePresets.json"]
    for p in candidates:
        if not p.exists():
            continue
        rel = p.relative_to(root).as_posix()
        for ln, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            code = raw.split("#", 1)[0] if p.suffix.lower() in {".txt", ".cmake"} else raw
            for m in FAST_MATH_FLAG_RE.finditer(code):
                errors.append(
                    f"{rel}:{ln}: global fast-math flag '{m.group(0)}' is forbidden "
                    "(breaks OffsetRayOrigin Gamma(n) error bounds and NaN/Inf guards; "
                    "use explicit __fdividef/__cosf only where precision loss is proven safe)"
                )
    return errors


def check_cuda_device_hygiene(entry: IndexedFile) -> list[str]:
    """Enforce zero virtual dispatch/heap allocs, checked <<<>>> launches, and named-namespace __global__ kernels."""
    parts_low = [part.lower() for part in entry.path.parts]
    if "third_party" in parts_low or "tests" in parts_low:
        return []

    errors: list[str] = []
    for line_no, code, raw in entry.lines:
        stripped = code.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "// gpu-lint: allow-device-construct" in raw:
            continue
        if re.search(r"\bvirtual\b", code):
            errors.append(
                f"{entry.path}:{line_no}: 'virtual' is forbidden in CUDA files "
                "(partition by MaterialCategory or tagged enum instead)"
            )
        if re.search(r"\bstd::function\b", code):
            errors.append(
                f"{entry.path}:{line_no}: 'std::function' is forbidden in CUDA files "
                "(use templates or tagged enum dispatch instead)"
            )
        m_heap = DEVICE_HEAP_RE.search(code)
        if m_heap:
            errors.append(
                f"{entry.path}:{line_no}: '{m_heap.group(1)}()' is forbidden in CUDA files "
                "(pre-allocate device memory via DeviceBuffer on host)"
            )
        if DEVICE_NEW_RE.search(code):
            errors.append(
                f"{entry.path}:{line_no}: operator 'new' is forbidden in CUDA files "
                "(use stack values or host-allocated DeviceBuffer)"
            )

    code_full = entry.code
    line_starts = entry.line_starts

    for m_ns in re.finditer(r"\bnamespace\s*\{", code_full):
        body, _end = _extract_brace_body(code_full, m_ns.end())
        for m_glob in re.finditer(r"\b__global__\b", body):
            pos = m_ns.end() + m_glob.start()
            ln = bisect.bisect_right(line_starts, pos)
            errors.append(
                f"{entry.path}:{ln}: __global__ kernel inside anonymous namespace is forbidden "
                "(triggers MSVC C4211 under /W4 /WX; declare in a named namespace like 'namespace pbrt::kernels')"
            )

    if "<<<" in code_full or "std::vector" in code_full:
        scopes = _collect_scopes(code_full)

        if "std::vector" in code_full:
            for m_vec in re.finditer(r"\bstd::vector\b", code_full):
                pos = m_vec.start()
                ln = bisect.bisect_right(line_starts, pos)
                enclosing = [s for s in scopes if s[0] < pos < s[1]]
                enclosing.sort(key=lambda s: s[1] - s[0])
                if enclosing and DEVICE_FN_QUAL_RE.search(enclosing[0][3]):
                    errors.append(
                        f"{entry.path}:{ln}: 'std::vector' is forbidden inside device function {enclosing[0][2]} "
                        "(pass raw device pointers or Queue::View)"
                    )

        if "<<<" in code_full:
            for m_launch in re.finditer(r"<<<", code_full):
                pos = m_launch.start()
                ln = bisect.bisect_right(line_starts, pos)
                raw_line = entry.lines[ln - 1][2] if 1 <= ln <= len(entry.lines) else ""
                if "// gpu-lint: allow-unchecked-launch" in raw_line:
                    continue
                enclosing = [s for s in scopes if s[0] < pos < s[1]]
                enclosing.sort(key=lambda s: s[1] - s[0])
                if not enclosing:
                    errors.append(
                        f"{entry.path}:{ln}: kernel launch '<<<...>>>' outside function scope has no CUDA_CHECK_LAST()"
                    )
                    continue
                _open_off, close_off, kind, _hdr = enclosing[0]
                tail = code_full[pos:close_off]
                ck = tail.find("CUDA_CHECK_LAST")
                if ck < 0:
                    errors.append(
                        f"{entry.path}:{ln}: kernel launch '<<<...>>>' in {kind} is missing CUDA_CHECK_LAST() "
                        "(add CUDA_CHECK_LAST() after launch)"
                    )
                elif re.search(r"\breturn\b", tail[:ck]):
                    errors.append(
                        f"{entry.path}:{ln}: 'return' occurs after kernel launch in {kind} before CUDA_CHECK_LAST() "
                        "(call CUDA_CHECK_LAST() before returning)"
                    )

    return errors


def check_indexed_file(entry: IndexedFile) -> list[str]:
    errors: list[str] = []
    if entry.ext not in CPP_EXTS:
        return []

    is_cuda_file = entry.ext in CUDA_EXTS
    is_cuda_check_header = entry.path.name == "cuda_check.cuh"

    for line_no, code, raw in entry.lines:
        stripped = code.strip()
        if not stripped:
            continue

        if not is_cuda_check_header and "// gpu-lint: allow-unchecked-cuda" not in raw:
            for m in CUDA_CALL_RE.finditer(code):
                prefix = code[: m.start()]
                if "CUDA_CHECK" not in prefix:
                    errors.append(
                        f"{entry.path}:{line_no}: unchecked CUDA API call '{m.group(1)}' "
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
                f"{entry.path}:{line_no}: forbidden 'double' in CUDA file "
                "(use float, or add '// gpu-lint: allow-fp64' if justified)"
            )

        for m in BARE_FLOAT_RE.finditer(code):
            errors.append(
                f"{entry.path}:{line_no}: bare FP64 literal '{m.group(0)}' in CUDA file "
                "(append 'f' suffix for FP32)"
            )

    parts_low = [part.lower() for part in entry.path.parts]
    if (
        entry.ext in {".cuh", ".hpp"}
        and "third_party" not in entry.path.parts
        and "src" in parts_low
        and GPU_ALIGNAS16_STRUCT_RE.search(entry.code)
        and "static_assert" not in entry.code
    ):
        errors.append(
            f"{entry.path}:1: GPU struct header declaring alignas(16) struct(s) must contain "
            "static_assert size/alignment checks"
        )

    if "tests" in parts_low:
        errors.extend(check_test_aov_downloads(entry))

    if is_cuda_file:
        errors.extend(check_stochastic_rng_seeds(entry.path, entry.lines))
        errors.extend(check_cuda_device_hygiene(entry))

    if "src" in parts_low:
        errors.extend(check_unsequenced_mutating_rng_calls(entry))

    return errors


def check_file(path: Path) -> list[str]:
    if path.suffix.lower() not in CPP_EXTS:
        return []
    try:
        entry = _index_file(path, path.as_posix())
    except OSError as exc:
        return [f"{path}: failed to read file: {exc}"]
    return check_indexed_file(entry)


def _arch_sort_key(arch: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", arch)
    return (int(m.group(1)) if m else 0, arch)


def _is_production_kernel(symbol: str) -> bool:
    return "_ZN4pbrt7kernels" in symbol or "pbrt::kernels::" in symbol


def check_cuobjdump_exe(
    exe_path: Path,
    root: Path | None = None,
    index: SourceIndex | None = None,
    require_production: bool = True,
    emit_headroom: bool = True,
) -> tuple[list[str], list[str]]:
    """Inspect compiled CUDA kernels inside an executable using cuobjdump -res-usage."""
    errors: list[str] = []
    summary: list[str] = []
    parsed, err = _toolchain.parse_cuobjdump(exe_path)
    if err is not None:
        return [err], []

    for k in parsed:
        local_b = k["local_bytes"]
        if local_b > 0:
            cur_arch = k["arch"]
            arch_tag = f" [{cur_arch}]" if cur_arch != "unknown" else ""
            errors.append(
                f"cuobjdump register spill in '{k['symbol']}' ({exe_path.name}){arch_tag}: "
                f"{local_b}B local/spill ({k['registers']} regs)"
            )

    prod_kernels = [k for k in parsed if _is_production_kernel(k["symbol"])]
    extra_kernels = [k for k in parsed if not _is_production_kernel(k["symbol"])]
    if require_production and not prod_kernels:
        errors.append(
            f"0 production wavefront kernels found in '{exe_path}' via cuobjdump -res-usage"
        )
        return errors, summary
    if not parsed:
        errors.append(f"0 CUDA kernels found in '{exe_path}' via cuobjdump -res-usage")
        return errors, summary

    inspect_kernels = prod_kernels if (prod_kernels and not extra_kernels) else parsed
    arches = sorted({k["arch"] for k in inspect_kernels if k["arch"] != "unknown"}, key=_arch_sort_key)
    multi_arch = len(arches) > 1

    per_sym: dict[str, tuple[int, int, str]] = {}
    for k in inspect_kernels:
        sym = k["symbol"]
        regs = k["registers"]
        local_b = k["local_bytes"]
        arch = k["arch"]
        prev = per_sym.get(sym)
        if prev is None:
            per_sym[sym] = (regs, local_b, arch)
        else:
            prev_regs, prev_loc, prev_arch = prev
            best_loc = max(prev_loc, local_b)
            if regs > prev_regs:
                per_sym[sym] = (regs, best_loc, arch)
            else:
                per_sym[sym] = (prev_regs, best_loc, prev_arch)

    max_regs = max(k["registers"] for k in inspect_kernels)
    total_spills = sum(k["local_bytes"] for k in inspect_kernels)
    prod_unique = len({k["symbol"] for k in prod_kernels})
    extra_unique = len({k["symbol"] for k in extra_kernels})
    scope_desc = (
        f"{prod_unique} production + {extra_unique} extra kernels"
        if extra_unique > 0
        else f"{len(per_sym)} production kernels"
    )
    if multi_arch:
        summary.append(
            f"  [cuobjdump fallback: {exe_path.name}] {scope_desc} across "
            f"{len(arches)} arches ({', '.join(arches)}; {len(inspect_kernels)} entries), "
            f"max {max_regs} regs, {total_spills}B spills"
        )
    else:
        arch_note = f" ({arches[0]})" if arches else ""
        summary.append(
            f"  [cuobjdump fallback: {exe_path.name}] {scope_desc} inspected{arch_note}, "
            f"max {max_regs} regs, {total_spills}B spills"
        )
    for sym, (regs, local_b, peak_arch) in sorted(per_sym.items(), key=lambda kv: (-kv[1][0], kv[0]))[:8]:
        arch_tag = f" [{peak_arch}]" if multi_arch and peak_arch != "unknown" else ""
        summary.append(f"    {sym}: {regs} regs{arch_tag}, {local_b}B local/spill")

    if emit_headroom and root is not None and prod_kernels:
        cu_texts = (
            [f.text for f in index.src_files if f.rel.startswith("src/gpu/") and f.ext == ".cu"]
            if index is not None
            else None
        )
        lb_map = _toolchain.parse_launch_bounds_map(root, cu_texts=cu_texts)
        tight: list[tuple[int, str, int, int, int, int, str]] = []
        for sym, (regs, _local_b, peak_arch) in per_sym.items():
            if not _is_production_kernel(sym):
                continue
            base = _toolchain.demangle_kernel_base(sym)
            lb = lb_map.get(base)
            if lb is not None:
                tpb, min_blks, ceiling = lb
                headroom = ceiling - regs
                if headroom <= 6:
                    tight.append((headroom, base, regs, ceiling, tpb, min_blks, peak_arch))
        if tight:
            tight.sort(key=lambda x: (x[0], -x[2], x[1]))
            arch_hdr = ", ".join(arches) if arches else "sm_86"
            summary.append(
                f"  [HEADROOM] Tight {arch_hdr} register headroom (<=6 regs to launch_bounds ceiling):"
            )
            for headroom, base, regs, ceiling, tpb, min_blks, peak_arch in tight:
                tag = "ZERO HEADROOM" if headroom <= 0 else f"+{headroom} regs"
                arch_tag = f" [{peak_arch}]" if multi_arch and peak_arch != "unknown" else ""
                summary.append(
                    f"    {base}{arch_tag}: {regs}/{ceiling} regs for __launch_bounds__({tpb}, {min_blks}) [{tag}]"
                )
    return errors, summary


def check_cuobjdump_exes(
    exe_paths: list[Path],
    root: Path | None = None,
    index: SourceIndex | None = None,
) -> tuple[list[str], list[str]]:
    """Inspect one or more compiled executables via cuobjdump -res-usage."""
    errors: list[str] = []
    summary: list[str] = []
    unique_exes: list[Path] = []
    seen_paths: set[str] = set()
    for p in exe_paths:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen_paths:
            seen_paths.add(key)
            unique_exes.append(p)

    for idx_i, exe_path in enumerate(unique_exes):
        e_errs, e_sum = check_cuobjdump_exe(
            exe_path,
            root=root,
            index=index,
            require_production=(idx_i == 0),
            emit_headroom=(idx_i == 0),
        )
        errors.extend(e_errs)
        summary.extend(e_sum)
    return errors, summary


def check_ptxas_log(
    log_path: Path,
    require_ptxas: bool = False,
    ptxas_exes: list[Path] | None = None,
    root: Path | None = None,
    index: SourceIndex | None = None,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    summary: list[str] = []
    if not log_path.exists():
        return [f"ptxas log not found: {log_path}"], []

    parsed = _toolchain.parse_ptxas_log_details(log_path)
    for k in parsed.kernels:
        summary.append(
            f"  {k['symbol']}: {k['registers']} regs, "
            f"{k['spill_stores']}B spill stores, {k['spill_loads']}B spill loads"
        )
    for sp in parsed.spills:
        reg_note = f" ({sp['registers']} regs)" if sp["registers"] is not None else ""
        errors.append(
            f"ptxas register spill in '{sp['symbol']}': "
            f"{sp['spill_stores']}B stores / {sp['spill_loads']}B loads{reg_note}"
        )

    has_prod_kernels = any(_is_production_kernel(e) for e in parsed.compiled_entries)
    if require_ptxas:
        if ptxas_exes:
            fb_errors, fb_summary = check_cuobjdump_exes(ptxas_exes, root=root, index=index)
            errors.extend(fb_errors)
            summary.extend(fb_summary)
        elif not has_prod_kernels:
            default_exe_hint = "build/momonga.exe" if os.name == "nt" else "build/momonga"
            msg = (
                f"0 production wavefront_*.cu ptxas entries found in '{log_path}' "
                f"(pass --ptxas-exe {default_exe_hint} or rebuild wavefront_*.cu)"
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
RUNNER_REG_RE = re.compile(r'runner\.(Run(?:Sanitized)?)\s*\(\s*"([^"]+)"\s*,\s*([A-Za-z0-9_]+)\s*\)')


def check_test_and_gate_integrity(index: SourceIndex) -> list[str]:
    """Prevent silent test skips, orphan/duplicate tests, unsanitized direct-kernel tests, artifact dumps, and gate-skirting flags."""
    errors: list[str] = []

    if index.test_files:
        defined: dict[str, list[str]] = {}
        registered: dict[str, list[str]] = {}
        sanitized_registered: set[str] = set()
        test_kernel_launchers: set[str] = set()

        tk_hpp = index.get("tests/test_kernels.hpp")
        if tk_hpp:
            for m in re.finditer(r"\bvoid\s+(Launch[A-Za-z0-9_]+)\s*\(", tk_hpp.code):
                test_kernel_launchers.add(m.group(1))

        direct_kernel_tests: dict[str, set[str]] = {}
        for entry in index.test_files:
            rel = entry.rel
            for ln, _code, raw in entry.lines:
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

            for m in TEST_FUNC_DEF_RE.finditer(entry.code):
                fn_name = m.group(1)
                defined.setdefault(fn_name, []).append(rel)
                body, _end = _extract_brace_body(entry.code, m.end())
                used_launchers: set[str] = set()
                for mk in re.finditer(r"\bkernels::(Launch[A-Za-z0-9_]+)\s*\(", body):
                    used_launchers.add(f"kernels::{mk.group(1)}")
                for lk in test_kernel_launchers:
                    if re.search(rf"\b{re.escape(lk)}\s*\(", body):
                        used_launchers.add(lk)
                if used_launchers:
                    direct_kernel_tests.setdefault(fn_name, set()).update(used_launchers)

            no_comments = re.sub(r"/\*.*?\*/", "", entry.text, flags=re.DOTALL)
            no_comments = re.sub(r"//[^\n]*", "", no_comments)
            for m in RUNNER_REG_RE.finditer(no_comments):
                reg_method, _label, fn_name = m.group(1), m.group(2), m.group(3)
                registered.setdefault(fn_name, []).append(rel)
                if reg_method == "RunSanitized":
                    sanitized_registered.add(fn_name)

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

        for fn, launchers in sorted(direct_kernel_tests.items()):
            if fn not in sanitized_registered:
                errors.append(
                    f"tests/test_core_main.cpp: test '{fn}' invokes standalone/test GPU kernel(s) "
                    f"({', '.join(sorted(launchers))}) and must be registered with "
                    "runner.RunSanitized(...) so scripts/verify.ps1 runs compute-sanitizer memcheck+initcheck on it"
                )

    root = index.root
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
        action="append",
        default=None,
        help="Binary to inspect via cuobjdump -res-usage (repeatable, e.g. build/momonga.exe and build/test_core.exe; defaults to <root>/build/momonga.exe on Windows or <root>/build/momonga on POSIX).",
    )
    parser.add_argument(
        "--check-warnings",
        type=Path,
        default=None,
        help="Fail if build log contains compiler warnings.",
    )
    args = parser.parse_args()

    all_errors: list[str] = []
    source_index: SourceIndex | None = None

    if args.file is not None:
        all_errors.extend(check_file(args.file))
    else:
        source_index = SourceIndex(args.root)
        for entry in source_index.files:
            all_errors.extend(check_indexed_file(entry))
        all_errors.extend(check_unwired_gpu_struct_fields(source_index))
        all_errors.extend(check_cli_interactive_parity(source_index))
        all_errors.extend(check_scene_merge_coverage(source_index))
        all_errors.extend(check_scene_invalidation_and_anim_merge(source_index))
        all_errors.extend(check_material_sidecar_encapsulation(source_index))
        all_errors.extend(check_gpu_struct_zero_padding(source_index))
        all_errors.extend(check_canonical_helpers(source_index))
        all_errors.extend(check_qmc_dim_layout(source_index))
        all_errors.extend(check_shadow_ray_sidecar_writes(source_index))
        all_errors.extend(check_no_unconditional_tile_sync(source_index))
        all_errors.extend(check_optix_cwbvh_parity_guards(source_index))
        all_errors.extend(check_threadfence_l1_coherence(source_index))
        all_errors.extend(check_optix_cmake_depends(source_index))
        all_errors.extend(check_test_and_gate_integrity(source_index))
        all_errors.extend(check_decisions_and_repo_hygiene(args.root))
        all_errors.extend(check_no_fast_math(args.root))

    if args.check_ptxas is not None:
        fallback_exes = list(args.ptxas_exe) if args.ptxas_exe else []
        if not fallback_exes and args.require_ptxas:
            fallback_exes = [_toolchain.default_momonga_exe(args.root)]
        ptx_errors, ptx_summary = check_ptxas_log(
            args.check_ptxas,
            require_ptxas=args.require_ptxas,
            ptxas_exes=fallback_exes or None,
            root=args.root,
            index=source_index,
        )
        if ptx_summary:
            print("ptxas kernel summary:")
            for line in ptx_summary:
                print(line)
        all_errors.extend(ptx_errors)
    elif args.require_ptxas:
        fallback_exes = list(args.ptxas_exe) if args.ptxas_exe else [_toolchain.default_momonga_exe(args.root)]
        ptx_errors, ptx_summary = check_cuobjdump_exes(
            fallback_exes, root=args.root, index=source_index
        )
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
