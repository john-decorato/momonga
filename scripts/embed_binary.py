#!/usr/bin/env python3
"""Embed a binary file into a C++20 constexpr byte-array header."""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path


_PTX_FILE_DIRECTIVE_RE = re.compile(r'^([ \t]*\.file[ \t]+\d+[ \t]+)"([^"]+)"', flags=re.MULTILINE)
_PTX_INTERNAL_MOD_RE = re.compile(r"\b(_ZN\d+_INTERNAL_)[0-9a-f]{8}(_)")


def _normalize_ptx_prefix(prefix: str) -> str:
    norm = prefix.replace("\\", "/")
    while "//" in norm:
        norm = norm.replace("//", "/")
    return norm.rstrip("/") + "/"


def strip_ptx_source_prefixes(ptx_text: str, prefixes: Sequence[str]) -> str:
    """Normalize .file path directives in PTX by stripping absolute source/build root prefixes."""
    norm_prefixes = [_normalize_ptx_prefix(p) for p in prefixes if p]
    if not norm_prefixes:
        return ptx_text
    # Longest prefix first so nested build/ dirs strip before their parent source dir.
    norm_prefixes.sort(key=len, reverse=True)

    def _replace(match: re.Match[str]) -> str:
        header, raw_path = match.group(1), match.group(2)
        unescaped = raw_path.replace("\\\\", "/").replace("\\", "/")
        while "//" in unescaped:
            unescaped = unescaped.replace("//", "/")
        for pref in norm_prefixes:
            case_insensitive = len(pref) >= 2 and pref[1] == ":"
            if case_insensitive:
                matched = unescaped.lower().startswith(pref.lower())
            else:
                matched = unescaped.startswith(pref)
            if matched:
                rel = unescaped[len(pref) :].lstrip("/")
                return f'{header}"{rel}"'
        return match.group(0)

    stripped = _PTX_FILE_DIRECTIVE_RE.sub(_replace, ptx_text)
    return _PTX_INTERNAL_MOD_RE.sub(r"\g<1>00000000\g<2>", stripped)


def _min_ptx_version_for_target(ptx_text: str) -> tuple[int, int]:
    m = re.search(r"^\.target\s+sm_(\d+)([af]?)\b", ptx_text, flags=re.MULTILINE)
    if not m:
        return (0, 0)
    sm = int(m.group(1))
    suffix = m.group(2)
    if sm >= 120:
        return (8, 7)
    if sm >= 100:
        return (8, 6)
    if sm >= 90:
        return (8, 0) if suffix == "a" else (7, 8)
    if sm >= 89:
        return (7, 8)
    if sm >= 86:
        return (7, 1)
    if sm >= 80:
        return (7, 0)
    if sm >= 75:
        return (6, 3)
    return (0, 0)


def clamp_ptx_version(ptx_text: str, max_ver: str) -> bytes:
    max_maj, max_min = (int(part) for part in max_ver.split("."))
    eff_maj, eff_min = max((max_maj, max_min), _min_ptx_version_for_target(ptx_text))

    def _replace(match: re.Match[str]) -> str:
        maj, min_ = int(match.group(2)), int(match.group(3))
        if (maj, min_) > (eff_maj, eff_min):
            return f"{match.group(1)}{eff_maj}.{eff_min}"
        return match.group(0)

    clamped = re.sub(r"^(\.version\s+)(\d+)\.(\d+)", _replace, ptx_text, count=1, flags=re.MULTILINE)
    return clamped.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed binary file as C++ header.")
    parser.add_argument("input", type=Path, help="Input binary file")
    parser.add_argument("output", type=Path, help="Output C++ header file")
    parser.add_argument("--symbol", default="kOptixProgramsIR", help="Array symbol name")
    parser.add_argument(
        "--ptx-max-version",
        default=None,
        help="Clamp PTX .version header to at most MAJ.MIN and NUL-terminate.",
    )
    parser.add_argument(
        "--ptx-strip-prefix",
        action="append",
        default=[],
        help="Strip absolute directory prefix from PTX .file directives for worktree-independent builds.",
    )
    parser.add_argument(
        "--cpp-source",
        action="store_true",
        help="Emit a standalone C++ definition (.cpp) with external linkage instead of an inline constexpr header.",
    )
    args = parser.parse_args()

    data = args.input.read_bytes()
    emitted = data
    reported_size = len(data)
    if args.ptx_max_version or args.ptx_strip_prefix:
        ptx_text = data.decode("utf-8")
        if args.ptx_strip_prefix:
            ptx_text = strip_ptx_source_prefixes(ptx_text, args.ptx_strip_prefix)
        if args.ptx_max_version:
            ptx_bytes = clamp_ptx_version(ptx_text, args.ptx_max_version)
            reported_size = len(ptx_bytes)
            emitted = ptx_bytes + b"\x00"
        else:
            ptx_bytes = ptx_text.encode("utf-8")
            reported_size = len(ptx_bytes)
            emitted = ptx_bytes

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.cpp_source:
        lines: list[str] = [
            "#include <cstddef>",
            "",
            "namespace pbrt {",
            "",
            f"extern const unsigned char {args.symbol}[] = {{",
        ]
        size_decl = f"extern const std::size_t {args.symbol}Size = {reported_size}u;"
    else:
        lines = [
            "#pragma once",
            "",
            "#include <cstddef>",
            "",
            "namespace pbrt {",
            "",
            f"inline constexpr unsigned char {args.symbol}[] = {{",
        ]
        size_decl = f"inline constexpr std::size_t {args.symbol}Size = {reported_size}u;"
    for off in range(0, len(emitted), 16):
        chunk = emitted[off : off + 16]
        hex_items = ", ".join(f"0x{b:02x}" for b in chunk)
        lines.append(f"    {hex_items},")
    if not emitted:
        lines.append("    0x00,")
    lines.extend(
        [
            "};",
            "",
            size_decl,
            "",
            "} // namespace pbrt",
            "",
        ]
    )
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
