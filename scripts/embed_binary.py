#!/usr/bin/env python3
"""Embed a binary file into a C++20 constexpr byte-array header."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def clamp_ptx_version(ptx_text: str, max_ver: str) -> bytes:
    max_maj, max_min = (int(part) for part in max_ver.split("."))

    def _replace(match: re.Match[str]) -> str:
        maj, min_ = int(match.group(2)), int(match.group(3))
        if (maj, min_) > (max_maj, max_min):
            return f"{match.group(1)}{max_maj}.{max_min}"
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
    args = parser.parse_args()

    data = args.input.read_bytes()
    emitted = data
    reported_size = len(data)
    if args.ptx_max_version:
        ptx_bytes = clamp_ptx_version(data.decode("utf-8"), args.ptx_max_version)
        reported_size = len(ptx_bytes)
        emitted = ptx_bytes + b"\x00"

    args.output.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "#pragma once",
        "",
        "#include <cstddef>",
        "",
        "namespace pbrt {",
        "",
        f"inline constexpr unsigned char {args.symbol}[] = {{",
    ]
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
            f"inline constexpr std::size_t {args.symbol}Size = {reported_size}u;",
            "",
            "} // namespace pbrt",
            "",
        ]
    )
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
