#!/usr/bin/env python3
"""Antigravity PostToolUse hook: auto-format and run GPU rules on edited C++/CUDA files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain

TARGET_EXTS = {".h", ".hpp", ".cpp", ".cuh", ".cu"}


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return 0

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return 0

    tool_call = payload.get("toolCall", {})
    args = tool_call.get("args", {})
    file_path_str = args.get("Path") or args.get("path") or ""
    if not file_path_str:
        print("{}")
        return 0

    file_path = Path(file_path_str)
    if file_path.suffix.lower() not in TARGET_EXTS or not file_path.exists():
        print("{}")
        return 0

    # Only enforce inside src/ or tests/
    parts_lower = {p.lower() for p in file_path.parts}
    if "src" not in parts_lower and "tests" not in parts_lower:
        print("{}")
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    messages: list[str] = []

    clang_format = _toolchain.find_clang_format()
    if clang_format:
        cf = subprocess.run(
            [clang_format, "-i", str(file_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if cf.returncode != 0:
            messages.append(f"clang-format failed on {file_path}: {cf.stderr.strip()}")

    gpu_lint_script = repo_root / "scripts" / "check_gpu_rules.py"
    if gpu_lint_script.exists():
        gl = subprocess.run(
            [sys.executable, str(gpu_lint_script), "--file", str(file_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if gl.returncode != 0:
            diag = (gl.stderr or gl.stdout).strip()
            messages.append(f"[GPU LINT VIOLATION]\n{diag}")

    if messages:
        print(json.dumps({"overwriteResult": "\n".join(messages)}))
    else:
        print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
