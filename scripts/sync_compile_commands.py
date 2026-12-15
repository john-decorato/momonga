#!/usr/bin/env python3
"""Sync a launcher-stripped compile_commands.json for clangd, Serena, and clang-tidy."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LAUNCHER_NAMES: frozenset[str] = frozenset({"sccache", "ccache"})

# Matches leading compiler-launcher wrapper executables (quoted or unquoted, Windows or POSIX
# paths) followed by whitespace and at least one non-whitespace token (the real compiler).
WRAPPER_PREFIX_RE = re.compile(
    r"""^\s*(?:
        "(?:[^"\r\n]*?[\\/])?(?:sccache|ccache)(?:\.exe)?"
        |'(?:[^'\r\n]*?[\\/])?(?:sccache|ccache)(?:\.exe)?'
        |(?:[^\s"']*?[\\/])?(?:sccache|ccache)(?:\.exe)?
    )\s+(?=\S)""",
    re.IGNORECASE | re.VERBOSE,
)

DEFAULT_BUILD_DIR = Path("build")
DEFAULT_OUT_SUBDIR = ".clangd_cc"


@dataclass(frozen=True)
class SyncResult:
    status: str  # "updated", "unchanged", "missing", "out_of_sync"
    input_path: Path
    output_path: Path
    total_entries: int
    stripped_entries: int
    wrote: bool
    diagnostics: tuple[str, ...] = ()


def is_launcher_executable(token: str) -> bool:
    """Return True if token names a compiler-cache launcher (sccache/ccache)."""
    cleaned = token.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return False
    base = re.split(r"[\\/]", cleaned)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base in LAUNCHER_NAMES


def strip_launcher_from_command(command: str) -> str:
    """Strip leading compiler-launcher wrapper prefixes from a command string."""
    cur = command
    while True:
        nxt = WRAPPER_PREFIX_RE.sub("", cur, count=1)
        if nxt == cur:
            return cur
        cur = nxt


def strip_launcher_from_arguments(arguments: Sequence[Any]) -> list[Any]:
    """Strip leading compiler-launcher wrapper entries from an arguments array."""
    out = list(arguments)
    while len(out) >= 2 and is_launcher_executable(str(out[0])):
        out = out[1:]
    return out


def sanitize_compile_command_entry(entry: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return a shallow-copied compile_commands entry with launcher wrappers stripped."""
    sanitized: dict[str, Any] = dict(entry)
    changed = False

    cmd = sanitized.get("command")
    if isinstance(cmd, str):
        stripped_cmd = strip_launcher_from_command(cmd)
        if stripped_cmd != cmd:
            sanitized["command"] = stripped_cmd
            changed = True

    raw_args = sanitized.get("arguments")
    if isinstance(raw_args, list) and raw_args:
        stripped_args = strip_launcher_from_arguments(raw_args)
        if stripped_args != raw_args:
            sanitized["arguments"] = stripped_args
            changed = True

    return sanitized, changed


def sanitize_compile_commands(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Sanitize all entries in a compile_commands list, returning (sanitized, stripped_count)."""
    sanitized: list[dict[str, Any]] = []
    stripped_count = 0
    for item in entries:
        if not isinstance(item, Mapping):
            raise ValueError("compile_commands.json entries must be JSON objects")
        clean_entry, changed = sanitize_compile_command_entry(item)
        sanitized.append(clean_entry)
        if changed:
            stripped_count += 1
    return sanitized, stripped_count


def render_compile_commands(entries: Sequence[Mapping[str, Any]]) -> bytes:
    """Serialize sanitized compile_commands deterministically with UTF-8 LF encoding."""
    return (json.dumps(list(entries), indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _norm_path_for_prefix(path_str: str) -> str:
    norm = os.path.normpath(path_str).replace("\\", "/").rstrip("/")
    if os.name == "nt":
        norm = norm.lower()
    return norm


def _is_under_root(path_str: str, root_norm: str) -> bool:
    cand = _norm_path_for_prefix(path_str)
    return cand == root_norm or cand.startswith(root_norm + "/")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def sync_compile_commands(
    build_dir: Path,
    out_dir: Path | None = None,
    *,
    check: bool = False,
    root: Path | None = None,
    fallback_from: Path | None = None,
) -> tuple[SyncResult, list[dict[str, Any]]]:
    """Read, sanitize, and idempotently sync build_dir/compile_commands.json to out_dir."""
    resolved_build_dir = build_dir.resolve()
    resolved_out_dir = (
        (resolved_build_dir / DEFAULT_OUT_SUBDIR) if out_dir is None else out_dir.resolve()
    )
    input_path = resolved_build_dir / "compile_commands.json"
    output_path = resolved_out_dir / "compile_commands.json"
    diagnostics: list[str] = []

    if not input_path.is_file():
        if fallback_from is not None:
            primary_root = fallback_from.resolve()
            rel_build = DEFAULT_BUILD_DIR
            if root is not None:
                try:
                    rel_build = resolved_build_dir.relative_to(root.resolve())
                except ValueError:
                    rel_build = DEFAULT_BUILD_DIR
            primary_cc = primary_root / rel_build / "compile_commands.json"
            if primary_cc.is_file():
                diagnostics.append(
                    f"note: primary checkout has '{primary_cc}', but worktree paths stay isolated "
                    "and are never reused; configure this worktree with "
                    "'scripts/worktree_setup.ps1 -Configure' or 'cmake --preset windows-release'."
                )
            else:
                diagnostics.append(
                    f"note: neither this worktree nor primary checkout '{primary_root}' has "
                    "compile_commands.json yet."
                )
        return (
            SyncResult(
                status="missing",
                input_path=input_path,
                output_path=output_path,
                total_entries=0,
                stripped_entries=0,
                wrote=False,
                diagnostics=tuple(diagnostics),
            ),
            [],
        )

    raw_text = input_path.read_text(encoding="utf-8")
    raw_data = json.loads(raw_text)
    if not isinstance(raw_data, list):
        raise ValueError(f"Expected a JSON array in '{input_path}'")

    sanitized, stripped_count = sanitize_compile_commands(raw_data)

    if fallback_from is not None and root is not None:
        primary_root = fallback_from.resolve()
        current_root = root.resolve()
        primary_norm = _norm_path_for_prefix(str(primary_root))
        current_norm = _norm_path_for_prefix(str(current_root))
        if primary_norm != current_norm:
            cross_refs = 0
            for entry in sanitized:
                file_val = entry.get("file")
                dir_val = entry.get("directory")
                if (isinstance(file_val, str) and _is_under_root(file_val, primary_norm)) or (
                    isinstance(dir_val, str) and _is_under_root(dir_val, primary_norm)
                ):
                    cross_refs += 1
            if cross_refs > 0:
                diagnostics.append(
                    f"warning: {cross_refs} compile_commands entry/entries reference primary "
                    f"checkout '{primary_root}' instead of worktree '{current_root}'."
                )

    rendered = render_compile_commands(sanitized)
    is_same = output_path.is_file() and output_path.read_bytes() == rendered

    if check:
        return (
            SyncResult(
                status="unchanged" if is_same else "out_of_sync",
                input_path=input_path,
                output_path=output_path,
                total_entries=len(sanitized),
                stripped_entries=stripped_count,
                wrote=False,
                diagnostics=tuple(diagnostics),
            ),
            sanitized,
        )

    if is_same:
        return (
            SyncResult(
                status="unchanged",
                input_path=input_path,
                output_path=output_path,
                total_entries=len(sanitized),
                stripped_entries=stripped_count,
                wrote=False,
                diagnostics=tuple(diagnostics),
            ),
            sanitized,
        )

    _atomic_write_bytes(output_path, rendered)
    return (
        SyncResult(
            status="updated",
            input_path=input_path,
            output_path=output_path,
            total_entries=len(sanitized),
            stripped_entries=stripped_count,
            wrote=True,
            diagnostics=tuple(diagnostics),
        ),
        sanitized,
    )


def _resolve_under_root(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else (root / value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Strip compiler-launcher prefixes (sccache/ccache) from compile_commands.json "
            "and write a clean copy for clangd/Serena without thrashing mtime."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Repository or worktree root for resolving relative paths (default: .).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Build directory containing compile_commands.json (default: build).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for clean compile_commands.json (default: <build-dir>/.clangd_cc).",
    )
    parser.add_argument(
        "--if-exists",
        action="store_true",
        help="Exit 0 with a concise note if <build-dir>/compile_commands.json does not exist yet.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether <out-dir>/compile_commands.json is in sync without writing.",
    )
    parser.add_argument(
        "--fallback-from",
        type=Path,
        default=None,
        help=(
            "Primary checkout root for diagnostics/reporting only "
            "(never copies or points paths to another worktree)."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress informational output on success.",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    build_dir = _resolve_under_root(root, args.build_dir)
    out_dir = None if args.out_dir is None else _resolve_under_root(root, args.out_dir)
    fallback_from = (
        None if args.fallback_from is None else _resolve_under_root(root, args.fallback_from)
    )

    try:
        result, _ = sync_compile_commands(
            build_dir,
            out_dir,
            check=args.check,
            root=root,
            fallback_from=fallback_from,
        )
    except (OSError, ValueError) as exc:
        print(f"sync_compile_commands: ERROR: {exc}", file=sys.stderr)
        return 1

    for diag in result.diagnostics:
        is_missing_err = result.status == "missing" and not args.if_exists
        stream = sys.stderr if (diag.startswith("warning:") or is_missing_err) else sys.stdout
        if not args.quiet or stream is sys.stderr:
            print(f"sync_compile_commands: {diag}", file=stream)

    if result.status == "missing":
        if args.if_exists:
            if not args.quiet:
                print(
                    f"sync_compile_commands: skipped ({result.input_path} not generated yet)"
                )
            return 0
        print(
            f"sync_compile_commands: ERROR: missing '{result.input_path}'",
            file=sys.stderr,
        )
        return 1

    if result.status == "out_of_sync":
        print(
            f"sync_compile_commands: OUT OF SYNC ('{result.output_path}' differs from sanitized "
            f"'{result.input_path}'; run scripts/sync_compile_commands.py)",
            file=sys.stderr,
        )
        return 1

    if not args.quiet:
        verb = "updated" if result.wrote else "up to date"
        print(
            f"sync_compile_commands: {verb} ({result.total_entries} entries, "
            f"{result.stripped_entries} stripped) -> {result.output_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
