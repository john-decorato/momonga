#!/usr/bin/env python3
"""Parallel clang-tidy runner with strict WarningsAsErrors and cross-worktree header-hash caching."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain
import sync_compile_commands

LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
CACHE_VERSION = 3


def _sha256_file(path: Path, memo: dict[Path, str]) -> str:
    res = memo.get(path)
    if res is not None:
        return res
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    memo[path] = h
    return h


def _collect_local_headers(
    src_file: Path,
    search_roots: tuple[Path, ...],
    inc_memo: dict[Path, list[Path]],
) -> set[Path]:
    visited: set[Path] = set()
    stack = [src_file]
    while stack:
        cur = stack.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        deps = inc_memo.get(cur)
        if deps is None:
            deps = []
            txt = cur.read_text(encoding="utf-8", errors="replace")
            for rel_inc in LOCAL_INCLUDE_RE.findall(txt):
                for base in (cur.parent, *search_roots):
                    cand = (base / rel_inc).resolve()
                    if cand.is_file():
                        deps.append(cand)
                        break
            inc_memo[cur] = deps
        for d in deps:
            if d not in visited:
                stack.append(d)
    return visited


def _load_and_sanitize_compile_commands(build_dir: Path) -> tuple[dict[str, str], Path]:
    result, sanitized = sync_compile_commands.sync_compile_commands(build_dir)
    if result.status == "missing":
        raise FileNotFoundError(result.input_path)
    out: dict[str, str] = {}
    for entry in sanitized:
        f = Path(str(entry["file"])).resolve()
        cmd = entry.get("command") or " ".join(str(a) for a in entry.get("arguments", []))
        out[str(f).lower()] = str(cmd)
    return out, result.output_path.parent


def normalize_compile_command_for_cache(cmd: str, root: Path, build_dir: Path) -> str:
    """Replace worktree-specific root/build absolute paths with canonical tokens."""
    norm_cmd = cmd.replace("\\", "/")
    replacements = sorted(
        [
            (str(build_dir.resolve()).replace("\\", "/").rstrip("/"), "<BUILD>"),
            (str(root.resolve()).replace("\\", "/").rstrip("/"), "<ROOT>"),
        ],
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    flags = re.IGNORECASE if os.name == "nt" else 0
    for prefix, token in replacements:
        if prefix:
            norm_cmd = re.sub(re.escape(prefix), token, norm_cmd, flags=flags)
    return norm_cmd


def _canonical_dep_key(dep: Path, root_resolved: Path, build_resolved: Path, memo: dict[Path, str]) -> str:
    hit = memo.get(dep)
    if hit is not None:
        return hit
    for base, token in ((build_resolved, "<BUILD>"), (root_resolved, "<ROOT>")):
        try:
            rel = dep.relative_to(base).as_posix()
            res = f"{token}/{rel}".lower()
            memo[dep] = res
            return res
        except ValueError:
            continue
    res = dep.as_posix().lower()
    memo[dep] = res
    return res


def _detect_clang_tidy_version(clang_tidy_exe: str | None) -> str:
    if not clang_tidy_exe:
        return "unknown"
    proc = subprocess.run(
        [clang_tidy_exe, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return Path(clang_tidy_exe).name.lower()
    first_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    return " | ".join(first_lines[:2]) or Path(clang_tidy_exe).name.lower()


def resolve_default_cache_path(root: Path, build_dir: Path) -> Path:
    shared_dir = _toolchain.resolve_git_common_cache_dir(root)
    if shared_dir is not None:
        return shared_dir / "clang_tidy_cache.json"
    return build_dir / ".clang_tidy_cache.json"


def _load_cache_entries(cache_path: Path) -> dict[str, str]:
    if not cache_path.is_file():
        return {}
    try:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if loaded.get("version") == CACHE_VERSION and isinstance(loaded.get("entries"), dict):
            return {str(k): str(v) for k, v in loaded["entries"].items()}
    except (OSError, ValueError):
        return {}
    return {}


def _atomic_merge_save_cache(
    cache_path: Path,
    updates: dict[str, str],
    removals: set[str],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged = _load_cache_entries(cache_path)
    for key in removals:
        merged.pop(key, None)
    merged.update(updates)
    payload = json.dumps(
        {"version": CACHE_VERSION, "entries": merged},
        indent=2,
        sort_keys=True,
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache_path.parent),
        prefix=f".{cache_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, cache_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _compute_tu_fingerprint(
    cpp_path: Path,
    root_resolved: Path,
    build_resolved: Path,
    search_roots: tuple[Path, ...],
    tidy_cfg_hash: str,
    tidy_version: str,
    compile_cmd: str,
    file_hashes: dict[Path, str],
    inc_memo: dict[Path, list[Path]],
    dep_key_memo: dict[Path, str],
) -> str:
    norm_cmd = normalize_compile_command_for_cache(compile_cmd, root_resolved, build_resolved)
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}\0{tidy_version}\0{tidy_cfg_hash}\0{norm_cmd}\0".encode("utf-8"))
    deps = sorted(
        _collect_local_headers(cpp_path, search_roots, inc_memo),
        key=lambda p: _canonical_dep_key(p, root_resolved, build_resolved, dep_key_memo),
    )
    for dep in deps:
        h.update(_canonical_dep_key(dep, root_resolved, build_resolved, dep_key_memo).encode("utf-8"))
        h.update(b"\0")
        h.update(_sha256_file(dep, file_hashes).encode("ascii"))
        h.update(b"\0")
    return h.hexdigest()


def _collect_target_files(
    root: Path,
    explicit_files: list[Path] | None,
    no_tests: bool,
) -> list[Path]:
    if explicit_files:
        return sorted((p if p.is_absolute() else (root / p)).resolve() for p in explicit_files)
    files = list((root / "src").rglob("*.cpp"))
    tests_root = root / "tests"
    if not no_tests and tests_root.is_dir():
        files.extend(tests_root.rglob("*.cpp"))
    return sorted(set(files))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count() or 8, 24)))
    ap.add_argument("--no-cache", action="store_true", help="Ignore and rebuild the tidy cache.")
    ap.add_argument("--cache-file", type=Path, default=None, help="Optional override path for tidy cache JSON.")
    ap.add_argument("--no-tests", action="store_true", help="Skip tests/**/*.cpp.")
    ap.add_argument(
        "--files",
        nargs="*",
        type=Path,
        default=None,
        help="Optional subset of C++ files to analyze.",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    src_root = root / "src"
    tests_root = root / "tests"
    build_dir = root / "build"
    search_roots = (src_root, tests_root, build_dir / "generated")
    files = _collect_target_files(root, args.files, args.no_tests)

    cc_path = build_dir / "compile_commands.json"
    if not files or not cc_path.exists():
        print("ERROR: missing C++ files or build/compile_commands.json", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    clang_tidy = _toolchain.find_clang_tidy()
    tidy_version = _detect_clang_tidy_version(clang_tidy)
    cache_path = (
        args.cache_file.resolve()
        if args.cache_file is not None
        else resolve_default_cache_path(root, build_dir)
    )
    cache_entries = {} if args.no_cache else _load_cache_entries(cache_path)

    file_hashes: dict[Path, str] = {}
    inc_memo: dict[Path, list[Path]] = {}
    dep_key_memo: dict[Path, str] = {}
    build_resolved = build_dir.resolve()
    root_cfg = root / ".clang-tidy"
    tests_cfg = tests_root / ".clang-tidy"
    root_cfg_hash = _sha256_file(root_cfg, file_hashes) if root_cfg.exists() else "none"
    tests_cfg_hash = _sha256_file(tests_cfg, file_hashes) if tests_cfg.exists() else "none"
    compile_cmds, tidy_db_dir = _load_and_sanitize_compile_commands(build_dir)

    fingerprints: dict[Path, str] = {}
    to_run: list[Path] = []
    for p in files:
        rel_key = p.relative_to(root).as_posix().lower()
        cfg_hash = f"{root_cfg_hash}+{tests_cfg_hash}" if rel_key.startswith("tests/") else root_cfg_hash
        cmd = compile_cmds.get(str(p.resolve()).lower(), "")
        fp = _compute_tu_fingerprint(
            p.resolve(),
            root,
            build_resolved,
            search_roots,
            cfg_hash,
            tidy_version,
            cmd,
            file_hashes,
            inc_memo,
            dep_key_memo,
        )
        fingerprints[p] = fp
        if args.no_cache or cache_entries.get(rel_key) != fp:
            to_run.append(p)

    cached_count = len(files) - len(to_run)
    failures: list[tuple[Path, int, str]] = []
    if to_run:
        if not clang_tidy:
            print("ERROR: clang-tidy not found", file=sys.stderr)
            return 1
        env = _toolchain.load_msvc_env()
        # Schedule largest files first (LPT) so heavy TUs do not sit at the tail.
        to_run.sort(key=lambda p: p.stat().st_size, reverse=True)

        def check_one(p: Path) -> tuple[Path, int, str]:
            cmd = [
                clang_tidy,
                "-p",
                str(tidy_db_dir),
                "--quiet",
                "--warnings-as-errors=*",
                "--extra-arg=-Wno-unused-command-line-argument",
                "--extra-arg=-D_CRT_USE_BUILTIN_OFFSETOF",
                str(p),
            ]
            pr = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
            return p, pr.returncode, (pr.stdout + "\n" + pr.stderr).strip()

        updates: dict[str, str] = {}
        removals: set[str] = set()
        with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(to_run)))) as pool:
            for p, rc, out in pool.map(check_one, to_run):
                rel_key = p.relative_to(root).as_posix().lower()
                if rc != 0:
                    removals.add(rel_key)
                    failures.append((p, rc, out))
                else:
                    updates[rel_key] = fingerprints[p]

        _atomic_merge_save_cache(cache_path, updates, removals)

    elapsed = time.perf_counter() - t0
    if failures:
        print(
            f"clang-tidy failed on {len(failures)}/{len(files)} file(s) "
            f"({len(to_run)} checked, {cached_count} cached) in {elapsed:.2f}s:",
            file=sys.stderr,
        )
        for p, rc, out in failures:
            print(f"\n--- {p.relative_to(root)} (exit {rc}) ---\n{out[:2500]}", file=sys.stderr)
        return 1

    print(
        f"clang-tidy: OK ({len(files)} files, {len(to_run)} checked, {cached_count} cached, "
        f"{args.jobs} jobs, {elapsed:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
