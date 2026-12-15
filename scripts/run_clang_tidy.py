#!/usr/bin/env python3
"""Parallel clang-tidy runner with strict WarningsAsErrors and sound header-hash caching."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain

LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
WRAPPER_PREFIX_RE = re.compile(
    r'^\s*(?:"[^"]*?[\\/](?:sccache|ccache)(?:\.exe)?"|\S*?(?:[\\/]|^)(?:sccache|ccache)(?:\.exe)?)\s+',
    re.IGNORECASE,
)
CACHE_VERSION = 2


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
    cc_path = build_dir / "compile_commands.json"
    entries = json.loads(cc_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    sanitized: list[dict[str, object]] = []
    changed = False
    for e in entries:
        entry = dict(e)
        if "command" in entry and isinstance(entry["command"], str):
            stripped = WRAPPER_PREFIX_RE.sub("", entry["command"], count=1)
            if stripped != entry["command"]:
                entry["command"] = stripped
                changed = True
        if "arguments" in entry and isinstance(entry["arguments"], list) and entry["arguments"]:
            first = str(entry["arguments"][0])
            if Path(first).stem.lower() in {"sccache", "ccache"}:
                entry["arguments"] = entry["arguments"][1:]
                changed = True
        sanitized.append(entry)
        f = Path(str(entry["file"])).resolve()
        cmd = entry.get("command") or " ".join(str(a) for a in entry.get("arguments", []))
        out[str(f).lower()] = str(cmd)

    db_dir = build_dir
    if changed:
        db_dir = build_dir / ".clang_tidy_cc"
        db_dir.mkdir(parents=True, exist_ok=True)
        (db_dir / "compile_commands.json").write_text(
            json.dumps(sanitized, indent=2),
            encoding="utf-8",
        )
    return out, db_dir


def _compute_tu_fingerprint(
    cpp_path: Path,
    search_roots: tuple[Path, ...],
    tidy_cfg_hash: str,
    compile_cmd: str,
    file_hashes: dict[Path, str],
    inc_memo: dict[Path, list[Path]],
) -> str:
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}\0{tidy_cfg_hash}\0{compile_cmd}\0".encode("utf-8"))
    deps = sorted(_collect_local_headers(cpp_path, search_roots, inc_memo), key=lambda p: str(p).lower())
    for dep in deps:
        h.update(str(dep).lower().encode("utf-8"))
        h.update(b"\0")
        h.update(_sha256_file(dep, file_hashes).encode("ascii"))
        h.update(b"\0")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count() or 8, 16)))
    ap.add_argument("--no-cache", action="store_true", help="Ignore and rebuild the tidy cache.")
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
    search_roots = (src_root, tests_root)
    build_dir = root / "build"
    if args.files:
        files = sorted((p if p.is_absolute() else (root / p)).resolve() for p in args.files)
    else:
        files = list(src_root.rglob("*.cpp"))
        if not args.no_tests and tests_root.is_dir():
            files.extend(tests_root.rglob("*.cpp"))
        files = sorted(set(files))

    cc_path = build_dir / "compile_commands.json"
    if not files or not cc_path.exists():
        print("ERROR: missing C++ files or build/compile_commands.json", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    cache_path = build_dir / ".clang_tidy_cache.json"
    cache_entries: dict[str, str] = {}
    if not args.no_cache and cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if loaded.get("version") == CACHE_VERSION and isinstance(loaded.get("entries"), dict):
                cache_entries = dict(loaded["entries"])
        except (OSError, ValueError):
            cache_entries = {}

    file_hashes: dict[Path, str] = {}
    inc_memo: dict[Path, list[Path]] = {}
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
        fp = _compute_tu_fingerprint(p.resolve(), search_roots, cfg_hash, cmd, file_hashes, inc_memo)
        fingerprints[p] = fp
        if args.no_cache or cache_entries.get(rel_key) != fp:
            to_run.append(p)

    cached_count = len(files) - len(to_run)
    failures: list[tuple[Path, int, str]] = []
    if to_run:
        clang_tidy = _toolchain.find_clang_tidy()
        if not clang_tidy:
            print("ERROR: clang-tidy not found", file=sys.stderr)
            return 1
        env = _toolchain.load_msvc_env()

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

        with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(to_run)))) as pool:
            for p, rc, out in pool.map(check_one, to_run):
                rel_key = p.relative_to(root).as_posix().lower()
                if rc != 0:
                    cache_entries.pop(rel_key, None)
                    failures.append((p, rc, out))
                else:
                    cache_entries[rel_key] = fingerprints[p]

        cache_path.write_text(
            json.dumps({"version": CACHE_VERSION, "entries": cache_entries}, indent=2, sort_keys=True),
            encoding="utf-8",
        )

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
