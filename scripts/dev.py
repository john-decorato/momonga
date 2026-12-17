#!/usr/bin/env python3
"""Unified fast-iteration developer and agent task runner for Momonga."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _paths
import _toolchain

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
CPP_EXTENSIONS = {".h", ".hpp", ".cpp", ".cuh", ".cu"}
BUILD_TARGETS = ("momonga", "test_host", "test_core", "all")
TEST_SUITES = ("host", "core", "all")
SANITIZER_TOOLS = ("memcheck", "initcheck", "racecheck", "synccheck")
SANITIZER_TARGETS = ("test_core", "momonga")

SCRATCH_EXTENSIONS = {
    ".obj",
    ".o",
    ".exr",
    ".png",
    ".pdb",
    ".ilk",
    ".exp",
    ".nsys-rep",
    ".sqlite",
    ".bvhcache",
    ".tmp",
    ".log",
}
SCRATCH_EXACT_NAMES = {"imgui.ini"}

_SUMMARY_PASS_RE = re.compile(r"Summary:\s+passed=[1-9]\d*,\s+failed=0")
_SAN_ZERO_ERRORS_RE = re.compile(r"ERROR SUMMARY:\s+0 errors")


@dataclass(frozen=True, slots=True)
class PlannedCommand:
    label: str
    argv: tuple[str, ...] = ()
    shell_cmd: str | None = None
    cwd: Path | None = None
    use_ptxas_watchdog: bool = False
    log_path: Path | None = None
    configure_log_path: Path | None = None
    note: str | None = None
    env: tuple[tuple[str, str], ...] = ()

    def display(self) -> str:
        if self.shell_cmd is not None:
            return self.shell_cmd
        if os.name == "nt":
            return subprocess.list2cmdline(list(self.argv))
        return shlex.join(self.argv)


def default_preset() -> str:
    return "windows-release" if os.name == "nt" else "linux-release"


def _exe_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name


def find_ast_grep() -> str | None:
    toolchain_finder = getattr(_toolchain, "find_ast_grep", None)
    if callable(toolchain_finder):
        hit = toolchain_finder()
        if hit:
            return str(hit)
    for cand_name in ("ast-grep", "sg"):
        hit = shutil.which(cand_name)
        if hit:
            return hit
    local_bin = Path.home() / ".local" / "bin" / _exe_name("ast-grep")
    if local_bin.is_file():
        return str(local_bin)
    return None


def resolve_build_dir(root: Path, preset: str) -> Path:
    presets_file = root / "CMakePresets.json"
    if presets_file.is_file():
        try:
            data = json.loads(presets_file.read_text(encoding="utf-8"))
            for entry in data.get("configurePresets", []):
                if entry.get("name") == preset and isinstance(entry.get("binaryDir"), str):
                    raw = entry["binaryDir"].replace("${sourceDir}", str(root))
                    p = Path(raw)
                    return p if p.is_absolute() else (root / p)
        except (OSError, ValueError):
            pass
    fallback_map = {
        "windows-release": "build",
        "linux-release": "build",
        "windows-relwithdebinfo": "build-relwithdebinfo",
        "linux-relwithdebinfo": "build-relwithdebinfo",
        "windows-multi-arch": "build-multi-arch",
    }
    return root / fallback_map.get(preset, "build")


def _rel_display(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
        return str(rel)
    except ValueError:
        return str(path)


def _format_cmd_arg(value: str) -> str:
    if any(ch in value for ch in (' ', '\t', '"')):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def _is_cpp_source_rel(rel_posix: str) -> bool:
    norm = rel_posix.replace("\\", "/")
    if not (norm.startswith("src/") or norm.startswith("tests/")):
        return False
    return Path(norm).suffix.lower() in CPP_EXTENSIONS


def collect_all_cpp_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for subdir in ("src", "tests"):
        base = root / subdir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in CPP_EXTENSIONS:
                found.append(p)
    return found


def _run_git(root: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def collect_changed_cpp_files(root: Path, base_ref: str = "HEAD") -> list[Path]:
    """Return sorted existing C++/CUDA files under src/ and tests/ changed vs base_ref + untracked."""
    changed_rel: set[str] = set()
    head_ok = _run_git(root, ["rev-parse", "--verify", base_ref]).returncode == 0
    if head_ok:
        diff_proc = _run_git(
            root,
            ["diff", "--name-only", "--diff-filter=ACMR", base_ref, "--", "src", "tests"],
        )
        if diff_proc.returncode != 0:
            raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")
        for line in diff_proc.stdout.splitlines():
            rel = line.strip().replace("\\", "/")
            if _is_cpp_source_rel(rel):
                changed_rel.add(rel)

        untracked_proc = _run_git(
            root,
            ["ls-files", "--others", "--exclude-standard", "--", "src", "tests"],
        )
        if untracked_proc.returncode != 0:
            raise RuntimeError(f"git ls-files failed: {untracked_proc.stderr.strip()}")
        for line in untracked_proc.stdout.splitlines():
            rel = line.strip().replace("\\", "/")
            if _is_cpp_source_rel(rel):
                changed_rel.add(rel)
    else:
        status_proc = _run_git(root, ["status", "--porcelain", "--", "src", "tests"])
        if status_proc.returncode != 0:
            raise RuntimeError(f"git status failed: {status_proc.stderr.strip()}")
        for raw in status_proc.stdout.splitlines():
            if len(raw) < 4:
                continue
            entry = raw[3:].strip()
            if " -> " in entry:
                entry = entry.split(" -> ", 1)[1]
            rel = entry.replace("\\", "/")
            if _is_cpp_source_rel(rel):
                changed_rel.add(rel)

    results: list[Path] = []
    for rel in sorted(changed_rel):
        full = root / rel
        if full.is_file():
            results.append(full)
    return results


def _chunked(items: Sequence[str], size: int = 200) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _tool_or_placeholder(found: str | None, fallback_name: str, dry_run: bool) -> str:
    if found:
        return found
    if dry_run:
        return fallback_name
    raise RuntimeError(f"Required tool '{fallback_name}' was not found via scripts/_toolchain.py or PATH")


def _print_plan(steps: Sequence[PlannedCommand]) -> None:
    for step in steps:
        if step.note:
            print(f"[dry-run] {step.label}: {step.note}")
        else:
            print(f"[dry-run] {step.label}: {step.display()}")


def _tail_lines(path: Path, count: int = 60) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-count:])


def _ensure_worktree_setup(root: Path, dry_run: bool) -> None:
    if os.name != "nt" or dry_run:
        return
    git_marker = root / ".git"
    third_party = root / "third_party"
    setup_ps1 = root / "scripts" / "worktree_setup.ps1"
    if git_marker.is_file() and not third_party.exists() and setup_ps1.is_file():
        print("[dev] Missing third_party/ in git worktree; running scripts/worktree_setup.ps1...")
        proc = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(setup_ps1), "-WorktreeRoot", str(root)],
            cwd=str(root),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"scripts/worktree_setup.ps1 failed (exit={proc.returncode})")


def build_plan(
    root: Path,
    *,
    target: str = "all",
    targets: Sequence[str] | None = None,
    preset: str | None = None,
    configure: bool = False,
) -> list[PlannedCommand]:
    chosen_preset = preset or default_preset()
    build_dir = resolve_build_dir(root, chosen_preset)
    log_path = build_dir / "build.log"
    configure_log_path = build_dir / "configure.log"
    build_dir_arg = _rel_display(build_dir, root)
    log_arg = _rel_display(log_path, root)
    configure_log_arg = _rel_display(configure_log_path, root)

    need_configure = configure or (
        not (build_dir / "CMakeCache.txt").is_file() and not (build_dir / "build.ninja").is_file()
    )
    parts: list[str] = []
    if need_configure:
        parts.append(
            f"cmake --preset {_format_cmd_arg(chosen_preset)} > {_format_cmd_arg(configure_log_arg)} 2>&1"
        )

    resolved_targets = list(targets) if targets else ([target] if target != "all" else [])
    resolved_targets = [t for t in resolved_targets if t != "all"]

    cmake_build = f"cmake --build {_format_cmd_arg(build_dir_arg)}"
    if resolved_targets:
        cmake_build += " --target " + " ".join(_format_cmd_arg(t) for t in resolved_targets)
    cmake_build += f" > {_format_cmd_arg(log_arg)} 2>&1"
    parts.append(cmake_build)

    shell_cmd = _toolchain.msvc_shell_command(root, " && ".join(parts))
    target_label = ",".join(resolved_targets) if resolved_targets else "all"
    label = f"build ({target_label}, preset={chosen_preset})"
    return [
        PlannedCommand(
            label=label,
            shell_cmd=shell_cmd,
            cwd=root,
            use_ptxas_watchdog=True,
            log_path=log_path,
            configure_log_path=configure_log_path if need_configure else None,
        )
    ]


def _sync_compile_commands_after_build(root: Path, build_dir: Path) -> int:
    sync_script = root / "scripts" / "sync_compile_commands.py"
    if not sync_script.is_file():
        sync_script = Path(__file__).resolve().parent / "sync_compile_commands.py"
    if not sync_script.is_file():
        return 0
    proc = subprocess.run(
        [
            _toolchain.find_python(),
            str(sync_script),
            "--root",
            str(root),
            "--build-dir",
            str(build_dir),
            "--if-exists",
        ],
        cwd=str(root),
        check=False,
    )
    if proc.returncode != 0:
        print(
            f"ERROR: sync_compile_commands.py failed (exit={proc.returncode})",
            file=sys.stderr,
        )
    return int(proc.returncode)


def _run_build_step(
    step: PlannedCommand,
    *,
    max_ptxas_ram_mb: float = 12288.0,
    max_ptxas_wall_s: float = 300.0,
) -> int:
    assert step.shell_cmd is not None
    cwd = step.cwd or DEFAULT_ROOT
    for p in (step.log_path, step.configure_log_path):
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.unlink(missing_ok=True)
    print(f"=== {step.label} ===")
    _toolchain.ensure_sccache_basedirs(cwd)
    t0 = time.perf_counter()
    rc, stdout, stderr, watchdog_err = _toolchain.run_build_with_ptxas_watchdog(
        step.shell_cmd,
        cwd,
        max_ptxas_ram_mb=max_ptxas_ram_mb,
        max_ptxas_wall_s=max_ptxas_wall_s,
    )
    elapsed = time.perf_counter() - t0
    if rc != 0 or watchdog_err:
        if watchdog_err:
            print(f"ERROR: {watchdog_err}", file=sys.stderr)
        tail = _tail_lines(step.log_path) if step.log_path else ""
        if not tail and step.configure_log_path:
            tail = _tail_lines(step.configure_log_path)
        if tail:
            print(tail, file=sys.stderr)
        else:
            combined = (stdout + "\n" + stderr).strip()
            if combined:
                print(combined, file=sys.stderr)
        print(f"Build failed (exit={rc}) in {elapsed:.2f}s", file=sys.stderr)
        return rc if rc != 0 else 1
    log_note = f", log={step.log_path}" if step.log_path else ""
    print(f"[OK] {step.label} in {elapsed:.2f}s{log_note}")
    if step.log_path is not None:
        return _sync_compile_commands_after_build(cwd, step.log_path.parent)
    return 0


def _suite_timings_path(base_path: Path, suite_tag: str, multi: bool) -> Path:
    if not multi:
        return base_path
    suffix = base_path.suffix or ".json"
    return base_path.with_name(f"{base_path.stem}_{suite_tag}{suffix}")


def test_plan(
    root: Path,
    *,
    suite: str = "all",
    filter_substr: str | None = None,
    sanitizer_suite: bool = False,
    timings_json: str | None = None,
    build_first: bool = False,
    preset: str | None = None,
) -> list[PlannedCommand]:
    if sanitizer_suite and suite == "host":
        raise ValueError("--sanitizer-suite is only supported for 'core' or 'all' (test_core)")

    chosen_preset = preset or default_preset()
    build_dir = resolve_build_dir(root, chosen_preset)
    steps: list[PlannedCommand] = []

    if sanitizer_suite:
        selected_suites = ("core",)
    elif suite == "all":
        selected_suites = ("host", "core")
    else:
        selected_suites = (suite,)

    if build_first:
        build_target = (
            "test_host"
            if selected_suites == ("host",)
            else "test_core"
            if selected_suites == ("core",)
            else "all"
        )
        steps.extend(build_plan(root, target=build_target, preset=chosen_preset, configure=False))

    multi = len(selected_suites) > 1
    base_timings = Path(timings_json) if timings_json else None

    for tag in selected_suites:
        exe_name = _exe_name("test_host" if tag == "host" else "test_core")
        exe_path = build_dir / exe_name
        argv: list[str] = [str(exe_path)]
        if filter_substr:
            argv.extend(["--filter", filter_substr])
        if sanitizer_suite and tag == "core":
            argv.append("--sanitizer-suite")
        if base_timings is not None:
            t_path = _suite_timings_path(base_timings, tag, multi)
            argv.extend(["--timings-json", str(t_path)])
        steps.append(PlannedCommand(label=f"test ({tag})", argv=tuple(argv), cwd=root))

    return steps


def sanitize_plan(
    root: Path,
    *,
    tool: str = "memcheck",
    target: str = "test_core",
    filter_substr: str | None = None,
    sanitizer_suite: bool = False,
    scene: str = "cornell",
    preset: str | None = None,
    width: int = 128,
    height: int = 128,
    spp: int = 2,
    backend: str | None = None,
    output: str | None = None,
    dry_run: bool = False,
) -> tuple[list[PlannedCommand], Path | None]:
    if target == "momonga" and filter_substr:
        raise ValueError("--filter is only supported with --target test_core")
    if target == "momonga" and sanitizer_suite:
        raise ValueError("--sanitizer-suite is only supported with --target test_core")

    sanitizer = _tool_or_placeholder(_toolchain.find_compute_sanitizer(), "compute-sanitizer", dry_run)
    chosen_preset = preset or default_preset()
    build_dir = resolve_build_dir(root, chosen_preset)
    temp_output: Path | None = None

    sanitizer_env: tuple[tuple[str, str], ...] = (
        ((_toolchain.NV_COMPUTE_SANITIZER_IPC_ENV, "named-pipes"),) if os.name == "nt" else ()
    )

    if target == "test_core":
        exe_path = build_dir / _exe_name("test_core")
        argv: list[str] = [
            sanitizer,
            "--tool",
            tool,
            "--error-exitcode",
            "11",
            str(exe_path),
        ]
        if filter_substr:
            argv.extend(["--filter", filter_substr])
        if sanitizer_suite or not filter_substr:
            argv.append("--sanitizer-suite")
        step = PlannedCommand(
            label=f"sanitize ({tool}, test_core)",
            argv=tuple(argv),
            cwd=root,
            env=sanitizer_env,
        )
        return [step], None

    exe_path = build_dir / _exe_name("momonga")
    if output:
        out_path = Path(output)
    else:
        out_path = build_dir / f"sanity_dev_{tool}.png"
        temp_output = out_path
    argv = [
        sanitizer,
        "--tool",
        tool,
        "--error-exitcode",
        "1",
        str(exe_path),
        "--headless",
        "--scene",
        scene,
        "--width",
        str(width),
        "--height",
        str(height),
        "--spp",
        str(spp),
        "--output",
        str(out_path),
    ]
    if backend:
        argv.extend(["--backend", backend])
    step = PlannedCommand(
        label=f"sanitize ({tool}, momonga/{scene})",
        argv=tuple(argv),
        cwd=root,
        env=sanitizer_env,
    )
    return [step], temp_output


def format_plan(
    root: Path,
    *,
    changed: bool = False,
    check: bool = False,
    dry_run: bool = False,
    base_ref: str = "HEAD",
) -> list[PlannedCommand]:
    files = collect_changed_cpp_files(root, base_ref=base_ref) if changed else collect_all_cpp_files(root)
    if not files:
        scope = "changed C++/CUDA files under src/ or tests/" if changed else "src/ and tests/"
        return [PlannedCommand(label="format", note=f"0 files to process ({scope})")]

    clang_format = _tool_or_placeholder(_toolchain.find_clang_format(), "clang-format", dry_run)
    rel_files = [p.resolve().relative_to(root.resolve()).as_posix() for p in files]
    mode_args = ["--dry-run", "--Werror"] if check else ["-i"]
    mode_label = "format --check" if check else "format"

    steps: list[PlannedCommand] = []
    chunks = _chunked(rel_files)
    for idx, chunk in enumerate(chunks, start=1):
        suffix = f" (batch {idx}/{len(chunks)})" if len(chunks) > 1 else ""
        steps.append(
            PlannedCommand(
                label=f"{mode_label}{suffix}",
                argv=(clang_format, *mode_args, *chunk),
                cwd=root,
            )
        )
    return steps


def lint_plan(
    root: Path,
    *,
    changed: bool = False,
    dry_run: bool = False,
    base_ref: str = "HEAD",
) -> list[PlannedCommand]:
    python_exe = _toolchain.find_python()
    steps: list[PlannedCommand] = []
    changed_files: list[Path] | None = None

    if changed:
        changed_files = collect_changed_cpp_files(root, base_ref=base_ref)
        if not changed_files:
            steps.append(
                PlannedCommand(
                    label="check_gpu_rules (--changed)",
                    note="0 changed C++/CUDA files under src/ or tests/ (skipped)",
                )
            )
        else:
            for p in changed_files:
                rel = p.resolve().relative_to(root.resolve()).as_posix()
                steps.append(
                    PlannedCommand(
                        label=f"check_gpu_rules ({rel})",
                        argv=(python_exe, str(root / "scripts" / "check_gpu_rules.py"), "--file", str(p)),
                        cwd=root,
                    )
                )
    else:
        steps.append(
            PlannedCommand(
                label="check_gpu_rules",
                argv=(python_exe, str(root / "scripts" / "check_gpu_rules.py"), "--root", str(root)),
                cwd=root,
            )
        )

    steps.append(
        PlannedCommand(
            label="audit_test_signal",
            argv=(
                python_exe,
                str(root / "scripts" / "audit_test_signal.py"),
                "--root",
                str(root),
                "--fail-on-hazards",
            ),
            cwd=root,
        )
    )

    if changed_files is not None and not changed_files:
        steps.append(
            PlannedCommand(
                label="ast-grep (--changed)",
                note="0 changed C++/CUDA files under src/ or tests/ (skipped)",
            )
        )
    else:
        ast_grep = _tool_or_placeholder(find_ast_grep(), "ast-grep", dry_run)
        if changed_files is not None:
            rel_targets = [p.resolve().relative_to(root.resolve()).as_posix() for p in changed_files]
            steps.append(
                PlannedCommand(
                    label="ast-grep (--changed)",
                    argv=(ast_grep, "scan", "--report-style", "short", *rel_targets),
                    cwd=root,
                )
            )
        else:
            steps.append(
                PlannedCommand(
                    label="ast-grep",
                    argv=(ast_grep, "scan", "--report-style", "short", str(root / "src"), str(root / "tests")),
                    cwd=root,
                )
            )

    steps.append(
        PlannedCommand(
            label="check_duplication",
            argv=(
                python_exe,
                str(root / "scripts" / "check_duplication.py"),
                "--root",
                str(root),
                "--fail-on-clones",
            ),
            cwd=root,
        )
    )

    size_argv: list[str] = [
        python_exe,
        str(root / "scripts" / "check_size_and_complexity.py"),
        "--root",
        str(root),
        "--fail-on-complexity",
    ]
    if base_ref:
        size_argv.extend(["--diff-base", base_ref])
    steps.append(
        PlannedCommand(
            label="check_size_and_complexity",
            argv=tuple(size_argv),
            cwd=root,
        )
    )

    steps.extend(format_plan(root, changed=changed, check=True, dry_run=dry_run, base_ref=base_ref))
    return steps


def verify_plan(root: Path) -> list[PlannedCommand]:
    verify_ps1 = root / "scripts" / "verify.ps1"
    return [
        PlannedCommand(
            label="verify (scripts/verify.ps1)",
            argv=("powershell", "-ExecutionPolicy", "Bypass", "-File", str(verify_ps1)),
            cwd=root,
        )
    ]


def collect_scratch_candidates(root: Path) -> list[Path]:
    """Return sorted stray untracked/ignored scratch files in the immediate repo root only."""
    proc = _run_git(root, ["ls-files"])
    if proc.returncode != 0:
        raise RuntimeError(
            f"Refusing to scan scratch artifacts because git ls-files failed: {proc.stderr.strip()}"
        )
    tracked_root_names = {
        line.strip().replace("\\", "/")
        for line in proc.stdout.splitlines()
        if line.strip() and "/" not in line.strip().replace("\\", "/")
    }

    candidates: list[Path] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_symlink() or not entry.is_file():
            continue
        name = entry.name
        if name.startswith("."):
            continue
        if name in tracked_root_names:
            continue
        low_name = name.lower()
        if low_name in SCRATCH_EXACT_NAMES or entry.suffix.lower() in SCRATCH_EXTENSIONS:
            candidates.append(entry)
    return candidates


def _merged_step_env(step: PlannedCommand, base_env: dict[str, str] | None = None) -> dict[str, str] | None:
    if not step.env:
        return None
    env = dict(os.environ if base_env is None else base_env)
    for key, value in step.env:
        if not env.get(key):
            env[key] = value
    return env


def _execute_argv_step(step: PlannedCommand) -> int:
    print(f"=== {step.label} ===")
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(step.argv),
        cwd=str(step.cwd) if step.cwd else None,
        env=_merged_step_env(step),
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode == 0:
        print(f"[OK] {step.label} in {elapsed:.2f}s")
    else:
        print(f"[EXIT {proc.returncode}] {step.label} in {elapsed:.2f}s", file=sys.stderr)
    return int(proc.returncode)


def _execute_sanitized_test_core(step: PlannedCommand) -> int:
    print(f"=== {step.label} ===")
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(step.argv),
        cwd=str(step.cwd) if step.cwd else None,
        env=_merged_step_env(step),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - t0
    output = proc.stdout or ""
    if output:
        print(output, end="" if output.endswith("\n") else "\n")
    ok = (
        proc.returncode != 11
        and proc.returncode in (0, 2)
        and _SUMMARY_PASS_RE.search(output) is not None
        and _SAN_ZERO_ERRORS_RE.search(output) is not None
    )
    if not ok:
        print(f"[FAIL] {step.label} (exit={proc.returncode}) in {elapsed:.2f}s", file=sys.stderr)
        return 1 if proc.returncode == 0 else int(proc.returncode)
    print(f"[OK] {step.label} in {elapsed:.2f}s")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    steps = build_plan(root, target=args.target, preset=args.preset, configure=args.configure)
    if args.dry_run:
        _print_plan(steps)
        return 0
    _ensure_worktree_setup(root, dry_run=False)
    return _run_build_step(
        steps[0],
        max_ptxas_ram_mb=args.max_ptxas_ram_mb,
        max_ptxas_wall_s=args.max_ptxas_wall_s,
    )


def cmd_test(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    try:
        steps = test_plan(
            root,
            suite=args.suite,
            filter_substr=args.filter,
            sanitizer_suite=args.sanitizer_suite,
            timings_json=args.timings_json,
            build_first=args.build,
            preset=args.preset,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_plan(steps)
        return 0

    exit_codes: list[int] = []
    for step in steps:
        if step.use_ptxas_watchdog:
            _ensure_worktree_setup(root, dry_run=False)
            rc = _run_build_step(step)
            if rc != 0:
                return rc
            continue
        exe = Path(step.argv[0])
        if not exe.is_file():
            print(
                f"ERROR: test binary not found: {exe} (run 'scripts/dev.ps1 build' or pass '--build')",
                file=sys.stderr,
            )
            return 1
        exit_codes.append(_execute_argv_step(step))

    if any(code not in (0, 2) for code in exit_codes):
        return 1
    if any(code == 2 for code in exit_codes):
        return 2
    return 0


def cmd_sanitize(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    try:
        steps, temp_output = sanitize_plan(
            root,
            tool=args.tool,
            target=args.target,
            filter_substr=args.filter,
            sanitizer_suite=args.sanitizer_suite,
            scene=args.scene,
            preset=args.preset,
            width=args.width,
            height=args.height,
            spp=args.spp,
            backend=args.backend,
            output=args.output,
            dry_run=args.dry_run,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_plan(steps)
        return 0

    step = steps[0]
    exe_idx = step.argv.index("--error-exitcode") + 2
    target_exe = Path(step.argv[exe_idx])
    if not target_exe.is_file():
        print(
            f"ERROR: target binary not found: {target_exe} (build it first with 'scripts/dev.ps1 build --target {args.target}')",
            file=sys.stderr,
        )
        return 1

    try:
        if args.target == "test_core":
            return _execute_sanitized_test_core(step)
        return _execute_argv_step(step)
    finally:
        if temp_output is not None and temp_output.is_file():
            try:
                temp_output.unlink()
            except OSError:
                pass


def cmd_lint(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    try:
        steps = lint_plan(
            root,
            changed=args.changed,
            dry_run=args.dry_run,
            base_ref=args.base,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_plan(steps)
        return 0

    for step in steps:
        if step.note:
            print(f"[skip] {step.label}: {step.note}")
            continue
        rc = _execute_argv_step(step)
        if rc != 0:
            return rc
    return 0


def cmd_format(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    try:
        steps = format_plan(
            root,
            changed=args.changed,
            check=args.check,
            dry_run=args.dry_run,
            base_ref=args.base,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        _print_plan(steps)
        return 0

    for step in steps:
        if step.note:
            print(f"[skip] {step.label}: {step.note}")
            continue
        rc = _execute_argv_step(step)
        if rc != 0:
            return rc
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    steps = verify_plan(root)
    if args.dry_run:
        _print_plan(steps)
        return 0
    return _execute_argv_step(steps[0])


BUILD_SCRATCH_DIRS = (
    "verify-runs",
    "renders",
    "feature_renders",
    "pbrt_v4_showcase",
    "p0_before",
    "pbrt_probe",
)
BUILD_SCRATCH_EXTENSIONS = {".png", ".exr", ".nsys-rep", ".sqlite", ".log"}


def _collect_build_artifact_candidates(root: Path, preset: str | None = None) -> list[Path]:
    build_dir = resolve_build_dir(root, preset)
    if not build_dir.is_dir():
        return []
    found: list[Path] = []
    for name in BUILD_SCRATCH_DIRS:
        sub = build_dir / name
        if sub.is_dir() and not sub.is_symlink():
            found.append(sub)
    for child in sorted(build_dir.iterdir()):
        if child.is_file() and child.suffix.lower() in BUILD_SCRATCH_EXTENSIONS:
            found.append(child)
    return found


def _collect_bvh_cache_candidates(root: Path) -> list[Path]:
    cache_dir = _paths.resolve_paths(root).cache_dir
    if not cache_dir.is_dir():
        return []
    return sorted(p for p in cache_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bvhcache")


def _sync_assets_junction(root: Path, target_assets_dir: Path) -> None:
    if os.name != "nt":
        return
    dst = root / "assets" / "scenes"
    target = target_assets_dir.resolve()
    if dst.resolve() == target:
        return
    if dst.exists() or dst.is_symlink():
        # Only replace if it's already a junction/reparse point; never delete a real directory automatically.
        st = os.lstat(dst)
        is_reparse = bool(getattr(st, "st_file_attributes", 0) & 0x400)
        if not is_reparse:
            print(f"[paths] Skipping junction update: {dst} is a real directory (move it first).")
            return
        subprocess.run(["cmd", "/c", "rmdir", str(dst)], check=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(target)], check=True)


def cmd_paths(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    updated = False
    if (
        args.set_assets_dir is not None
        or args.set_cache_dir is not None
        or args.set_verify_dir is not None
    ):
        cfg_path = _paths.write_repo_path_config(
            root,
            assets_dir=args.set_assets_dir,
            cache_dir=args.set_cache_dir,
            verify_dir=args.set_verify_dir,
        )
        print(f"Updated {cfg_path}")
        updated = True

    resolved = _paths.resolve_paths(root)
    if args.sync_junctions:
        _sync_assets_junction(root, resolved.assets_dir)

    print(f"assets_dir : {resolved.assets_dir}")
    print(f"cache_dir  : {resolved.cache_dir}")
    print(f"verify_dir : {resolved.verify_dir}")
    print(f"repo_cfg   : {resolved.repo_config_path or '(none)'}")
    print(f"user_cfg   : {resolved.user_config_path or '(none)'}")
    if updated and not args.sync_junctions:
        print("Tip: pass --sync-junctions to update assets/scenes junction on Windows.")
    return 0


def cmd_clean_scratch(args: argparse.Namespace) -> int:
    root: Path = args.root.resolve()
    try:
        candidates = collect_scratch_candidates(root)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.build_artifacts:
        candidates.extend(_collect_build_artifact_candidates(root))
    if args.bvh_cache:
        candidates.extend(_collect_bvh_cache_candidates(root))

    apply_delete = bool(args.apply) and not bool(args.dry_run)
    if not candidates:
        mode = "apply" if apply_delete else "dry-run"
        print(f"clean-scratch ({mode}): 0 scratch item(s) found in {root}")
        return 0

    if not apply_delete:
        print(f"[dry-run] clean-scratch: {len(candidates)} scratch item(s) would be removed:")
        for p in candidates:
            label = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
            print(f"  {label}")
        return 0

    removed = 0
    for p in candidates:
        label = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
        print(f"  removed {label}")
        removed += 1
    print(f"clean-scratch: removed {removed} scratch item(s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dev.py",
        description="Unified fast-iteration developer/agent task runner for Momonga.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Repository or worktree root (default: auto-detected from scripts/dev.py).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build Momonga targets with ptxas watchdog and build/build.log.")
    p_build.add_argument("--target", choices=BUILD_TARGETS, default="all", help="CMake target to build.")
    p_build.add_argument("--preset", default=default_preset(), help="CMake configure preset.")
    p_build.add_argument("--configure", action="store_true", help="Force cmake --preset before building.")
    p_build.add_argument("--max-ptxas-ram-mb", type=float, default=12288.0, help="ptxas watchdog RAM limit (MB).")
    p_build.add_argument("--max-ptxas-wall-s", type=float, default=300.0, help="ptxas watchdog wall limit (s).")
    p_build.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_build.set_defaults(func=cmd_build)

    p_test = sub.add_parser("test", help="Run test_host and/or test_core suites.")
    p_test.add_argument("suite", nargs="?", choices=TEST_SUITES, default="all", help="Suite to run.")
    p_test.add_argument("--filter", default=None, help="Substring filter forwarded to test binaries.")
    p_test.add_argument(
        "--sanitizer-suite",
        action="store_true",
        help="Run only RunSanitized tests in test_core.",
    )
    p_test.add_argument("--timings-json", default=None, help="Write per-test timings JSON.")
    p_test.add_argument("--build", action="store_true", help="Build needed test target(s) before running.")
    p_test.add_argument("--preset", default=default_preset(), help="CMake preset determining build directory.")
    p_test.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_test.set_defaults(func=cmd_test)

    p_san = sub.add_parser("sanitize", help="Run NVIDIA compute-sanitizer on test_core or momonga.")
    p_san.add_argument("--filter", default=None, help="Substring filter for test_core.")
    p_san.add_argument("--sanitizer-suite", action="store_true", help="Pass --sanitizer-suite to test_core.")
    p_san.add_argument("--tool", choices=SANITIZER_TOOLS, default="memcheck", help="compute-sanitizer tool.")
    p_san.add_argument("--target", choices=SANITIZER_TARGETS, default="test_core", help="Binary to sanitize.")
    p_san.add_argument("--scene", default="cornell", help="Built-in scene when --target momonga.")
    p_san.add_argument("--width", type=int, default=128, help="Render width when --target momonga.")
    p_san.add_argument("--height", type=int, default=128, help="Render height when --target momonga.")
    p_san.add_argument("--spp", type=int, default=2, help="Samples per pixel when --target momonga.")
    p_san.add_argument("--backend", default=None, help="Optional --backend value when --target momonga.")
    p_san.add_argument("--output", default=None, help="Optional PNG output path when --target momonga.")
    p_san.add_argument("--preset", default=default_preset(), help="CMake preset determining build directory.")
    p_san.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_san.set_defaults(func=cmd_sanitize)

    p_lint = sub.add_parser("lint", help="Run GPU lint, test signal audit, ast-grep, duplication, and format checks.")
    p_lint.add_argument("--changed", action="store_true", help="Scope file-based checks to changed C++/CUDA files.")
    p_lint.add_argument("--base", default="HEAD", help="Git ref used with --changed (default: HEAD).")
    p_lint.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_lint.set_defaults(func=cmd_lint)

    p_fmt = sub.add_parser("format", help="Run clang-format on src/ and tests/ (or changed files).")
    p_fmt.add_argument("--changed", action="store_true", help="Format only changed C++/CUDA files.")
    p_fmt.add_argument("--base", default="HEAD", help="Git ref used with --changed (default: HEAD).")
    p_fmt.add_argument("--check", action="store_true", help="Check formatting with --dry-run --Werror.")
    p_fmt.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_fmt.set_defaults(func=cmd_format)

    p_ver = sub.add_parser("verify", help="Run the unconditional full scripts/verify.ps1 completion gate.")
    p_ver.add_argument("--dry-run", action="store_true", help="Print command without executing.")
    p_ver.set_defaults(func=cmd_verify)

    p_clean = sub.add_parser(
        "clean-scratch",
        help="List or delete stray untracked/ignored scratch artifacts (and optional build/cache scratch).",
    )
    clean_mode = p_clean.add_mutually_exclusive_group()
    clean_mode.add_argument("--dry-run", action="store_true", help="List candidates without deleting (default).")
    clean_mode.add_argument("--apply", action="store_true", help="Delete listed scratch items.")
    p_clean.add_argument(
        "--build-artifacts",
        action="store_true",
        help="Also clean build/verify-runs, build/renders, and loose build/*.{png,exr,nsys-rep,sqlite,log}.",
    )
    p_clean.add_argument(
        "--bvh-cache",
        action="store_true",
        help="Also clean *.bvhcache files in the resolved cache_dir.",
    )
    p_clean.set_defaults(func=cmd_clean_scratch)

    p_paths = sub.add_parser(
        "paths",
        help="Show or configure external assets_dir, cache_dir, and verify_dir paths.",
    )
    p_paths.add_argument("--set-assets-dir", default=None, help="Set assets_dir in .momonga.paths.json.")
    p_paths.add_argument("--set-cache-dir", default=None, help="Set cache_dir in .momonga.paths.json.")
    p_paths.add_argument("--set-verify-dir", default=None, help="Set verify_dir in .momonga.paths.json.")
    p_paths.add_argument(
        "--sync-junctions",
        action="store_true",
        help="Update the assets/scenes NTFS junction to match assets_dir.",
    )
    p_paths.set_defaults(func=cmd_paths)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
