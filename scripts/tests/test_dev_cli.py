#!/usr/bin/env python3
"""Unit tests for scripts/dev.py, scripts/dev.ps1, and scripts/verify.ps1 syntax."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import dev  # noqa: E402


def _git(cwd: Path, *args: str) -> None:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}")


def _init_temp_git_repo(tmp: Path) -> Path:
    _git(tmp, "init")
    _git(tmp, "config", "user.email", "test@momonga.local")
    _git(tmp, "config", "user.name", "Momonga Test")
    return tmp


def _run_main_captured(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = dev.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestRootAndPresets(unittest.TestCase):
    def test_default_root_resolves_worktree_root(self) -> None:
        self.assertEqual(dev.DEFAULT_ROOT.resolve(), _REPO_ROOT.resolve())
        self.assertTrue((dev.DEFAULT_ROOT / "scripts" / "dev.py").is_file())
        self.assertTrue((dev.DEFAULT_ROOT / "CMakePresets.json").is_file())

    def test_resolve_build_dir_from_presets(self) -> None:
        self.assertEqual(dev.resolve_build_dir(_REPO_ROOT, "windows-release"), _REPO_ROOT / "build")
        self.assertEqual(
            dev.resolve_build_dir(_REPO_ROOT, "windows-relwithdebinfo"),
            _REPO_ROOT / "build-relwithdebinfo",
        )
        self.assertEqual(
            dev.resolve_build_dir(_REPO_ROOT, "windows-multi-arch"),
            _REPO_ROOT / "build-multi-arch",
        )

    def test_resolve_build_dir_custom_presets_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "CMakePresets.json").write_text(
                json.dumps(
                    {
                        "version": 6,
                        "configurePresets": [
                            {"name": "custom-fast", "binaryDir": "${sourceDir}/out/custom"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                dev.resolve_build_dir(root, "custom-fast"),
                root / "out" / "custom",
            )


class TestCliParsing(unittest.TestCase):
    def test_parse_defaults_all_subcommands(self) -> None:
        parser = dev.build_parser()

        ns = parser.parse_args(["build"])
        self.assertEqual(ns.command, "build")
        self.assertEqual(ns.target, "all")
        self.assertFalse(ns.configure)
        self.assertFalse(ns.dry_run)

        ns = parser.parse_args(["test"])
        self.assertEqual(ns.command, "test")
        self.assertEqual(ns.suite, "all")
        self.assertIsNone(ns.filter)
        self.assertFalse(ns.sanitizer_suite)
        self.assertIsNone(ns.timings_json)
        self.assertFalse(ns.build)

        ns = parser.parse_args(["sanitize"])
        self.assertEqual(ns.command, "sanitize")
        self.assertEqual(ns.tool, "memcheck")
        self.assertEqual(ns.target, "test_core")
        self.assertEqual(ns.scene, "cornell")

        ns = parser.parse_args(["lint"])
        self.assertEqual(ns.command, "lint")
        self.assertFalse(ns.changed)
        self.assertFalse(ns.skip_duplication)
        self.assertFalse(ns.skip_ast_grep)

        ns = parser.parse_args(["format"])
        self.assertEqual(ns.command, "format")
        self.assertFalse(ns.changed)
        self.assertFalse(ns.check)

        ns = parser.parse_args(["verify"])
        self.assertEqual(ns.command, "verify")
        self.assertFalse(ns.fast)
        self.assertFalse(ns.skip_sanitizer)
        self.assertFalse(ns.skip_clang_tidy)

        ns = parser.parse_args(["clean-scratch"])
        self.assertEqual(ns.command, "clean-scratch")
        self.assertFalse(ns.dry_run)
        self.assertFalse(ns.apply)

    def test_invalid_choices_and_mutual_exclusion(self) -> None:
        parser = dev.build_parser()
        invalid_cases = [
            ["build", "--target", "nonexistent"],
            ["test", "gpu"],
            ["sanitize", "--tool", "bogus"],
            ["sanitize", "--target", "test_host"],
            ["clean-scratch", "--dry-run", "--apply"],
        ]
        for argv in invalid_cases:
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        parser.parse_args(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_semantic_flag_rejections(self) -> None:
        rc, _out, err = _run_main_captured(["test", "host", "--sanitizer-suite", "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("--sanitizer-suite", err)

        rc, _out, err = _run_main_captured(
            ["sanitize", "--target", "momonga", "--filter", "Foo", "--dry-run"]
        )
        self.assertEqual(rc, 2)
        self.assertIn("--filter", err)


class TestDryRunPlans(unittest.TestCase):
    def test_build_plan_unconfigured_vs_configured(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            steps = dev.build_plan(root, target="test_host", preset="windows-release", configure=False)
            self.assertEqual(len(steps), 1)
            step = steps[0]
            self.assertTrue(step.use_ptxas_watchdog)
            self.assertEqual(step.log_path, root / "build" / "build.log")
            assert step.shell_cmd is not None
            self.assertIn("cmake --preset windows-release", step.shell_cmd)
            self.assertIn("cmake --build build --target test_host", step.shell_cmd)
            self.assertIn("build.log", step.shell_cmd)

            (root / "build").mkdir()
            (root / "build" / "CMakeCache.txt").write_text("# cache\n", encoding="utf-8")

            inc_steps = dev.build_plan(root, target="momonga", preset="windows-release", configure=False)
            assert inc_steps[0].shell_cmd is not None
            self.assertNotIn("cmake --preset", inc_steps[0].shell_cmd)
            self.assertIn("cmake --build build --target momonga", inc_steps[0].shell_cmd)

            cfg_steps = dev.build_plan(root, target="all", preset="windows-release", configure=True)
            assert cfg_steps[0].shell_cmd is not None
            self.assertIn("cmake --preset windows-release", cfg_steps[0].shell_cmd)
            self.assertNotIn("--target", cfg_steps[0].shell_cmd)

    def test_test_plan_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            steps = dev.test_plan(
                root,
                suite="all",
                filter_substr="WaveA",
                timings_json="build/timings.json",
                build_first=True,
                preset="windows-release",
            )
            self.assertEqual(len(steps), 3)
            self.assertTrue(steps[0].use_ptxas_watchdog)
            self.assertIn("test_host", steps[1].argv[0])
            self.assertIn("--filter", steps[1].argv)
            self.assertIn("WaveA", steps[1].argv)
            self.assertIn(str(Path("build/timings_host.json")), steps[1].argv)
            self.assertIn("test_core", steps[2].argv[0])
            self.assertIn(str(Path("build/timings_core.json")), steps[2].argv)

            san_steps = dev.test_plan(root, suite="all", sanitizer_suite=True, preset="windows-release")
            self.assertEqual(len(san_steps), 1)
            self.assertIn("test_core", san_steps[0].argv[0])
            self.assertIn("--sanitizer-suite", san_steps[0].argv)

            host_steps = dev.test_plan(
                root, suite="host", timings_json="build/host.json", preset="windows-release"
            )
            self.assertEqual(len(host_steps), 1)
            self.assertIn(str(Path("build/host.json")), host_steps[0].argv)

    def test_sanitize_plan_test_core_and_momonga(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            steps_default, tmp_out = dev.sanitize_plan(root, dry_run=True)
            self.assertIsNone(tmp_out)
            self.assertEqual(len(steps_default), 1)
            argv = steps_default[0].argv
            self.assertIn("--tool", argv)
            self.assertIn("memcheck", argv)
            self.assertIn("11", argv)
            self.assertIn("--sanitizer-suite", argv)

            steps_filtered, _ = dev.sanitize_plan(
                root, tool="initcheck", target="test_core", filter_substr="TestP52", dry_run=True
            )
            argv_f = steps_filtered[0].argv
            self.assertIn("initcheck", argv_f)
            self.assertIn("--filter", argv_f)
            self.assertIn("TestP52", argv_f)
            self.assertNotIn("--sanitizer-suite", argv_f)

            steps_momonga, tmp_png = dev.sanitize_plan(
                root,
                tool="racecheck",
                target="momonga",
                scene="materials",
                backend="cwbvh",
                dry_run=True,
            )
            self.assertIsNotNone(tmp_png)
            argv_m = steps_momonga[0].argv
            self.assertIn("racecheck", argv_m)
            self.assertIn("--headless", argv_m)
            self.assertIn("--scene", argv_m)
            self.assertIn("materials", argv_m)
            self.assertIn("--backend", argv_m)
            self.assertIn("cwbvh", argv_m)

    def test_lint_and_format_dry_run_flags(self) -> None:
        steps_full = dev.lint_plan(_REPO_ROOT, dry_run=True)
        labels_full = [s.label for s in steps_full]
        self.assertIn("check_gpu_rules", labels_full)
        self.assertIn("audit_test_signal", labels_full)
        self.assertIn("ast-grep", labels_full)
        self.assertIn("check_duplication", labels_full)
        self.assertTrue(any(l.startswith("format --check") for l in labels_full))

        steps_skipped = dev.lint_plan(
            _REPO_ROOT, skip_duplication=True, skip_ast_grep=True, dry_run=True
        )
        labels_skipped = [s.label for s in steps_skipped]
        self.assertNotIn("ast-grep", labels_skipped)
        self.assertNotIn("check_duplication", labels_skipped)

        fmt_apply = dev.format_plan(_REPO_ROOT, check=False, dry_run=True)
        self.assertTrue(fmt_apply)
        self.assertIn("-i", fmt_apply[0].argv)

        fmt_check = dev.format_plan(_REPO_ROOT, check=True, dry_run=True)
        self.assertTrue(fmt_check)
        self.assertIn("--dry-run", fmt_check[0].argv)
        self.assertIn("--Werror", fmt_check[0].argv)

    def test_verify_plan_full_vs_fast_and_skip_flags(self) -> None:
        full_steps = dev.verify_plan(_REPO_ROOT, dry_run=True)
        self.assertEqual(len(full_steps), 1)
        self.assertEqual(full_steps[0].argv[0], "powershell")
        self.assertTrue(full_steps[0].argv[-1].endswith("verify.ps1"))

        fast_steps = dev.verify_plan(_REPO_ROOT, fast=True, dry_run=True)
        self.assertTrue(any(s.use_ptxas_watchdog for s in fast_steps))
        self.assertTrue(any("--check-ptxas" in s.argv and "--require-ptxas" in s.argv for s in fast_steps))
        self.assertTrue(any(s.label == "verify: clang-tidy" and s.note is not None for s in fast_steps))
        self.assertTrue(
            any(s.label == "verify: compute-sanitizer" and s.note is not None for s in fast_steps)
        )
        self.assertTrue(any(s.label == "test (host)" for s in fast_steps))
        self.assertTrue(any(s.label == "test (core)" for s in fast_steps))

        no_san = dev.verify_plan(_REPO_ROOT, skip_sanitizer=True, dry_run=True)
        self.assertTrue(any(s.label == "verify: clang-tidy" and s.note is None for s in no_san))
        self.assertTrue(
            any(s.label == "verify: compute-sanitizer" and s.note is not None for s in no_san)
        )

        no_tidy = dev.verify_plan(_REPO_ROOT, skip_clang_tidy=True, dry_run=True)
        self.assertTrue(any(s.label == "verify: clang-tidy" and s.note is not None for s in no_tidy))
        self.assertTrue(any("memcheck" in s.argv for s in no_tidy))
        self.assertTrue(any("initcheck" in s.argv for s in no_tidy))

        host_only = dev.verify_plan(_REPO_ROOT, fast=True, targets=["test_host"], dry_run=True)
        gpu_step = next(s for s in host_only if s.label == "verify: check_gpu_rules")
        self.assertNotIn("--require-ptxas", gpu_step.argv)
        self.assertTrue(any(s.label == "test (host)" for s in host_only))
        self.assertFalse(any(s.label == "test (core)" for s in host_only))

    def test_main_dry_run_exit_zero_all_subcommands(self) -> None:
        cases = [
            ["build", "--target", "test_host", "--configure", "--dry-run"],
            ["test", "core", "--filter", "WaveA", "--dry-run"],
            ["sanitize", "--tool", "memcheck", "--target", "test_core", "--dry-run"],
            ["lint", "--dry-run"],
            ["format", "--check", "--dry-run"],
            ["verify", "--dry-run"],
            ["verify", "--fast", "--dry-run"],
            ["clean-scratch", "--dry-run"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                rc, out, err = _run_main_captured(["--root", str(_REPO_ROOT), *argv])
                self.assertEqual(rc, 0, msg=f"stderr={err}")
                self.assertTrue(out.strip(), msg=f"expected non-empty output for {argv}")


class TestChangedScoping(unittest.TestCase):
    def test_changed_scopes_only_modified_and_untracked_cpp_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _init_temp_git_repo(Path(td))
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "docs").mkdir()
            (root / "scripts").mkdir()

            (root / "src" / "unchanged.hpp").write_text("#pragma once\n", encoding="utf-8")
            (root / "src" / "edited.cpp").write_text("int f() { return 1; }\n", encoding="utf-8")
            (root / "docs" / "notes.md").write_text("# docs\n", encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "init")

            # Clean tree -> 0 changed C++/CUDA files
            self.assertEqual(dev.collect_changed_cpp_files(root), [])
            clean_lint = dev.lint_plan(root, changed=True, dry_run=True)
            self.assertTrue(any(s.label == "check_gpu_rules (--changed)" and s.note for s in clean_lint))
            self.assertTrue(any(s.label == "ast-grep (--changed)" and s.note for s in clean_lint))
            self.assertTrue(any(s.label == "format" and s.note for s in clean_lint))

            # Modify tracked C++ file, add untracked CUDA test, edit non-C++ files
            (root / "src" / "edited.cpp").write_text("int f() { return 2; }\n", encoding="utf-8")
            (root / "tests" / "added.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
            (root / "docs" / "notes.md").write_text("# docs v2\n", encoding="utf-8")
            (root / "scripts" / "extra.py").write_text("x = 1\n", encoding="utf-8")

            changed = dev.collect_changed_cpp_files(root)
            rel_changed = [p.relative_to(root).as_posix() for p in changed]
            self.assertEqual(rel_changed, ["src/edited.cpp", "tests/added.cu"])

            lint_steps = dev.lint_plan(root, changed=True, dry_run=True)
            gpu_steps = [s for s in lint_steps if s.label.startswith("check_gpu_rules (")]
            self.assertEqual(len(gpu_steps), 2)
            self.assertTrue(all("--file" in s.argv for s in gpu_steps))

            sg_step = next(s for s in lint_steps if s.label == "ast-grep (--changed)")
            self.assertEqual(sg_step.argv[-2:], ("src/edited.cpp", "tests/added.cu"))

            fmt_step = next(s for s in lint_steps if s.label == "format --check")
            self.assertEqual(fmt_step.argv[-2:], ("src/edited.cpp", "tests/added.cu"))

            fmt_only = dev.format_plan(root, changed=True, check=False, dry_run=True)
            self.assertEqual(fmt_only[0].argv[-2:], ("src/edited.cpp", "tests/added.cu"))


class TestCleanScratchSafety(unittest.TestCase):
    def test_clean_scratch_lists_and_deletes_only_untracked_root_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _init_temp_git_repo(Path(td))
            for sub in ("docs", "assets", "src", "tests", "third_party"):
                (root / sub).mkdir()

            # Tracked root file whose suffix matches scratch extensions MUST NOT be deleted
            (root / ".gitignore").write_text("*.obj\n*.exr\n*.png\nimgui.ini\n", encoding="utf-8")
            (root / "tracked_logo.png").write_bytes(b"PNG")
            (root / "docs" / "keep.png").write_bytes(b"PNG")
            (root / "src" / "keep.cpp").write_text("int a = 0;\n", encoding="utf-8")
            _git(root, "add", "-f", ".gitignore", "tracked_logo.png", "docs/keep.png", "src/keep.cpp")
            _git(root, "commit", "-m", "init")

            # Untracked subdirectory files that MUST NEVER be touched
            protected_subfiles = [
                root / "docs" / "untracked_render.png",
                root / "assets" / "untracked_env.exr",
                root / "src" / "untracked.obj",
                root / "tests" / "untracked_out.png",
                root / "third_party" / "untracked.obj",
            ]
            for pf in protected_subfiles:
                pf.write_bytes(b"keep")

            # Non-scratch / dotfile / directory in root that MUST NEVER be touched
            (root / "README_local.md").write_text("notes\n", encoding="utf-8")
            (root / ".hidden.log").write_text("hidden\n", encoding="utf-8")
            (root / "dir_named.png").mkdir()

            # Genuine untracked stray root scratch artifacts
            stray_names = ["dump.exr", "imgui.ini", "render.png", "stray.obj", "trace.log"]
            for name in stray_names:
                (root / name).write_bytes(b"scratch")

            candidates = [p.name for p in dev.collect_scratch_candidates(root)]
            self.assertEqual(candidates, stray_names)

            # Default & --dry-run must NOT delete anything
            rc, out, _err = _run_main_captured(["--root", str(root), "clean-scratch"])
            self.assertEqual(rc, 0)
            self.assertIn("[dry-run]", out)
            for name in stray_names:
                self.assertTrue((root / name).is_file())

            rc, out, _err = _run_main_captured(["--root", str(root), "clean-scratch", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("render.png", out)
            for name in stray_names:
                self.assertTrue((root / name).is_file())

            # --apply deletes ONLY the stray root scratch files
            rc, out, _err = _run_main_captured(["--root", str(root), "clean-scratch", "--apply"])
            self.assertEqual(rc, 0)
            self.assertIn("removed 5", out)
            for name in stray_names:
                self.assertFalse((root / name).exists())

            # Everything protected remains intact
            self.assertTrue((root / "tracked_logo.png").is_file())
            self.assertTrue((root / "README_local.md").is_file())
            self.assertTrue((root / ".hidden.log").is_file())
            self.assertTrue((root / "dir_named.png").is_dir())
            for pf in protected_subfiles:
                self.assertTrue(pf.is_file(), msg=f"protected file missing: {pf}")

    def test_clean_scratch_refuses_non_git_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "render.png").write_bytes(b"scratch")
            rc, _out, err = _run_main_captured(["--root", str(root), "clean-scratch", "--apply"])
            self.assertEqual(rc, 2)
            self.assertIn("git ls-files", err)
            self.assertTrue((root / "render.png").is_file())


@unittest.skipUnless(os.name == "nt", "PowerShell AST and wrapper tests require Windows")
class TestPowerShellScripts(unittest.TestCase):
    def _assert_powershell_ast_valid(self, script_path: Path) -> None:
        self.assertTrue(script_path.is_file(), msg=f"Missing script: {script_path}")
        ps_cmd = (
            "$tokens = $null; $errors = $null; "
            f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$tokens, [ref]$errors); "
            "if ($errors.Count -gt 0) { $errors | ForEach-Object { [Console]::Error.WriteLine($_.ToString()) }; exit 1 }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"PowerShell AST parse failed for {script_path}:\n{proc.stderr}\n{proc.stdout}",
        )

    def test_dev_ps1_and_verify_ps1_ast_syntax(self) -> None:
        self._assert_powershell_ast_valid(_REPO_ROOT / "scripts" / "dev.ps1")
        self._assert_powershell_ast_valid(_REPO_ROOT / "scripts" / "verify.ps1")

    def test_dev_ps1_forwards_args_and_preserves_exit_codes(self) -> None:
        dev_ps1 = str(_REPO_ROOT / "scripts" / "dev.ps1")

        ok_proc = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", dev_ps1, "verify", "--fast", "--dry-run"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        self.assertIn("[dry-run]", ok_proc.stdout)

        bad_proc = subprocess.run(
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", dev_ps1, "build", "--target", "badtarget"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad_proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
