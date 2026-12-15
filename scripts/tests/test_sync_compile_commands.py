#!/usr/bin/env python3
"""Unit tests for scripts/sync_compile_commands.py, run_clang_tidy reuse, and worktree setup."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_clang_tidy  # noqa: E402
import sync_compile_commands  # noqa: E402


class StripLauncherTests(unittest.TestCase):
    def test_strip_command_windows_and_posix_variants(self) -> None:
        cases = [
            (
                "sccache cl.exe /nologo /TP -c foo.cpp",
                "cl.exe /nologo /TP -c foo.cpp",
            ),
            (
                "sccache.exe cl.exe /nologo /TP -c foo.cpp",
                "cl.exe /nologo /TP -c foo.cpp",
            ),
            (
                r"C:\Users\jd537\AppData\Local\Microsoft\WinGet\Links\sccache.exe "
                r"C:\PROGRA~1\MSVC\cl.exe /nologo -c foo.cpp",
                r"C:\PROGRA~1\MSVC\cl.exe /nologo -c foo.cpp",
            ),
            (
                r'"C:\Program Files\sccache\sccache.exe" C:\CUDA\bin\nvcc.exe -x cu -c a.cu',
                r"C:\CUDA\bin\nvcc.exe -x cu -c a.cu",
            ),
            (
                '"C:/Program Files/sccache/sccache.exe" cl.exe /c a.cpp',
                "cl.exe /c a.cpp",
            ),
            (
                '"sccache.exe" cl.exe /c a.cpp',
                "cl.exe /c a.cpp",
            ),
            (
                "/usr/bin/ccache clang++ -std=c++20 -c foo.cpp",
                "clang++ -std=c++20 -c foo.cpp",
            ),
            (
                "'/opt/my tools/ccache' g++ -std=c++20 -c foo.cpp",
                "g++ -std=c++20 -c foo.cpp",
            ),
            (
                "   SCCACHE.EXE   cl.exe /c foo.cpp",
                "cl.exe /c foo.cpp",
            ),
            (
                "sccache /usr/local/bin/ccache clang++ -c foo.cpp",
                "clang++ -c foo.cpp",
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(sync_compile_commands.strip_launcher_from_command(raw), expected)

    def test_strip_command_leaves_non_launchers_intact(self) -> None:
        unchanged_cases = [
            r'C:\MSVC\cl.exe /nologo -I"C:\Program Files\sccache" -c foo.cpp',
            r'"C:\Program Files\LLVM\bin\clang++.exe" -I/usr/bin/ccache -c foo.cpp',
            "my_sccache.exe cl.exe -c foo.cpp",
            r'"C:\tools\my_sccache.exe" cl.exe -c foo.cpp',
            "sccache.bak cl.exe -c foo.cpp",
            "sccache ",
        ]
        for raw in unchanged_cases:
            with self.subTest(raw=raw):
                self.assertEqual(sync_compile_commands.strip_launcher_from_command(raw), raw)

    def test_strip_arguments_variants(self) -> None:
        cases = [
            (
                ["sccache.exe", "cl.exe", "/nologo", "-c", "a.cpp"],
                ["cl.exe", "/nologo", "-c", "a.cpp"],
            ),
            (
                [r'"C:\Program Files\sccache\sccache.exe"', "nvcc.exe", "-x", "cu", "-c", "a.cu"],
                ["nvcc.exe", "-x", "cu", "-c", "a.cu"],
            ),
            (
                [r"C:\tools\sccache.exe", "cl.exe", "-c", "a.cpp"],
                ["cl.exe", "-c", "a.cpp"],
            ),
            (
                ["/usr/local/bin/ccache", "clang++", "-std=c++20", "-c", "a.cpp"],
                ["clang++", "-std=c++20", "-c", "a.cpp"],
            ),
            (
                ["sccache", "/usr/bin/ccache", "clang++", "-c", "a.cpp"],
                ["clang++", "-c", "a.cpp"],
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(sync_compile_commands.strip_launcher_from_arguments(raw), expected)

    def test_strip_arguments_leaves_non_launchers_and_singleton_intact(self) -> None:
        unchanged_cases = [
            ["cl.exe", "/nologo", "-c", "a.cpp"],
            ["my_sccache.exe", "cl.exe", "-c", "a.cpp"],
            ["sccache.bak", "cl.exe", "-c", "a.cpp"],
            ["sccache"],
        ]
        for raw in unchanged_cases:
            with self.subTest(raw=raw):
                self.assertEqual(sync_compile_commands.strip_launcher_from_arguments(raw), raw)


class SyncBehaviorTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = sync_compile_commands.main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_idempotent_write_preserves_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            src_cpp = root / "src" / "main.cpp"
            src_cu = root / "src" / "gpu.cu"
            entries = [
                {
                    "directory": str(build_dir),
                    "command": (
                        r'"C:\Program Files\sccache\sccache.exe" cl.exe /nologo -std:c++20 -c '
                        + str(src_cpp)
                    ),
                    "file": str(src_cpp),
                },
                {
                    "directory": str(build_dir),
                    "arguments": ["/usr/bin/ccache", "nvcc.exe", "-x", "cu", "-c", str(src_cu)],
                    "file": str(src_cu),
                },
            ]
            (build_dir / "compile_commands.json").write_text(
                json.dumps(entries, indent=2), encoding="utf-8"
            )

            res1, sanitized1 = sync_compile_commands.sync_compile_commands(build_dir)
            self.assertEqual(res1.status, "updated")
            self.assertTrue(res1.wrote)
            self.assertEqual(res1.total_entries, 2)
            self.assertEqual(res1.stripped_entries, 2)
            out_path = build_dir / ".clangd_cc" / "compile_commands.json"
            self.assertEqual(res1.output_path, out_path)
            self.assertTrue(out_path.is_file())
            self.assertTrue(sanitized1[0]["command"].startswith("cl.exe "))
            self.assertEqual(sanitized1[1]["arguments"][0], "nvcc.exe")

            # Pin an older deterministic mtime, then re-sync identical input.
            pinned_sec = out_path.stat().st_mtime - 120.0
            os.utime(out_path, (pinned_sec, pinned_sec))
            mtime_before = out_path.stat().st_mtime_ns

            res2, _ = sync_compile_commands.sync_compile_commands(build_dir)
            self.assertEqual(res2.status, "unchanged")
            self.assertFalse(res2.wrote)
            self.assertEqual(out_path.stat().st_mtime_ns, mtime_before)

            # Mutating input updates output and advances mtime.
            entries[0]["command"] = "sccache.exe cl.exe /nologo /O2 -std:c++20 -c " + str(src_cpp)
            (build_dir / "compile_commands.json").write_text(
                json.dumps(entries, indent=2), encoding="utf-8"
            )
            res3, _ = sync_compile_commands.sync_compile_commands(build_dir)
            self.assertEqual(res3.status, "updated")
            self.assertTrue(res3.wrote)
            self.assertNotEqual(out_path.stat().st_mtime_ns, mtime_before)

    def test_if_exists_and_missing_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt_root = root / "wt"
            primary_root = root / "primary"
            wt_root.mkdir()
            (primary_root / "build").mkdir(parents=True)
            (primary_root / "build" / "compile_commands.json").write_text(
                json.dumps(
                    [
                        {
                            "directory": str(primary_root / "build"),
                            "command": "cl.exe -c a.cpp",
                            "file": str(primary_root / "src" / "a.cpp"),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            # Without --if-exists: exits non-zero.
            rc_err, _, stderr_err = self._run_cli(["--root", str(wt_root)])
            self.assertNotEqual(rc_err, 0)
            self.assertIn("missing", stderr_err.lower())

            # With --if-exists and --fallback-from: exits 0, reports diagnostics, never copies.
            rc_ok, stdout_ok, stderr_ok = self._run_cli(
                [
                    "--root",
                    str(wt_root),
                    "--if-exists",
                    "--fallback-from",
                    str(primary_root),
                ]
            )
            self.assertEqual(rc_ok, 0)
            self.assertEqual(stderr_ok, "")
            self.assertIn("skipped", stdout_ok.lower())
            self.assertIn("never reused", stdout_ok.lower())
            self.assertFalse((wt_root / "build" / ".clangd_cc").exists())

    def test_check_mode_detects_missing_stale_and_synced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            (build_dir / "compile_commands.json").write_text(
                json.dumps(
                    [
                        {
                            "directory": str(build_dir),
                            "command": "sccache cl.exe -c a.cpp",
                            "file": str(root / "src" / "a.cpp"),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            # Missing output -> --check fails without writing.
            rc_missing, _, stderr_missing = self._run_cli(["--root", str(root), "--check"])
            self.assertNotEqual(rc_missing, 0)
            self.assertIn("OUT OF SYNC", stderr_missing)
            self.assertFalse((build_dir / ".clangd_cc" / "compile_commands.json").exists())

            # Sync -> succeeds.
            rc_sync, _, _ = self._run_cli(["--root", str(root)])
            self.assertEqual(rc_sync, 0)

            # Check -> succeeds when synced.
            rc_ok, stdout_ok, _ = self._run_cli(["--root", str(root), "--check"])
            self.assertEqual(rc_ok, 0)
            self.assertIn("up to date", stdout_ok.lower())

            # Corrupt/stale output -> --check fails and does not overwrite.
            out_path = build_dir / ".clangd_cc" / "compile_commands.json"
            out_path.write_text("[]\n", encoding="utf-8")
            rc_stale, _, stderr_stale = self._run_cli(["--root", str(root), "--check"])
            self.assertNotEqual(rc_stale, 0)
            self.assertIn("OUT OF SYNC", stderr_stale)
            self.assertEqual(out_path.read_text(encoding="utf-8"), "[]\n")

    def test_fallback_from_warns_on_cross_worktree_entries_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wt_root = root / "wt"
            primary_root = root / "primary"
            (wt_root / "build").mkdir(parents=True)
            primary_root.mkdir()
            (wt_root / "build" / "compile_commands.json").write_text(
                json.dumps(
                    [
                        {
                            "directory": str(primary_root / "build"),
                            "command": "sccache cl.exe -c a.cpp",
                            "file": str(primary_root / "src" / "a.cpp"),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            rc, _, stderr = self._run_cli(
                ["--root", str(wt_root), "--fallback-from", str(primary_root)]
            )
            self.assertEqual(rc, 0)
            self.assertIn("warning:", stderr.lower())
            self.assertIn("primary checkout", stderr.lower())

    def test_run_clang_tidy_reuses_sync_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            build_dir.mkdir()
            src_file = (root / "src" / "foo.cpp").resolve()
            (build_dir / "compile_commands.json").write_text(
                json.dumps(
                    [
                        {
                            "directory": str(build_dir),
                            "command": f"sccache.exe cl.exe /nologo -c {src_file}",
                            "file": str(src_file),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cmds, db_dir = run_clang_tidy._load_and_sanitize_compile_commands(build_dir)
            self.assertEqual(db_dir, (build_dir / ".clangd_cc").resolve())
            self.assertEqual(cmds[str(src_file).lower()], f"cl.exe /nologo -c {src_file}")
            out_path = db_dir / "compile_commands.json"
            self.assertTrue(out_path.is_file())
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(written[0]["command"], f"cl.exe /nologo -c {src_file}")


class ConfigAndPowerShellAstTests(unittest.TestCase):
    def test_worktree_setup_ps1_ast_syntax_and_params(self) -> None:
        ps_exe = shutil.which("powershell") or shutil.which("pwsh")
        if ps_exe is None:
            self.skipTest("PowerShell not installed on this host")

        script_path = REPO_ROOT / "scripts" / "worktree_setup.ps1"
        self.assertTrue(script_path.is_file())

        ps_cmd = (
            "$tokens = $null; $errors = $null; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script_path}', "
            "[ref]$tokens, [ref]$errors); "
            "$params = @($ast.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath }); "
            "$errs = @($errors | ForEach-Object { $_.Message }); "
            "@{ errors = $errs; params = $params } | ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"PowerShell failed: {proc.stderr}")
        parsed = json.loads(proc.stdout.strip())
        errors = parsed.get("errors") or []
        if isinstance(errors, str):
            errors = [errors]
        params = parsed.get("params") or []
        if isinstance(params, str):
            params = [params]
        self.assertEqual(errors, [], msg=f"PowerShell AST parse errors: {errors}")
        self.assertIn("WorktreeRoot", params)
        self.assertIn("Configure", params)
        self.assertIn("SyncClangd", params)

    def test_clangd_and_serena_config_alignment(self) -> None:
        clangd_text = (REPO_ROOT / ".clangd").read_text(encoding="utf-8")
        self.assertIn("CompilationDatabase: build/.clangd_cc", clangd_text)

        serena_text = (REPO_ROOT / ".serena" / "project.yml").read_text(encoding="utf-8")
        self.assertIn("- build-multi-arch", serena_text)
        self.assertIn("scripts/sync_compile_commands.py --if-exists", serena_text)


if __name__ == "__main__":
    unittest.main()
