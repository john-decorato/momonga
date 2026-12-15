"""Unit tests for scripts/check_size_and_complexity.py."""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import check_size_and_complexity as csc


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def _init_repo(root: Path) -> None:
    _git(root, "init")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "scripts").mkdir()
    (root / "src" / "base.cpp").write_text("int ok() { return 0; }\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "init")


def _make_cpp_func(name: str, body_stmts: int, branches: int = 0, allow_comment: bool = False) -> str:
    lines: list[str] = []
    if allow_comment:
        lines.append("// size-lint: allow-complex-function")
    lines.append(f"int {name}(int x) {{")
    lines.append("    int acc = x;")
    for i in range(branches):
        lines.append(f"    if (acc == {i}) acc += {i + 1};")
    remaining = max(0, body_stmts - branches)
    for i in range(remaining):
        lines.append(f"    acc += {i};")
    lines.append("    return acc;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = csc.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestFunctionComplexityGate(unittest.TestCase):
    def test_new_function_over_nloc_or_ccn_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            (root / "src" / "new_mod.cpp").write_text(
                _make_cpp_func("TooLong", body_stmts=25, branches=2),
                encoding="utf-8",
            )
            rc, out, err = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--max-fn-ccn",
                    "10",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc, 1, msg=f"out={out} err={err}")
            self.assertIn("TooLong", out)
            self.assertIn("new function exceeds budget", out)

    def test_allow_comment_exempts_complex_function(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            (root / "src" / "table.cpp").write_text(
                _make_cpp_func("FlagTable", body_stmts=25, branches=2, allow_comment=True),
                encoding="utf-8",
            )
            rc, out, err = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--max-fn-ccn",
                    "10",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc, 0, msg=f"out={out} err={err}")
            self.assertIn("OK", out)

    def test_legacy_function_small_fix_allowed_but_large_growth_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            legacy_file = root / "src" / "legacy.cpp"
            legacy_file.write_text(_make_cpp_func("OldGiant", body_stmts=30), encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "add legacy giant")

            # Small bug fix (+3 lines <= grace +5): allowed
            legacy_file.write_text(_make_cpp_func("OldGiant", body_stmts=33), encoding="utf-8")
            rc_ok, out_ok, err_ok = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--legacy-nloc-grace",
                    "5",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc_ok, 0, msg=f"out={out_ok} err={err_ok}")

            # Large growth (+10 lines > grace +5): flagged
            legacy_file.write_text(_make_cpp_func("OldGiant", body_stmts=40), encoding="utf-8")
            rc_fail, out_fail, err_fail = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--legacy-nloc-grace",
                    "5",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc_fail, 1, msg=f"out={out_fail} err={err_fail}")
            self.assertIn("legacy function NLOC grew", out_fail)

    def test_compliant_function_pushed_over_limit_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            f = root / "src" / "grow.cpp"
            f.write_text(_make_cpp_func("GrowsOver", body_stmts=10), encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "add compliant fn")

            f.write_text(_make_cpp_func("GrowsOver", body_stmts=24), encoding="utf-8")
            rc, out, err = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc, 1, msg=f"out={out} err={err}")
            self.assertIn("NLOC crossed limit", out)

    def test_python_scripts_checked_but_tests_excluded_from_complexity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            (root / "tests" / "test_big.cpp").write_text(
                _make_cpp_func("TestBigTable", body_stmts=30),
                encoding="utf-8",
            )
            rc_tests, out_tests, err_tests = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc_tests, 0, msg=f"out={out_tests} err={err_tests}")

            py_body = "\n".join(f"    acc += {i}" for i in range(26))
            (root / "scripts" / "tool_mod.py").write_text(
                f"def big_helper(x):\n    acc = x\n{py_body}\n    return acc\n",
                encoding="utf-8",
            )
            rc_py, out_py, err_py = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-fn-nloc",
                    "20",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc_py, 1, msg=f"out={out_py} err={err_py}")
            self.assertIn("big_helper", out_py)


class TestFileSizeRatchet(unittest.TestCase):
    def test_new_non_lut_file_over_limit_warns_advisory_and_lut_is_exempt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            big_lines = "\n".join(f"// line {i}" for i in range(60)) + "\n"
            (root / "src" / "new_monolith.hpp").write_text(big_lines, encoding="utf-8")
            (root / "src" / "custom_lut.cpp").write_text(big_lines, encoding="utf-8")

            rc_adv, out_adv, err_adv = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-new-file-lines",
                    "50",
                    "--fail-on-complexity",
                ]
            )
            self.assertEqual(rc_adv, 0, msg=f"out={out_adv} err={err_adv}")
            self.assertIn("[WARN] check_size_and_complexity: src/new_monolith.hpp", out_adv)
            self.assertNotIn("custom_lut.cpp", out_adv)

            rc_strict, _, _ = _run_main(
                [
                    "--root",
                    str(root),
                    "--max-new-file-lines",
                    "50",
                    "--fail-on-file-size",
                ]
            )
            self.assertEqual(rc_strict, 1)

    def test_large_file_growth_ratchet_warns_only_above_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_repo(root)
            large = root / "src" / "already_large.hpp"
            base_text = "\n".join(f"// line {i}" for i in range(100)) + "\n"
            large.write_text(base_text, encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-m", "add large file")

            # Growth +5 <= budget +10 -> no warning
            large.write_text(base_text + "\n".join(f"// extra {i}" for i in range(5)) + "\n", encoding="utf-8")
            rc_ok, out_ok, _ = _run_main(
                [
                    "--root",
                    str(root),
                    "--large-file-threshold",
                    "100",
                    "--max-large-file-growth",
                    "10",
                ]
            )
            self.assertEqual(rc_ok, 0)
            self.assertNotIn("[WARN]", out_ok)

            # Growth +15 > budget +10 -> advisory warning (exit 0 unless --fail-on-file-size)
            large.write_text(base_text + "\n".join(f"// extra {i}" for i in range(15)) + "\n", encoding="utf-8")
            rc_warn, out_warn, _ = _run_main(
                [
                    "--root",
                    str(root),
                    "--large-file-threshold",
                    "100",
                    "--max-large-file-growth",
                    "10",
                ]
            )
            self.assertEqual(rc_warn, 0)
            self.assertIn("large file grew by +15 lines", out_warn)


if __name__ == "__main__":
    unittest.main()
