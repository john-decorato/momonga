#!/usr/bin/env python3
"""Unit tests for scripts/preflight_pr.py and scripts/install_git_hooks.py."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import install_git_hooks
import preflight_pr

VALID_DECISIONS_HEADER = "ts\tphase\tdecision\twhy\tevidence\tresult\n"
VALID_DECISIONS_ROW_1 = (
    "2026-12-10T00:00:00Z\tP0\tInitial setup\tEstablish baseline\t"
    "commit abc1234\tBaseline verified\n"
)
VALID_DECISIONS_ROW_2 = (
    "2026-12-14T12:00:00Z\tP5\tAdd preflight\tAutomate closeout\t"
    "unittest pass\tTooling ready\n"
)


def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _init_temp_git_repo(repo_dir: Path, initial_branch: str = "main") -> None:
    proc = _git(repo_dir, "init", "-b", initial_branch)
    if proc.returncode != 0:
        raise RuntimeError(f"git init failed: {proc.stderr}")
    _git(repo_dir, "config", "user.name", "Momonga Test")
    _git(repo_dir, "config", "user.email", "test@momonga.local")
    # Ensure temp repos do not inherit a global core.hooksPath
    _git(repo_dir, "config", "--local", "core.hooksPath", str(repo_dir / ".git" / "hooks"))
    (repo_dir / ".gitignore").write_text("*.obj\n*.exr\n*.png\n!docs/renders/*.png\n", encoding="utf-8")
    (repo_dir / "decisions.tsv").write_text(
        VALID_DECISIONS_HEADER + VALID_DECISIONS_ROW_1, encoding="utf-8"
    )
    (repo_dir / "README.md").write_text("# Temp Repo\n", encoding="utf-8")
    _git(repo_dir, "add", ".gitignore", "decisions.tsv", "README.md")
    commit_proc = _git(repo_dir, "commit", "-m", "chore: initial commit")
    if commit_proc.returncode != 0:
        raise RuntimeError(f"initial commit failed: {commit_proc.stderr}")


class PreflightPrTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="momonga_preflight_test_")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        _init_temp_git_repo(self.repo, initial_branch="main")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_branch_guard_fails_on_main_and_passes_on_feature_branch(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = preflight_pr.main(["--root", str(self.repo), "--skip-bd", "--json"])
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertFalse(data["ok"])
        self.assertTrue(data["branch"]["is_main"])
        self.assertEqual(data["branch"]["branch"], "main")
        self.assertTrue(any("main" in err for err in data["errors"]))

        chk = _git(self.repo, "checkout", "-b", "feat/tooling-preflight")
        self.assertEqual(chk.returncode, 0, chk.stderr)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = preflight_pr.main(["--root", str(self.repo), "--skip-bd", "--json"])
        self.assertEqual(rc2, 0)
        data2 = json.loads(buf2.getvalue())
        self.assertTrue(data2["ok"])
        self.assertFalse(data2["branch"]["is_main"])
        self.assertEqual(data2["branch"]["branch"], "feat/tooling-preflight")

    def test_stray_root_scratch_detection_catches_gitignored_artifacts(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/scratch-check")

        # Create root scratch files that .gitignore would normally hide from git status
        (self.repo / "render.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (self.repo / "mesh.obj").write_text("v 0 0 0\n", encoding="utf-8")
        (self.repo / "output.exr").write_bytes(b"v/1\x01")
        # Nested render under docs/renders/ is legitimate and must NOT be flagged
        nested = self.repo / "docs" / "renders" / "cornell.png"
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(b"\x89PNG\r\n\x1a\n")

        report = preflight_pr.run_preflight(self.repo, skip_bd=True)
        self.assertFalse(report["ok"])
        self.assertEqual(
            report["working_tree"]["stray_root_scratch"],
            ["mesh.obj", "output.exr", "render.png"],
        )
        self.assertTrue(any("Stray root scratch" in e for e in report["errors"]))

        for name in ("render.png", "mesh.obj", "output.exr"):
            (self.repo / name).unlink()

        clean_report = preflight_pr.run_preflight(self.repo, skip_bd=True)
        self.assertTrue(clean_report["ok"])
        self.assertEqual(clean_report["working_tree"]["stray_root_scratch"], [])

    def test_working_tree_tracks_staged_modified_untracked(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/wt-status")

        (self.repo / "staged.txt").write_text("staged\n", encoding="utf-8")
        _git(self.repo, "add", "staged.txt")
        (self.repo / "README.md").write_text("# Modified\n", encoding="utf-8")
        (self.repo / "notes.txt").write_text("untracked\n", encoding="utf-8")

        report = preflight_pr.run_preflight(self.repo, skip_bd=True)
        self.assertTrue(report["ok"])
        self.assertFalse(report["working_tree"]["clean"])
        self.assertEqual(report["working_tree"]["staged"], ["staged.txt"])
        self.assertEqual(report["working_tree"]["modified"], ["README.md"])
        self.assertEqual(report["working_tree"]["untracked"], ["notes.txt"])

        strict = preflight_pr.run_preflight(self.repo, require_clean=True, skip_bd=True)
        self.assertFalse(strict["ok"])

    def test_decisions_tsv_validation_and_require_decision_row(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/decisions-check")

        # No new row: advisory warning by default, hard failure with --require-decision-row
        advisory = preflight_pr.run_preflight(self.repo, skip_bd=True)
        self.assertTrue(advisory["ok"])
        self.assertTrue(advisory["decisions"]["format_valid"])
        self.assertEqual(advisory["decisions"]["branch_added_rows"], 0)
        self.assertTrue(any("decisions.tsv" in w for w in advisory["warnings"]))

        enforced = preflight_pr.run_preflight(
            self.repo, require_decision_row=True, skip_bd=True
        )
        self.assertFalse(enforced["ok"])
        self.assertTrue(any("decisions.tsv" in e for e in enforced["errors"]))

        # Append a valid row (even before committing) -> passes --require-decision-row
        dec_path = self.repo / "decisions.tsv"
        dec_path.write_text(
            VALID_DECISIONS_HEADER + VALID_DECISIONS_ROW_1 + VALID_DECISIONS_ROW_2,
            encoding="utf-8",
        )
        with_row = preflight_pr.run_preflight(
            self.repo, require_decision_row=True, skip_bd=True
        )
        self.assertTrue(with_row["ok"], with_row["errors"])
        self.assertEqual(with_row["decisions"]["branch_added_rows"], 1)
        self.assertEqual(with_row["decisions"]["row_count"], 2)

        # Malformed row (wrong column count + bad timestamp) -> fails format validation
        dec_path.write_text(
            VALID_DECISIONS_HEADER + VALID_DECISIONS_ROW_1 + "not-a-ts\tonly-two-cols\n",
            encoding="utf-8",
        )
        bad_fmt = preflight_pr.run_preflight(self.repo, skip_bd=True)
        self.assertFalse(bad_fmt["ok"])
        self.assertFalse(bad_fmt["decisions"]["format_valid"])
        self.assertTrue(any("decisions.tsv:3:" in e for e in bad_fmt["errors"]))

    def test_beads_offline_does_not_fail_and_parses_open_in_progress(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/beads-check")
        (self.repo / ".beads").mkdir()

        offline_proc = subprocess.CompletedProcess(
            args=["bd"], returncode=1, stdout="", stderr="dolt server unreachable"
        )
        with (
            mock.patch.object(preflight_pr.shutil, "which", return_value="bd"),
            mock.patch.object(preflight_pr.subprocess, "run", return_value=offline_proc),
        ):
            bd_offline = preflight_pr.check_beads(self.repo)
        self.assertTrue(bd_offline["installed"])
        self.assertFalse(bd_offline["available"])
        self.assertIn("dolt server unreachable", bd_offline["note"])

        sample_json = json.dumps(
            [
                {"id": "momonga-1", "title": "Active task", "status": "in_progress", "priority": 1, "issue_type": "task"},
                {"id": "momonga-2", "title": "Queued task", "status": "open", "priority": 2, "issue_type": "task"},
                {"id": "momonga-3", "title": "Second open", "status": "open", "priority": 2, "issue_type": "bug"},
            ]
        )
        ok_proc = subprocess.CompletedProcess(
            args=["bd"], returncode=0, stdout=sample_json, stderr=""
        )
        with (
            mock.patch.object(preflight_pr.shutil, "which", return_value="bd"),
            mock.patch.object(preflight_pr.subprocess, "run", return_value=ok_proc),
        ):
            bd_online = preflight_pr.check_beads(self.repo)
        self.assertTrue(bd_online["available"])
        self.assertEqual(bd_online["in_progress_count"], 1)
        self.assertEqual(bd_online["open_count"], 2)
        self.assertEqual(bd_online["in_progress"][0]["id"], "momonga-1")

    def test_format_pr_summary_markdown_generation(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/pr-summary")
        (self.repo / "decisions.tsv").write_text(
            VALID_DECISIONS_HEADER + VALID_DECISIONS_ROW_1 + VALID_DECISIONS_ROW_2,
            encoding="utf-8",
        )
        _git(self.repo, "add", "decisions.tsv")
        _git(self.repo, "commit", "-m", "docs: add decision row")

        build_dir = self.repo / "build"
        build_dir.mkdir()
        build_log = build_dir / "build.log"
        build_log.write_text(
            "ptxas info    : Compiling entry function '_ZN4pbrt7kernels16EvalGlossyKernelEv' for 'sm_86'\n"
            "ptxas info    : Function properties for _ZN4pbrt7kernels16EvalGlossyKernelEv\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 168 registers, 384 bytes cmem[0]\n"
            "ptxas info    : Compiling entry function '_ZN4pbrt7kernels14TraceRaysKernelEv' for 'sm_86'\n"
            "ptxas info    : Function properties for _ZN4pbrt7kernels14TraceRaysKernelEv\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 120 registers, 256 bytes cmem[0]\n",
            encoding="utf-8",
        )

        host_timings = build_dir / "test_host_timings.json"
        host_timings.write_text(
            json.dumps(
                [
                    {"name": "TestFrameAndOffsetOrigin", "elapsed_ms": 12.5, "passed": True},
                    {"name": "TestBsdfMatrixOracle", "elapsed_ms": 340.25, "passed": True},
                ]
            ),
            encoding="utf-8",
        )
        core_timings = build_dir / "test_core_timings.json"
        core_timings.write_text(
            json.dumps(
                [
                    {"name": "TestCWBVHOracleAllScenes", "elapsed_ms": 815.0, "passed": True},
                ]
            ),
            encoding="utf-8",
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = preflight_pr.main(
                [
                    "--root",
                    str(self.repo),
                    "--build-log",
                    str(build_log),
                    "--timings-json",
                    str(host_timings),
                    "--timings-json",
                    str(core_timings),
                    "--skip-bd",
                    "--format-pr-summary",
                ]
            )
        self.assertEqual(rc, 0)
        md = buf.getvalue()
        self.assertIn("## PR Verification Summary", md)
        self.assertIn("| Check | Status | Details |", md)
        self.assertIn("`feat/pr-summary`", md)
        self.assertIn("| Build Warnings (`build.log`) | PASS | 0 compiler warning(s) |", md)
        self.assertIn(
            "| CUDA `ptxas` / `cuobjdump` | PASS | 2 kernels, max 168 regs, 0 spilling (`build_log`) |",
            md,
        )
        self.assertIn(
            "| Test Timings (`test_host_timings`) | PASS | 2/2 passed in 0.35s (slowest: `TestBsdfMatrixOracle` 340.2 ms) |",
            md,
        )
        self.assertIn(
            "| Test Timings (`test_core_timings`) | PASS | 1/1 passed in 0.81s (slowest: `TestCWBVHOracleAllScenes` 815.0 ms) |",
            md,
        )
        self.assertIn("### Top CUDA Kernels by Register Count", md)
        self.assertIn("`kernels::EvalGlossyKernel`", md)

        # Verify warnings + spills render as FAIL rows in the Markdown table
        build_log.write_text(
            "src/gpu/test.cu(12): warning C4101: 'unused': unreferenced local variable\n"
            "ptxas info    : Compiling entry function '_ZN4pbrt7kernels10SpillKernelEv' for 'sm_86'\n"
            "ptxas info    : Function properties for _ZN4pbrt7kernels10SpillKernelEv\n"
            "    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "ptxas info    : Used 255 registers, 384 bytes cmem[0]\n",
            encoding="utf-8",
        )
        rep_warn = preflight_pr.run_preflight(
            self.repo,
            build_log=build_log,
            skip_bd=True,
            include_pr_summary=True,
        )
        md_warn = rep_warn["pr_summary_markdown"]
        self.assertIn("| Build Warnings (`build.log`) | FAIL | 1 compiler warning(s) |", md_warn)
        self.assertIn("| CUDA `ptxas` / `cuobjdump` | FAIL | 1 kernels, max 255 regs, 1 spilling (`build_log`) |", md_warn)


class InstallGitHooksTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="momonga_hooks_test_")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        _init_temp_git_repo(self.repo, initial_branch="main")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_install_status_uninstall_lifecycle(self) -> None:
        hook_path = install_git_hooks.resolve_pre_commit_hook_path(self.repo)
        self.assertFalse(hook_path.exists())

        status0 = install_git_hooks.get_status(self.repo)
        self.assertFalse(status0["installed"])
        self.assertFalse(status0["hook_file_exists"])

        # --dry-run previews install without creating file
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = install_git_hooks.main(["--root", str(self.repo), "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        dry = json.loads(buf.getvalue())
        self.assertTrue(dry["ok"])
        self.assertEqual(dry["action"], "install")
        self.assertEqual(dry["change"], "create")
        self.assertTrue(dry["dry_run"])
        self.assertFalse(hook_path.exists())

        # --install writes LF-only hook file
        inst = install_git_hooks.install_hook(self.repo)
        self.assertEqual(inst["change"], "create")
        self.assertTrue(inst["installed"])
        self.assertTrue(hook_path.exists())
        raw_bytes = hook_path.read_bytes()
        self.assertNotIn(b"\r\n", raw_bytes)
        self.assertIn(install_git_hooks.BEGIN_MARKER.encode("utf-8"), raw_bytes)

        # --status reports installed
        status1 = install_git_hooks.get_status(self.repo)
        self.assertTrue(status1["installed"])
        self.assertFalse(status1["coexists_with_other_hooks"])

        # Re-running --install is idempotent
        inst2 = install_git_hooks.install_hook(self.repo)
        self.assertEqual(inst2["change"], "unchanged")
        self.assertFalse(inst2["changed"])

        # --uninstall --dry-run keeps hook file intact
        un_dry = install_git_hooks.uninstall_hook(self.repo, dry_run=True)
        self.assertEqual(un_dry["change"], "delete")
        self.assertTrue(hook_path.exists())

        # --uninstall removes hook file cleanly
        un = install_git_hooks.uninstall_hook(self.repo)
        self.assertEqual(un["change"], "delete")
        self.assertFalse(hook_path.exists())

        status2 = install_git_hooks.get_status(self.repo)
        self.assertFalse(status2["installed"])
        self.assertFalse(status2["hook_file_exists"])

    def test_preserves_existing_hook_content_on_install_and_uninstall(self) -> None:
        hook_path = install_git_hooks.resolve_pre_commit_hook_path(self.repo)
        hook_path.parent.mkdir(parents=True, exist_ok=True)
        existing_content = (
            "#!/usr/bin/env sh\n"
            "# --- BEGIN BEADS INTEGRATION v1.4.0 ---\n"
            "echo beads-hook-active\n"
            "# --- END BEADS INTEGRATION v1.4.0 ---\n"
        )
        hook_path.write_text(existing_content, encoding="utf-8", newline="\n")

        inst = install_git_hooks.install_hook(self.repo)
        self.assertEqual(inst["change"], "append")
        self.assertTrue(inst["coexists_with_other_hooks"])

        combined = hook_path.read_text(encoding="utf-8")
        self.assertIn("BEGIN BEADS INTEGRATION", combined)
        self.assertIn(install_git_hooks.BEGIN_MARKER, combined)

        st = install_git_hooks.get_status(self.repo)
        self.assertTrue(st["installed"])
        self.assertTrue(st["coexists_with_other_hooks"])

        un = install_git_hooks.uninstall_hook(self.repo)
        self.assertEqual(un["change"], "strip")
        self.assertTrue(hook_path.exists())
        remaining = hook_path.read_text(encoding="utf-8")
        self.assertIn("BEGIN BEADS INTEGRATION", remaining)
        self.assertNotIn(install_git_hooks.BEGIN_MARKER, remaining)

    def test_worktree_resolves_shared_hook_path(self) -> None:
        wt_dir = Path(self._tmp.name) / "wt_feature"
        add_proc = _git(self.repo, "worktree", "add", "-b", "feat/wt-hook", str(wt_dir))
        self.assertEqual(add_proc.returncode, 0, add_proc.stderr)
        try:
            primary_hook = install_git_hooks.resolve_pre_commit_hook_path(self.repo)
            wt_hook = install_git_hooks.resolve_pre_commit_hook_path(wt_dir)
            self.assertEqual(primary_hook, wt_hook)

            install_git_hooks.install_hook(wt_dir)
            self.assertTrue(install_git_hooks.get_status(self.repo)["installed"])
            self.assertTrue(install_git_hooks.get_status(wt_dir)["installed"])

            install_git_hooks.uninstall_hook(wt_dir)
            self.assertFalse(install_git_hooks.get_status(self.repo)["installed"])
        finally:
            _git(self.repo, "worktree", "remove", "--force", str(wt_dir))

    def test_installed_hook_enforces_main_scratch_and_gpu_lint_end_to_end(self) -> None:
        # Copy check_gpu_rules.py + _toolchain.py so the hook can lint staged C++/CUDA files
        scripts_dst = self.repo / "scripts"
        scripts_dst.mkdir()
        shutil.copy2(_SCRIPTS_DIR / "check_gpu_rules.py", scripts_dst / "check_gpu_rules.py")
        shutil.copy2(_SCRIPTS_DIR / "_toolchain.py", scripts_dst / "_toolchain.py")
        _git(self.repo, "add", "scripts")
        _git(self.repo, "commit", "-m", "chore: add gpu linter")

        install_git_hooks.install_hook(self.repo)
        hook_env = {"MOMONGA_PYTHON": sys.executable}

        # 1. Direct commit on main is blocked unless MOMONGA_ALLOW_MAIN_COMMIT=1
        (self.repo / "docs_note.txt").write_text("hello\n", encoding="utf-8")
        _git(self.repo, "add", "docs_note.txt")
        blocked_main = _git(self.repo, "commit", "-m", "should fail on main", env=hook_env)
        self.assertNotEqual(blocked_main.returncode, 0)
        self.assertIn("main", blocked_main.stderr)

        allowed_main = _git(
            self.repo,
            "commit",
            "-m",
            "override main",
            env={**hook_env, "MOMONGA_ALLOW_MAIN_COMMIT": "1"},
        )
        self.assertEqual(allowed_main.returncode, 0, allowed_main.stderr)

        # Switch to a feature branch for scratch & GPU lint checks
        _git(self.repo, "checkout", "-b", "feat/hook-e2e")

        # 2. Staged root scratch file (render.png / *.obj / *.exr) is blocked
        (self.repo / "render.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        _git(self.repo, "add", "-f", "render.png")
        blocked_scratch = _git(self.repo, "commit", "-m", "should fail scratch", env=hook_env)
        self.assertNotEqual(blocked_scratch.returncode, 0)
        self.assertIn("render.png", blocked_scratch.stderr)
        _git(self.repo, "reset", "HEAD", "render.png")
        (self.repo / "render.png").unlink()

        # 3. Staged src/*.cu with FP64 double violation is blocked by check_gpu_rules.py --file
        cu_path = self.repo / "src" / "gpu" / "sample_kernel.cu"
        cu_path.parent.mkdir(parents=True, exist_ok=True)
        cu_path.write_text(
            "namespace pbrt::kernels {\n"
            "__global__ void BadKernel(float* out) {\n"
            "    double bad = 1.5;\n"
            "    out[0] = static_cast<float>(bad);\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", "src/gpu/sample_kernel.cu")
        blocked_lint = _git(self.repo, "commit", "-m", "should fail gpu lint", env=hook_env)
        self.assertNotEqual(blocked_lint.returncode, 0)
        self.assertIn("GPU lint failed", blocked_lint.stderr)

        # Fix the CUDA file -> commit succeeds
        cu_path.write_text(
            "namespace pbrt::kernels {\n"
            "__global__ void GoodKernel(float* out) {\n"
            "    float good = 1.5f;\n"
            "    out[0] = good;\n"
            "}\n"
            "}\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", "src/gpu/sample_kernel.cu")
        passed_lint = _git(self.repo, "commit", "-m", "feat: clean kernel", env=hook_env)
        self.assertEqual(passed_lint.returncode, 0, passed_lint.stderr)


if __name__ == "__main__":
    unittest.main()
