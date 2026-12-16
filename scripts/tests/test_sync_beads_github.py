#!/usr/bin/env python3
"""Unit tests for scripts/sync_beads_github.py and scripts/beads_sync.ps1."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sync_beads_github as sbg


def _bead(
    bid: str,
    *,
    status: str = "open",
    title: str = "Title",
    updated_at: str = "2026-12-15T01:00:00Z",
    gh_num: int | None = None,
) -> dict[str, object]:
    item: dict[str, object] = {
        "id": bid,
        "status": status,
        "title": title,
        "updated_at": updated_at,
    }
    if gh_num is not None:
        item["external_ref"] = f"https://github.com/john-decorato/momonga/issues/{gh_num}"
    return item


def _gh(
    num: int,
    *,
    state: str = "OPEN",
    title: str = "Title",
    updated_at: str = "2026-12-15T01:00:00Z",
    closed_at: str | None = None,
) -> dict[str, object]:
    return {
        "number": num,
        "state": state,
        "title": title,
        "updatedAt": updated_at,
        "closedAt": closed_at,
        "url": f"https://github.com/john-decorato/momonga/issues/{num}",
    }


class ComputeSyncPlanTests(unittest.TestCase):
    def test_in_sync_closed_with_newer_github_merge_timestamp_is_noop(self) -> None:
        beads = [
            _bead("momonga-a", status="closed", updated_at="2026-12-15T03:00:00Z", gh_num=10),
            _bead("momonga-b", status="open", updated_at="2026-12-15T01:00:00Z", gh_num=11),
        ]
        gh_issues = [
            _gh(10, state="CLOSED", updated_at="2026-12-15T04:00:00Z", closed_at="2026-12-15T04:00:00Z"),
            _gh(11, state="OPEN", updated_at="2026-12-15T02:00:00Z"),
        ]
        plan = sbg.compute_sync_plan(beads, gh_issues)
        self.assertFalse(plan.has_changes)
        self.assertEqual(plan.push_ids, ())
        self.assertEqual(plan.close_local, ())
        self.assertEqual(plan.pull_gh_numbers, ())

    def test_unlinked_bead_and_closed_bead_with_open_github_issue_push(self) -> None:
        beads = [
            _bead("momonga-ws3.5", status="closed", title="Wave A.5", gh_num=3),
            _bead("momonga-3pn", status="open", title="New bug", gh_num=None),
        ]
        gh_issues = [
            _gh(3, state="OPEN", title="Wave A.5"),
        ]
        plan = sbg.compute_sync_plan(beads, gh_issues)
        self.assertEqual(plan.push_ids, ("momonga-ws3.5", "momonga-3pn"))
        self.assertEqual(plan.close_local, ())
        self.assertEqual(plan.pull_gh_numbers, ())

    def test_open_bead_closed_on_github_closes_locally_unless_reopened_locally(self) -> None:
        beads = [
            _bead("momonga-auto", status="open", updated_at="2026-12-15T01:00:00Z", gh_num=20),
            _bead("momonga-reopen", status="open", updated_at="2026-12-16T05:00:00Z", gh_num=21),
        ]
        gh_issues = [
            _gh(20, state="CLOSED", updated_at="2026-12-15T03:00:00Z", closed_at="2026-12-15T03:00:00Z"),
            _gh(21, state="CLOSED", updated_at="2026-12-15T03:00:00Z", closed_at="2026-12-15T03:00:00Z"),
        ]
        plan = sbg.compute_sync_plan(beads, gh_issues)
        self.assertEqual(plan.close_local, (("momonga-auto", 20),))
        self.assertEqual(plan.push_ids, ("momonga-reopen",))
        self.assertEqual(plan.pull_gh_numbers, ())

    def test_local_title_edit_newer_than_github_pushes(self) -> None:
        beads = [
            _bead("momonga-t", status="open", title="Renamed", updated_at="2026-12-16T10:00:00Z", gh_num=30),
        ]
        gh_issues = [
            _gh(30, state="OPEN", title="Old name", updated_at="2026-12-15T10:00:00Z"),
        ]
        plan = sbg.compute_sync_plan(beads, gh_issues)
        self.assertEqual(plan.push_ids, ("momonga-t",))

    def test_unreferenced_open_github_issue_pulls_but_closed_is_ignored(self) -> None:
        beads = [_bead("momonga-1", status="open", gh_num=1)]
        gh_issues = [
            _gh(1, state="OPEN"),
            _gh(50, state="OPEN", title="Filed on web"),
            _gh(51, state="CLOSED", title="Old closed web issue"),
        ]
        plan = sbg.compute_sync_plan(beads, gh_issues)
        self.assertEqual(plan.push_ids, ())
        self.assertEqual(plan.close_local, ())
        self.assertEqual(plan.pull_gh_numbers, (50,))


class SyncExecutionTests(unittest.TestCase):
    def test_missing_beads_dir_skips_cleanly_unless_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(sbg, "resolve_primary_repo_root", return_value=root):
                self.assertEqual(sbg.sync_beads_github(root, strict=False), 0)
                self.assertEqual(sbg.sync_beads_github(root, strict=True), 1)

    def test_sync_executes_minimal_commands_and_dolt_pull_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".beads").mkdir()
            calls: list[list[str]] = []

            def fake_run(cmd: list[str], cwd: Path, timeout_s: float = 60.0) -> subprocess.CompletedProcess[str]:
                self.assertEqual(cwd, root)
                calls.append(cmd)
                if cmd[:2] == ["bd", "list"]:
                    payload = [
                        _bead("momonga-new", status="open", title="New bug"),
                        _bead("momonga-ghclosed", status="open", updated_at="2026-12-15T01:00:00Z", gh_num=40),
                    ]
                    return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
                if cmd[:3] == ["gh", "issue", "list"]:
                    payload = [
                        _gh(40, state="CLOSED", updated_at="2026-12-15T02:00:00Z", closed_at="2026-12-15T02:00:00Z"),
                        _gh(41, state="OPEN", title="Web issue"),
                    ]
                    return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (
                mock.patch.object(sbg, "resolve_primary_repo_root", return_value=root),
                mock.patch.object(sbg.shutil, "which", return_value="/usr/bin/tool"),
                mock.patch.object(sbg, "run_cmd", side_effect=fake_run),
            ):
                rc = sbg.sync_beads_github(root, strict=True)

            self.assertEqual(rc, 0)
            self.assertEqual(calls[0], ["bd", "dolt", "pull"])
            self.assertIn(["bd", "close", "momonga-ghclosed", "--reason", "Closed on GitHub (#40)"], calls)
            self.assertIn(["bd", "github", "push", "momonga-new"], calls)
            self.assertIn(["bd", "github", "pull", "41"], calls)
            self.assertEqual(calls[-1], ["bd", "dolt", "push"])

    def test_offline_gh_failure_is_nonfatal_unless_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".beads").mkdir()

            def fake_run(cmd: list[str], cwd: Path, timeout_s: float = 60.0) -> subprocess.CompletedProcess[str]:
                if cmd[:2] == ["bd", "list"]:
                    return subprocess.CompletedProcess(cmd, 0, "[]", "")
                if cmd[:3] == ["gh", "issue", "list"]:
                    return subprocess.CompletedProcess(cmd, 1, "", "error connecting to api.github.com")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (
                mock.patch.object(sbg, "resolve_primary_repo_root", return_value=root),
                mock.patch.object(sbg.shutil, "which", return_value="/usr/bin/tool"),
                mock.patch.object(sbg, "run_cmd", side_effect=fake_run),
            ):
                self.assertEqual(sbg.sync_beads_github(root, skip_dolt=True, strict=False), 0)
                self.assertEqual(sbg.sync_beads_github(root, skip_dolt=True, strict=True), 1)

    def test_beads_sync_ps1_ast_syntax_and_params(self) -> None:
        ps_exe = shutil.which("powershell") or shutil.which("pwsh")
        if ps_exe is None:
            self.skipTest("PowerShell not installed on this host")

        script_path = REPO_ROOT / "scripts" / "beads_sync.ps1"
        self.assertTrue(script_path.is_file())
        ps_cmd = (
            "$tokens = $null; $errors = $null; "
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script_path}', "
            "[ref]$tokens, [ref]$errors); "
            "$params = @($ast.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath }); "
            "$errs = @($errors | ForEach-Object { $_.Message }); "
            "@{ errors = $errs; params = $params } | ConvertTo-Json -Compress"
        )
        proc = subprocess.run([ps_exe, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"PowerShell failed: {proc.stderr}")
        parsed = json.loads(proc.stdout.strip())
        self.assertEqual(parsed.get("errors") or [], [])
        params = parsed.get("params") or []
        for expected in ("WorktreeRoot", "DryRun", "Strict", "SkipDolt"):
            self.assertIn(expected, params)


if __name__ == "__main__":
    unittest.main()
