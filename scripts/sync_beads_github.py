#!/usr/bin/env python3
"""Minimal, idempotent Beads <-> GitHub Issues sync for T3 Code thread settle.

Designed to run automatically via T3 Code's ``runOnSettle`` hook (both from
linked git worktrees and from the primary checkout) or manually:

1. Resolves the primary git checkout root (where ``.beads/`` lives) so linked
   worktrees never hold locks inside a directory being torn down.
2. Pulls remote Dolt commits (``bd dolt pull``) before comparing state.
3. Compares local Beads against GitHub Issues and reconciles only genuine drift:
   - Local beads with no GitHub ``external_ref`` -> ``bd github push``
   - Closed local beads whose GitHub issue is still ``OPEN`` -> ``bd github push``
   - Open local beads whose GitHub issue is ``CLOSED``:
     - If GitHub closed at/after local ``updated_at`` -> ``bd close`` locally
     - If local ``updated_at`` is strictly newer (reopened locally) -> ``bd github push``
   - Linked beads whose title changed locally after GitHub ``updatedAt`` -> ``bd github push``
   - ``OPEN`` GitHub issues with no referencing bead -> ``bd github pull``
4. Pushes Dolt commits (``bd dolt push``) so local bead changes and new
   ``external_ref`` links persist to ``refs/dolt/data``.

Network/tooling absences degrade to warnings (exit 0) unless ``--strict`` is set
so thread settlement is never blocked while offline.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_GH_ISSUE_URL_RE = re.compile(r"/issues/(\d+)(?:[/?#].*)?$")


@dataclasses.dataclass(frozen=True)
class SyncPlan:
    push_ids: tuple[str, ...]
    close_local: tuple[tuple[str, int], ...]
    pull_gh_numbers: tuple[int, ...]

    @property
    def has_changes(self) -> bool:
        return bool(self.push_ids or self.close_local or self.pull_gh_numbers)


def parse_iso_timestamp(value: str | None) -> dt.datetime | None:
    """Parse an ISO-8601 UTC timestamp string into an aware datetime."""
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def extract_github_issue_number(external_ref: str | None) -> int | None:
    """Extract the GitHub issue number from a bead's external_ref URL."""
    if not external_ref:
        return None
    match = _GH_ISSUE_URL_RE.search(external_ref.strip())
    if not match:
        return None
    return int(match.group(1))


def run_cmd(
    cmd: list[str],
    cwd: Path,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with UTF-8 output capture without raising on non-zero exit."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


def resolve_primary_repo_root(start_dir: Path) -> Path:
    """Return the primary git checkout root (works from linked worktrees too)."""
    resolved = start_dir.resolve()
    try:
        wt = run_cmd(["git", "worktree", "list", "--porcelain"], cwd=resolved, timeout_s=15.0)
    except (OSError, subprocess.TimeoutExpired):
        return resolved
    if wt.returncode == 0:
        for line in wt.stdout.splitlines():
            if line.startswith("worktree "):
                candidate = Path(line[len("worktree ") :].strip())
                if candidate.exists():
                    return candidate.resolve()
    try:
        top = run_cmd(["git", "rev-parse", "--show-toplevel"], cwd=resolved, timeout_s=15.0)
    except (OSError, subprocess.TimeoutExpired):
        return resolved
    if top.returncode == 0 and top.stdout.strip():
        return Path(top.stdout.strip()).resolve()
    return resolved


def _classify_linked_bead(
    bead: dict[str, Any],
    gh_issue: dict[str, Any],
) -> tuple[bool, bool]:
    """Return (should_push_to_gh, should_close_locally) for a linked bead."""
    bead_closed = bead.get("status") == "closed"
    gh_closed = str(gh_issue.get("state") or "").upper() == "CLOSED"

    if bead_closed and not gh_closed:
        return (True, False)

    bead_updated = parse_iso_timestamp(bead.get("updated_at"))
    gh_updated = parse_iso_timestamp(gh_issue.get("updatedAt"))
    gh_closed_at = parse_iso_timestamp(gh_issue.get("closedAt")) or gh_updated

    if not bead_closed and gh_closed:
        if bead_updated is not None and gh_closed_at is not None and bead_updated > gh_closed_at:
            return (True, False)
        return (False, True)

    bead_title = str(bead.get("title") or "").strip()
    gh_title = str(gh_issue.get("title") or "").strip()
    if bead_title and bead_title != gh_title:
        if bead_updated is not None and (gh_updated is None or bead_updated > gh_updated):
            return (True, False)

    return (False, False)


def compute_sync_plan(
    beads: list[dict[str, Any]],
    gh_issues: list[dict[str, Any]],
) -> SyncPlan:
    """Compute the minimal set of push/close/pull actions to reconcile state."""
    gh_by_num: dict[int, dict[str, Any]] = {}
    for issue in gh_issues:
        num = issue.get("number")
        if isinstance(num, int):
            gh_by_num[num] = issue

    push_ids: list[str] = []
    close_local: list[tuple[str, int]] = []
    linked_gh_nums: set[int] = set()

    for bead in beads:
        bead_id = str(bead.get("id") or "").strip()
        if not bead_id:
            continue
        gh_num = extract_github_issue_number(bead.get("external_ref"))
        if gh_num is None:
            push_ids.append(bead_id)
            continue
        linked_gh_nums.add(gh_num)
        gh_issue = gh_by_num.get(gh_num)
        if gh_issue is None:
            push_ids.append(bead_id)
            continue
        should_push, should_close_local = _classify_linked_bead(bead, gh_issue)
        if should_push:
            push_ids.append(bead_id)
        elif should_close_local:
            close_local.append((bead_id, gh_num))

    pull_gh_numbers = sorted(
        num
        for num, issue in gh_by_num.items()
        if num not in linked_gh_nums and str(issue.get("state") or "").upper() == "OPEN"
    )
    return SyncPlan(
        push_ids=tuple(push_ids),
        close_local=tuple(close_local),
        pull_gh_numbers=tuple(pull_gh_numbers),
    )


def _format_cmd_error(proc: subprocess.CompletedProcess[str]) -> str:
    detail = (proc.stderr or proc.stdout or "").strip()
    if not detail:
        return f"exit={proc.returncode}"
    first_line = detail.splitlines()[0].strip()
    return f"exit={proc.returncode}: {first_line}"


def _load_beads_and_github(
    root: Path,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bd_proc = run_cmd(["bd", "list", "--all", "--limit", "0", "--json"], cwd=root, timeout_s=timeout_s)
    if bd_proc.returncode != 0:
        raise RuntimeError(f"bd list failed ({_format_cmd_error(bd_proc)})")
    beads = json.loads(bd_proc.stdout)
    if not isinstance(beads, list):
        raise RuntimeError("bd list returned unexpected JSON payload")

    gh_proc = run_cmd(
        [
            "gh",
            "issue",
            "list",
            "--state",
            "all",
            "--limit",
            "1000",
            "--json",
            "number,title,state,updatedAt,closedAt,url",
        ],
        cwd=root,
        timeout_s=timeout_s,
    )
    if gh_proc.returncode != 0:
        raise RuntimeError(f"gh issue list failed ({_format_cmd_error(gh_proc)})")
    gh_issues = json.loads(gh_proc.stdout)
    if not isinstance(gh_issues, list):
        raise RuntimeError("gh issue list returned unexpected JSON payload")
    return (beads, gh_issues)


def _apply_sync_plan(
    root: Path,
    plan: SyncPlan,
    *,
    dry_run: bool,
    timeout_s: float,
) -> tuple[list[str], list[str]]:
    """Apply plan actions; return (applied_summaries, error_messages)."""
    actions: list[str] = []
    errors: list[str] = []

    for bead_id, gh_num in plan.close_local:
        label = f"close-local {bead_id} (GH #{gh_num})"
        if dry_run:
            actions.append(f"[dry-run] {label}")
            continue
        proc = run_cmd(
            ["bd", "close", bead_id, "--reason", f"Closed on GitHub (#{gh_num})"],
            cwd=root,
            timeout_s=timeout_s,
        )
        if proc.returncode == 0:
            actions.append(label)
        else:
            errors.append(f"{label} failed ({_format_cmd_error(proc)})")

    if plan.push_ids:
        label = f"github-push {len(plan.push_ids)} ({', '.join(plan.push_ids)})"
        if dry_run:
            actions.append(f"[dry-run] {label}")
        else:
            proc = run_cmd(["bd", "github", "push", *plan.push_ids], cwd=root, timeout_s=timeout_s)
            if proc.returncode == 0:
                actions.append(label)
            else:
                errors.append(f"{label} failed ({_format_cmd_error(proc)})")

    if plan.pull_gh_numbers:
        refs = [str(n) for n in plan.pull_gh_numbers]
        label = f"github-pull {len(refs)} (#{', #'.join(refs)})"
        if dry_run:
            actions.append(f"[dry-run] {label}")
        else:
            proc = run_cmd(["bd", "github", "pull", *refs], cwd=root, timeout_s=timeout_s)
            if proc.returncode == 0:
                actions.append(label)
            else:
                errors.append(f"{label} failed ({_format_cmd_error(proc)})")

    return (actions, errors)


def _run_dolt_step(root: Path, verb: str, timeout_s: float) -> str | None:
    try:
        proc = run_cmd(["bd", "dolt", verb], cwd=root, timeout_s=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"bd dolt {verb} failed ({exc})"
    if proc.returncode != 0:
        return f"bd dolt {verb} failed ({_format_cmd_error(proc)})"
    return None


def sync_beads_github(
    start_dir: Path,
    *,
    dry_run: bool = False,
    strict: bool = False,
    skip_dolt: bool = False,
    timeout_s: float = 60.0,
) -> int:
    """Reconcile Beads with GitHub Issues and Dolt remote; return process exit code."""
    root = resolve_primary_repo_root(start_dir)
    if not (root / ".beads").is_dir():
        print(f"[beads-sync] skipped: no .beads directory in {root}")
        return 1 if strict else 0

    for tool in ("bd", "gh"):
        if shutil.which(tool) is None:
            print(f"[beads-sync] skipped: '{tool}' executable not found on PATH")
            return 1 if strict else 0

    warnings: list[str] = []
    if not dry_run and not skip_dolt:
        err = _run_dolt_step(root, "pull", timeout_s=timeout_s)
        if err:
            warnings.append(err)

    try:
        beads, gh_issues = _load_beads_and_github(root, timeout_s=timeout_s)
    except (OSError, subprocess.TimeoutExpired, RuntimeError, json.JSONDecodeError) as exc:
        print(f"[beads-sync] warning: {exc}")
        return 1 if strict else 0

    plan = compute_sync_plan(beads, gh_issues)
    actions, action_errors = _apply_sync_plan(root, plan, dry_run=dry_run, timeout_s=timeout_s)
    warnings.extend(action_errors)

    dolt_pushed = False
    if not dry_run and not skip_dolt:
        err = _run_dolt_step(root, "push", timeout_s=timeout_s)
        if err:
            warnings.append(err)
        else:
            dolt_pushed = True

    summary_parts: list[str] = []
    if actions:
        summary_parts.extend(actions)
    else:
        summary_parts.append(f"up to date ({len(beads)} beads <-> {len(gh_issues)} GitHub issues)")
    if dolt_pushed:
        summary_parts.append("dolt pushed")
    print(f"[beads-sync] {'; '.join(summary_parts)}")

    for msg in warnings:
        print(f"[beads-sync] warning: {msg}")
    return 1 if (strict and warnings) else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconcile Beads <-> GitHub Issues and Dolt remote (T3 settle hook)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository or worktree directory (defaults to current working directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned GitHub/Beads sync actions without mutating state.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero on missing tools, offline errors, or sync warnings.",
    )
    parser.add_argument(
        "--skip-dolt",
        action="store_true",
        help="Skip bd dolt pull/push steps (GitHub reconciliation only).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-command timeout in seconds (default: 60).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return sync_beads_github(
        args.root,
        dry_run=args.dry_run,
        strict=args.strict,
        skip_dolt=args.skip_dolt,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    sys.exit(main())
