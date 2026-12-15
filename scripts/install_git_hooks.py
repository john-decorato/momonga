#!/usr/bin/env python3
"""Opt-in worktree-aware installer for the Momonga lightweight pre-commit git hook."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

BEGIN_MARKER = "# --- BEGIN MOMONGA PRE-COMMIT HOOK ---"
END_MARKER = "# --- END MOMONGA PRE-COMMIT HOOK ---"

_MANAGED_HOOK_BODY = f"""{BEGIN_MARKER}
# Managed by scripts/install_git_hooks.py. Remove via: python scripts/install_git_hooks.py --uninstall
if [ "${{MOMONGA_ALLOW_MAIN_COMMIT:-0}}" != "1" ]; then
  _momonga_branch="$(git symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
  if [ "$_momonga_branch" = "main" ]; then
    echo "ERROR [momonga pre-commit]: Direct commits to 'main' are blocked." >&2
    echo "Create a feature/bead branch, or override with MOMONGA_ALLOW_MAIN_COMMIT=1." >&2
    exit 1
  fi
fi

_momonga_root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
_momonga_staged="$(git -c core.quotepath=false diff --cached --name-only --diff-filter=ACMR)"

if [ -n "$_momonga_staged" ]; then
  _momonga_python=""
  if [ -n "${{MOMONGA_PYTHON:-}}" ] && [ -x "${{MOMONGA_PYTHON}}" ]; then
    _momonga_python="$MOMONGA_PYTHON"
  elif [ -n "${{LOCALAPPDATA:-}}" ] && [ -x "$LOCALAPPDATA/Python/bin/python.exe" ]; then
    _momonga_python="$LOCALAPPDATA/Python/bin/python.exe"
  else
    for _momonga_cand in python3 python; do
      _momonga_resolved="$(command -v "$_momonga_cand" 2>/dev/null || true)"
      case "$_momonga_resolved" in
        ""|*WindowsApps*) ;;
        *) _momonga_python="$_momonga_resolved"; break ;;
      esac
    done
  fi

  printf '%s\\n' "$_momonga_staged" | {{
    _momonga_fail=0
    while IFS= read -r _momonga_file; do
      [ -z "$_momonga_file" ] && continue

      case "$_momonga_file" in
        */*) ;;
        *.[oO][bB][jJ]|*.[eE][xX][rR]|*.[pP][nN][gG]|*.[hH][dD][rR]|*.[pP][pP][mM]|*.[pP][fF][mM]|*.bvhcache|*.nsys-rep|*.ncu-rep|*.sqlite|imgui.ini)
          echo "ERROR [momonga pre-commit]: Refusing to stage root scratch file '$_momonga_file'." >&2
          _momonga_fail=1
          ;;
      esac

      case "$_momonga_file" in
        src/*.cu|src/*.cuh|src/*.cpp|src/*.hpp|src/*.h|tests/*.cu|tests/*.cuh|tests/*.cpp|tests/*.hpp|tests/*.h)
          if [ -f "$_momonga_root/$_momonga_file" ] && [ -f "$_momonga_root/scripts/check_gpu_rules.py" ]; then
            if [ -n "$_momonga_python" ]; then
              if ! "$_momonga_python" "$_momonga_root/scripts/check_gpu_rules.py" --file "$_momonga_root/$_momonga_file"; then
                _momonga_fail=1
              fi
            else
              echo "WARN [momonga pre-commit]: Python not found; skipping check_gpu_rules.py on '$_momonga_file'." >&2
            fi
          fi
          ;;
      esac
    done
    exit "$_momonga_fail"
  }} || exit 1
fi
{END_MARKER}
"""


def render_managed_block() -> str:
    """Return the LF-normalized managed Momonga pre-commit hook section."""
    return _MANAGED_HOOK_BODY


def resolve_pre_commit_hook_path(root: Path) -> Path:
    """Resolve hooks/pre-commit via git rev-parse --git-path (handles worktrees and core.hooksPath)."""
    resolved_root = root.resolve()
    proc = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks/pre-commit"],
        cwd=str(resolved_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        detail = (proc.stderr or proc.stdout).strip() or "not a git repository"
        raise RuntimeError(f"git rev-parse --git-path hooks/pre-commit failed: {detail}")
    raw = proc.stdout.strip()
    hook_path = Path(raw)
    if not hook_path.is_absolute():
        hook_path = resolved_root / hook_path
    return hook_path.resolve()


def _find_marker_span(text: str) -> tuple[int, int] | None:
    start = text.find(BEGIN_MARKER)
    if start < 0:
        return None
    end = text.find(END_MARKER, start)
    if end < 0:
        return None
    end_after = end + len(END_MARKER)
    while end_after < len(text) and text[end_after] in ("\r", "\n"):
        end_after += 1
    return start, end_after


def has_managed_block(text: str) -> bool:
    return _find_marker_span(text) is not None


def _has_other_hook_content(text: str) -> bool:
    span = _find_marker_span(text)
    remainder = (text[: span[0]] + text[span[1] :]) if span is not None else text
    for line in remainder.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#!"):
            continue
        return True
    return False


def upsert_managed_block(existing: str | None, block: str | None = None) -> tuple[str, str]:
    """Insert or update the managed Momonga block, preserving existing hook sections."""
    managed = (block if block is not None else render_managed_block()).replace("\r\n", "\n")
    if existing is None:
        return "#!/usr/bin/env sh\n" + managed, "create"

    norm = existing.replace("\r\n", "\n")
    span = _find_marker_span(norm)
    if span is not None:
        updated = norm[: span[0]] + managed + norm[span[1] :]
        return updated, ("unchanged" if updated == norm else "update")

    if not norm.strip():
        return "#!/usr/bin/env sh\n" + managed, "create"

    sep = "" if norm.endswith("\n") else "\n"
    if not norm.endswith("\n\n"):
        sep += "\n"
    return norm + sep + managed, "append"


def remove_managed_block(existing: str | None) -> tuple[str | None, str]:
    """Remove the managed Momonga block; return (None, 'delete') if nothing else remains."""
    if existing is None:
        return None, "not_installed"
    norm = existing.replace("\r\n", "\n")
    span = _find_marker_span(norm)
    if span is None:
        return norm, "not_installed"

    before = norm[: span[0]].rstrip("\n")
    after = norm[span[1] :].lstrip("\n")
    if before and after:
        remainder = before + "\n\n" + after
    elif before:
        remainder = before + "\n"
    elif after:
        remainder = after
    else:
        remainder = ""

    meaningful = [
        ln.strip()
        for ln in remainder.splitlines()
        if ln.strip() and not ln.strip().startswith("#!")
    ]
    if not meaningful:
        return None, "delete"
    return remainder, "strip"


def _write_hook_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    try:
        current_mode = path.stat().st_mode
        path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def get_status(root: Path) -> dict[str, Any]:
    hook_path = resolve_pre_commit_hook_path(root)
    exists = hook_path.exists()
    content = hook_path.read_text(encoding="utf-8", errors="replace") if exists else None
    installed = bool(content is not None and has_managed_block(content))
    coexists = bool(content is not None and _has_other_hook_content(content))
    return {
        "action": "status",
        "hook_path": str(hook_path),
        "hook_file_exists": exists,
        "installed": installed,
        "coexists_with_other_hooks": coexists,
        "dry_run": False,
        "changed": False,
    }


def install_hook(root: Path, dry_run: bool = False) -> dict[str, Any]:
    hook_path = resolve_pre_commit_hook_path(root)
    existing = (
        hook_path.read_text(encoding="utf-8", errors="replace") if hook_path.exists() else None
    )
    new_content, change_kind = upsert_managed_block(existing)
    coexists = bool(existing is not None and _has_other_hook_content(existing))
    changed = change_kind != "unchanged"
    if changed and not dry_run:
        _write_hook_file(hook_path, new_content)
    return {
        "action": "install",
        "hook_path": str(hook_path),
        "change": change_kind,
        "installed": True if not dry_run else bool(existing and has_managed_block(existing)),
        "would_install": True,
        "coexists_with_other_hooks": coexists,
        "dry_run": dry_run,
        "changed": changed,
    }


def uninstall_hook(root: Path, dry_run: bool = False) -> dict[str, Any]:
    hook_path = resolve_pre_commit_hook_path(root)
    existing = (
        hook_path.read_text(encoding="utf-8", errors="replace") if hook_path.exists() else None
    )
    new_content, change_kind = remove_managed_block(existing)
    changed = change_kind in {"delete", "strip"}
    if changed and not dry_run:
        if new_content is None:
            hook_path.unlink(missing_ok=True)
        else:
            _write_hook_file(hook_path, new_content)
    return {
        "action": "uninstall",
        "hook_path": str(hook_path),
        "change": change_kind,
        "installed": False if not dry_run else bool(existing and has_managed_block(existing)),
        "would_remove": changed,
        "coexists_with_other_hooks": change_kind == "strip",
        "dry_run": dry_run,
        "changed": changed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in worktree-aware Momonga pre-commit git hook installer."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Git repository/worktree root.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--install", action="store_true", help="Install or update the pre-commit hook.")
    mode_group.add_argument("--uninstall", action="store_true", help="Remove the Momonga pre-commit hook section.")
    mode_group.add_argument("--status", action="store_true", help="Show current hook installation status.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview install/uninstall without modifying files (defaults to install preview if no action given).",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    try:
        if args.uninstall:
            result = uninstall_hook(args.root, dry_run=args.dry_run)
        elif args.install or (args.dry_run and not args.status):
            result = install_hook(args.root, dry_run=args.dry_run)
        else:
            result = get_status(args.root)
    except RuntimeError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, **result}, indent=2))
    else:
        action = result["action"]
        prefix = "[DRY-RUN] " if result.get("dry_run") else ""
        if action == "status":
            state = "installed" if result["installed"] else "not installed"
            extra = " (coexists with other hooks)" if result["coexists_with_other_hooks"] else ""
            print(f"pre-commit hook: {state}{extra} -> {result['hook_path']}")
        elif action == "install":
            print(f"{prefix}pre-commit hook ({result['change']}): {result['hook_path']}")
            if result.get("coexists_with_other_hooks"):
                print("  Preserved existing hook content alongside Momonga managed block.")
        elif action == "uninstall":
            print(f"{prefix}pre-commit hook ({result['change']}): {result['hook_path']}")
            if result.get("coexists_with_other_hooks"):
                print("  Removed Momonga managed block while preserving existing hook content.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
