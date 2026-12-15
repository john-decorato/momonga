#!/usr/bin/env python3
"""Cross-harness PostToolUse / post-edit hook: auto-format, GPU lint, and ast-grep check."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import _toolchain

TARGET_EXTS = {".h", ".hpp", ".cpp", ".cuh", ".cu"}
_PATCH_FILE_RE = re.compile(r"^\*\*\*\s+(?:Update|Add)\s+File:\s*(.+?)\s*$", re.MULTILINE)


def find_ast_grep() -> str | None:
    """Locate ast-grep executable on PATH, ~/.local/bin, ~/.cargo/bin, or WinGet."""
    hit = shutil.which("ast-grep")
    if hit:
        return hit
    exe_name = "ast-grep.exe" if os.name == "nt" else "ast-grep"
    for cand_dir in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        cand = cand_dir / exe_name
        if cand.is_file():
            return str(cand)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        link_cand = Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name
        if link_cand.is_file():
            return str(link_cand)
        pkgs_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkgs_dir.exists():
            for p in pkgs_dir.rglob(exe_name):
                return str(p)
    return None


def detect_harness(payload: dict[str, Any]) -> str:
    """Infer invoking agent harness from the stdin hook payload shape."""
    if any(k in payload for k in ("toolCall", "hookEventName", "workspacePaths")):
        return "antigravity"
    event_name = str(payload.get("hook_event_name") or "")
    if (
        "workspace_roots" in payload
        or "generation_id" in payload
        or event_name in ("afterFileEdit", "postToolUse")
        or ("tool_input" not in payload and any(k in payload for k in ("file_path", "path", "edits")))
    ):
        return "cursor"
    if any(k in payload for k in ("tool_input", "hook_event_name", "tool_name")):
        return "claude_codex"
    return "antigravity"


def _payload_base_dir(payload: dict[str, Any]) -> Path:
    cwd_val = payload.get("cwd")
    if isinstance(cwd_val, str) and cwd_val.strip():
        return Path(cwd_val.strip()).expanduser()
    for list_key in ("workspace_roots", "workspacePaths"):
        roots = payload.get(list_key)
        if isinstance(roots, list):
            for entry in roots:
                if isinstance(entry, str) and entry.strip():
                    return Path(entry.strip()).expanduser()
    return Path.cwd()


def _extract_raw_paths_from_mapping(mapping: dict[str, Any], out: list[str]) -> None:
    for key in ("Path", "path", "file_path", "TargetFile", "target_file"):
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            out.append(val.strip())

    files_val = mapping.get("files")
    if isinstance(files_val, list):
        for item in files_val:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                _extract_raw_paths_from_mapping(item, out)

    edits_val = mapping.get("edits")
    if isinstance(edits_val, list):
        for item in edits_val:
            if isinstance(item, dict):
                for key in ("file_path", "path", "Path", "target_file", "TargetFile"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        out.append(val.strip())

    for patch_key in ("input", "patch"):
        patch_val = mapping.get(patch_key)
        if isinstance(patch_val, str) and "*** " in patch_val:
            for match in _PATCH_FILE_RE.finditer(patch_val):
                rel = match.group(1).strip()
                if rel:
                    out.append(rel)


def extract_edited_files(payload: dict[str, Any]) -> list[Path]:
    """Extract deduplicated edited file paths from Antigravity, Claude, Codex, or Cursor payloads."""
    raw_paths: list[str] = []

    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        tc_args = tool_call.get("args")
        if isinstance(tc_args, dict):
            _extract_raw_paths_from_mapping(tc_args, raw_paths)

    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        _extract_raw_paths_from_mapping(tool_input, raw_paths)
    elif isinstance(tool_input, str) and "*** " in tool_input:
        for match in _PATCH_FILE_RE.finditer(tool_input):
            rel = match.group(1).strip()
            if rel:
                raw_paths.append(rel)

    _extract_raw_paths_from_mapping(payload, raw_paths)

    base_dir = _payload_base_dir(payload)
    resolved_files: list[Path] = []
    seen: set[str] = set()
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = base_dir / p
        try:
            norm = p.resolve()
        except OSError:
            norm = p
        key = str(norm).lower() if os.name == "nt" else str(norm)
        if key not in seen:
            seen.add(key)
            resolved_files.append(norm)
    return resolved_files


def find_repo_root(file_path: Path) -> Path:
    """Resolve nearest ancestor containing .git (directory or git worktree file)."""
    try:
        resolved = file_path.resolve()
    except OSError:
        resolved = file_path
    start = resolved if resolved.is_dir() else resolved.parent
    for cand in (start, *start.parents):
        if (cand / ".git").exists():
            return cand
    return _SCRIPTS_DIR.parent


def is_checked_source_file(file_path: Path, repo_root: Path) -> bool:
    """Return True if file_path is an existing C++/CUDA file under src/ or tests/."""
    if file_path.suffix.lower() not in TARGET_EXTS or not file_path.is_file():
        return False
    try:
        rel = file_path.resolve().relative_to(repo_root.resolve())
        return bool(rel.parts) and rel.parts[0].lower() in {"src", "tests"}
    except ValueError:
        parts_lower = {p.lower() for p in file_path.parts}
        return "src" in parts_lower or "tests" in parts_lower


def format_hook_output(harness: str, messages: list[str]) -> dict[str, Any]:
    """Build harness-appropriate JSON output payload for stdout."""
    if not messages:
        return {}
    combined = "\n".join(messages)
    if harness == "claude_codex":
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": combined,
            }
        }
    if harness == "cursor":
        return {
            "additional_context": combined,
            "systemMessage": combined,
        }
    return {"overwriteResult": combined}


def check_edited_file(file_path: Path, repo_root: Path) -> list[str]:
    """Run clang-format, check_gpu_rules.py, and ast-grep on a single C++/CUDA file."""
    messages: list[str] = []

    clang_format = _toolchain.find_clang_format()
    if clang_format:
        cf = subprocess.run(
            [clang_format, "-i", str(file_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if cf.returncode != 0:
            messages.append(f"clang-format failed on {file_path}: {cf.stderr.strip()}")

    gpu_lint_script = repo_root / "scripts" / "check_gpu_rules.py"
    if not gpu_lint_script.is_file():
        gpu_lint_script = _SCRIPTS_DIR / "check_gpu_rules.py"
    if gpu_lint_script.is_file():
        gl = subprocess.run(
            [sys.executable, str(gpu_lint_script), "--file", str(file_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if gl.returncode != 0:
            diag = (gl.stderr or gl.stdout).strip()
            messages.append(f"[GPU LINT VIOLATION]\n{diag}")

    ast_grep = find_ast_grep()
    if ast_grep and (repo_root / "sgconfig.yml").is_file():
        try:
            target_arg = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            target_arg = str(file_path)
        ag = subprocess.run(
            [ast_grep, "scan", "--report-style", "short", "--color", "never", target_arg],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if ag.returncode != 0:
            diag = ag.stdout.strip() or ag.stderr.strip()
            if diag:
                messages.append(f"[AST-GREP VIOLATION]\n{diag}")

    return messages


def process_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Process a parsed hook payload and return the JSON response dict."""
    harness = detect_harness(payload)
    files = extract_edited_files(payload)
    if not files:
        return {}

    messages: list[str] = []
    for file_path in files:
        repo_root = find_repo_root(file_path)
        if not is_checked_source_file(file_path, repo_root):
            continue
        messages.extend(check_edited_file(file_path, repo_root))

    return format_hook_output(harness, messages)


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return 0

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return 0

    if not isinstance(payload, dict):
        print("{}")
        return 0

    out = process_payload(payload)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
