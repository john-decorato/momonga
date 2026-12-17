#!/usr/bin/env python3
"""Shared path configuration resolver for Momonga Python tooling.

Precedence (highest to lowest):
  1. Environment variables: MOMONGA_ASSETS_DIR, MOMONGA_CACHE_DIR, MOMONGA_VERIFY_DIR
  2. Repo-local config: <repo-or-common-root>/.momonga.paths.json (gitignored)
  3. User-level config: %LOCALAPPDATA%/Momonga/paths.json (Windows) or
     $XDG_CONFIG_HOME/momonga/paths.json / ~/.config/momonga/paths.json
  4. Built-in defaults: <root>/assets/scenes, <root>/build/cache, <root>/build/verify-runs
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONFIG_FILENAME = ".momonga.paths.json"


@dataclass(frozen=True)
class ResolvedPaths:
    assets_dir: Path
    cache_dir: Path
    verify_dir: Path
    repo_config_path: Path | None
    user_config_path: Path | None


def _default_user_config_path() -> Path | None:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "Momonga" / "paths.json"
        return None
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / "momonga" / "paths.json"
    home = os.environ.get("HOME", "").strip()
    if home:
        return Path(home) / ".config" / "momonga" / "paths.json"
    return None


def _git_common_root(root: Path) -> Path | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    if not raw:
        return None
    common_git = Path(raw)
    if not common_git.is_absolute():
        common_git = (root / common_git).resolve()
    return common_git.parent


def _read_json_config(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("assets_dir", "cache_dir", "verify_dir"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


def find_repo_config_path(root: Path) -> Path | None:
    direct = root / CONFIG_FILENAME
    if direct.is_file():
        return direct
    common_root = _git_common_root(root)
    if common_root is not None:
        shared = common_root / CONFIG_FILENAME
        if shared.is_file():
            return shared
    return None


def resolve_paths(root: Path, *, read_env: bool = True) -> ResolvedPaths:
    root = root.resolve()
    user_cfg_path = _default_user_config_path()
    repo_cfg_path = find_repo_config_path(root)

    merged: dict[str, str] = {}
    merged.update(_read_json_config(user_cfg_path))
    merged.update(_read_json_config(repo_cfg_path))

    if read_env:
        env_map = {
            "assets_dir": os.environ.get("MOMONGA_ASSETS_DIR", "").strip(),
            "cache_dir": os.environ.get("MOMONGA_CACHE_DIR", "").strip(),
            "verify_dir": os.environ.get("MOMONGA_VERIFY_DIR", "").strip(),
        }
        for k, v in env_map.items():
            if v:
                merged[k] = v

    def _to_path(raw: str | None, fallback: Path) -> Path:
        if not raw:
            return fallback
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (root / p).resolve()

    return ResolvedPaths(
        assets_dir=_to_path(merged.get("assets_dir"), root / "assets" / "scenes"),
        cache_dir=_to_path(merged.get("cache_dir"), root / "build" / "cache"),
        verify_dir=_to_path(merged.get("verify_dir"), root / "build" / "verify-runs"),
        repo_config_path=repo_cfg_path,
        user_config_path=user_cfg_path if (user_cfg_path and user_cfg_path.is_file()) else None,
    )


def write_repo_path_config(
    root: Path,
    *,
    assets_dir: str | None = None,
    cache_dir: str | None = None,
    verify_dir: str | None = None,
) -> Path:
    root = root.resolve()
    target_root = _git_common_root(root) or root
    cfg_path = target_root / CONFIG_FILENAME
    current = _read_json_config(cfg_path)
    if assets_dir is not None:
        if assets_dir.strip():
            current["assets_dir"] = assets_dir.strip().replace("\\", "/")
        else:
            current.pop("assets_dir", None)
    if cache_dir is not None:
        if cache_dir.strip():
            current["cache_dir"] = cache_dir.strip().replace("\\", "/")
        else:
            current.pop("cache_dir", None)
    if verify_dir is not None:
        if verify_dir.strip():
            current["verify_dir"] = verify_dir.strip().replace("\\", "/")
        else:
            current.pop("verify_dir", None)
    cfg_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    return cfg_path
