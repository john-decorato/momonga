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
from unittest import mock

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import _paths
import dev


def _user_cfg_env_and_path(base: Path) -> tuple[dict[str, str], Path]:
    if os.name == "nt":
        local_app = base / "localappdata"
        return {"LOCALAPPDATA": str(local_app)}, local_app / "Momonga" / "paths.json"
    xdg = base / "xdg"
    return {"XDG_CONFIG_HOME": str(xdg)}, xdg / "momonga" / "paths.json"


def _init_temp_git_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-q"],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )


class TestPathsConfig(unittest.TestCase):
    def test_precedence_env_over_repo_over_user_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repo"
            _init_temp_git_repo(root)

            user_env, user_cfg = _user_cfg_env_and_path(base)
            user_cfg.parent.mkdir(parents=True, exist_ok=True)
            user_cfg.write_text(
                json.dumps(
                    {
                        "assets_dir": str(base / "u_scenes"),
                        "cache_dir": str(base / "u_cache"),
                        "verify_dir": str(base / "u_verify"),
                    }
                ),
                encoding="utf-8",
            )
            (root / _paths.CONFIG_FILENAME).write_text(
                json.dumps(
                    {
                        "assets_dir": str(base / "r_scenes"),
                        "cache_dir": str(base / "r_cache"),
                    }
                ),
                encoding="utf-8",
            )

            env_patch = {
                **user_env,
                "MOMONGA_CACHE_DIR": str(base / "e_cache"),
                "MOMONGA_ASSETS_DIR": "",
                "MOMONGA_VERIFY_DIR": "",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                resolved = _paths.resolve_paths(root)

            self.assertEqual(resolved.assets_dir, (base / "r_scenes").resolve())
            self.assertEqual(resolved.cache_dir, (base / "e_cache").resolve())
            self.assertEqual(resolved.verify_dir, (base / "u_verify").resolve())

    def test_defaults_when_no_config_or_env_set(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repo"
            _init_temp_git_repo(root)
            user_env, _ = _user_cfg_env_and_path(base)
            env_patch = {
                **user_env,
                "MOMONGA_ASSETS_DIR": "",
                "MOMONGA_CACHE_DIR": "",
                "MOMONGA_VERIFY_DIR": "",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                resolved = _paths.resolve_paths(root)

            self.assertEqual(resolved.assets_dir, (root / "assets" / "scenes").resolve())
            self.assertEqual(resolved.cache_dir, (root / "build" / "cache").resolve())
            self.assertEqual(resolved.verify_dir, (root / "build" / "verify-runs").resolve())

    def test_cli_paths_set_and_read_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repo"
            _init_temp_git_repo(root)
            user_env, _ = _user_cfg_env_and_path(base)
            scenes_target = base / "data" / "scenes"
            cache_target = base / "data" / "cache"
            env_patch = {
                **user_env,
                "MOMONGA_ASSETS_DIR": "",
                "MOMONGA_CACHE_DIR": "",
                "MOMONGA_VERIFY_DIR": "",
            }
            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                contextlib.redirect_stdout(out),
            ):
                rc = dev.main(
                    [
                        "--root",
                        str(root),
                        "paths",
                        "--set-assets-dir",
                        str(scenes_target),
                        "--set-cache-dir",
                        str(cache_target),
                    ]
                )
            self.assertEqual(rc, 0)
            with mock.patch.dict(os.environ, env_patch, clear=False):
                resolved = _paths.resolve_paths(root)
            self.assertEqual(resolved.assets_dir, scenes_target.resolve())
            self.assertEqual(resolved.cache_dir, cache_target.resolve())
            self.assertIn(str(scenes_target.resolve()), out.getvalue())

    def test_cli_clean_scratch_build_artifacts_dry_run_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repo"
            _init_temp_git_repo(root)
            build_dir = root / "build"
            verify_runs = build_dir / "verify-runs"
            verify_runs.mkdir(parents=True)
            (verify_runs / "old.png").write_bytes(b"png")
            scratch_png = build_dir / "scratch.png"
            scratch_png.write_bytes(b"png")
            keep_exe = build_dir / "momonga.exe"
            keep_exe.write_bytes(b"exe")
            keep_cache = build_dir / "CMakeCache.txt"
            keep_cache.write_text("CACHE", encoding="utf-8")

            dry_out = io.StringIO()
            with contextlib.redirect_stdout(dry_out):
                rc_dry = dev.main(
                    ["--root", str(root), "clean-scratch", "--build-artifacts", "--dry-run"]
                )
            self.assertEqual(rc_dry, 0)
            self.assertTrue(verify_runs.is_dir())
            self.assertTrue(scratch_png.is_file())
            self.assertTrue(keep_exe.is_file())

            apply_out = io.StringIO()
            with contextlib.redirect_stdout(apply_out):
                rc_apply = dev.main(
                    ["--root", str(root), "clean-scratch", "--build-artifacts", "--apply"]
                )
            self.assertEqual(rc_apply, 0)
            self.assertFalse(verify_runs.exists())
            self.assertFalse(scratch_png.exists())
            self.assertTrue(keep_exe.is_file())
            self.assertTrue(keep_cache.is_file())

    def test_cli_clean_scratch_bvh_cache_targets_configured_cache_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repo"
            _init_temp_git_repo(root)
            cache_dir = base / "ext_cache"
            cache_dir.mkdir()
            bvh_file = cache_dir / "sponza.bvhcache"
            bvh_file.write_bytes(b"bvh")
            keep_file = cache_dir / "notes.txt"
            keep_file.write_text("keep", encoding="utf-8")

            user_env, _ = _user_cfg_env_and_path(base)
            env_patch = {
                **user_env,
                "MOMONGA_CACHE_DIR": str(cache_dir),
                "MOMONGA_ASSETS_DIR": "",
                "MOMONGA_VERIFY_DIR": "",
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = dev.main(["--root", str(root), "clean-scratch", "--bvh-cache", "--apply"])
            self.assertEqual(rc, 0)
            self.assertFalse(bvh_file.exists())
            self.assertTrue(keep_file.is_file())


if __name__ == "__main__":
    unittest.main()
