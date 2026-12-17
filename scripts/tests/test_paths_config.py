from __future__ import annotations

import json
import os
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


class TestPathsConfig(unittest.TestCase):
    def test_precedence_env_over_repo_over_user_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            user_cfg = Path(td) / "user_paths.json"
            user_cfg.write_text(
                json.dumps(
                    {
                        "assets_dir": str(Path(td) / "u_scenes"),
                        "cache_dir": str(Path(td) / "u_cache"),
                        "verify_dir": str(Path(td) / "u_verify"),
                    }
                ),
                encoding="utf-8",
            )
            (root / _paths.CONFIG_FILENAME).write_text(
                json.dumps(
                    {
                        "assets_dir": str(Path(td) / "r_scenes"),
                        "cache_dir": str(Path(td) / "r_cache"),
                    }
                ),
                encoding="utf-8",
            )

            env_patch = {
                "MOMONGA_CACHE_DIR": str(Path(td) / "e_cache"),
                "MOMONGA_ASSETS_DIR": "",
                "MOMONGA_VERIFY_DIR": "",
            }
            with (
                mock.patch.object(_paths, "_default_user_config_path", return_value=user_cfg),
                mock.patch.object(_paths, "_git_common_root", return_value=root),
                mock.patch.dict(os.environ, env_patch, clear=False),
            ):
                resolved = _paths.resolve_paths(root)

            self.assertEqual(resolved.assets_dir, Path(td) / "r_scenes")
            self.assertEqual(resolved.cache_dir, Path(td) / "e_cache")
            self.assertEqual(resolved.verify_dir, Path(td) / "u_verify")

    def test_write_repo_path_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            with mock.patch.object(_paths, "_git_common_root", return_value=root):
                cfg_path = _paths.write_repo_path_config(
                    root,
                    assets_dir="E:\\MomongaData\\scenes",
                    cache_dir="E:\\MomongaData\\cache",
                )
                self.assertEqual(cfg_path, root / _paths.CONFIG_FILENAME)
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(data["assets_dir"], "E:/MomongaData/scenes")
                self.assertEqual(data["cache_dir"], "E:/MomongaData/cache")

    def test_clean_scratch_build_artifacts_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_dir = root / "build"
            (build_dir / "verify-runs").mkdir(parents=True)
            (build_dir / "scratch.png").write_bytes(b"png")
            candidates = dev._collect_build_artifact_candidates(root)
            names = {p.name for p in candidates}
            self.assertIn("verify-runs", names)
            self.assertIn("scratch.png", names)


if __name__ == "__main__":
    unittest.main()
