#!/usr/bin/env python3
"""Unit tests for cross-worktree build, PTX embedding, and clang-tidy caching helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import _toolchain  # noqa: E402
import embed_binary  # noqa: E402
import run_clang_tidy  # noqa: E402


class TestEmbedBinaryPtxNormalization(unittest.TestCase):
    def test_strip_ptx_source_prefixes_normalizes_mixed_slashes_across_worktrees(self) -> None:
        ptx_a = (
            ".version 8.5\n"
            ".const .align 4 .b8 _ZN46_INTERNAL_724c6a98_17_optix_programs_cu_params4pbrt14kGgxELutDeviceE[4];\n"
            '.file\t1 "C:\\\\Users\\\\dev\\\\worktrees\\\\wt-aaa\\\\src\\\\accel\\\\optix_programs.cu"\n'
            '.file\t2 "C:/Users/dev/worktrees/wt-aaa/src\\\\core/math.cuh"\n'
            '.file\t3 "C:\\\\Program Files\\\\NVIDIA GPU Computing Toolkit\\\\CUDA\\\\v13.5\\\\include\\\\sm_30_intrinsics.hpp"\n'
            '.file\t4 "c:/users/dev/worktrees/wt-aaa/build/generated/extra.cuh"\n'
        )
        ptx_b = (
            ".version 8.5\n"
            ".const .align 4 .b8 _ZN46_INTERNAL_deadbeef_17_optix_programs_cu_params4pbrt14kGgxELutDeviceE[4];\n"
            '.file\t1 "D:\\\\alt\\\\wt-bbb\\\\src\\\\accel\\\\optix_programs.cu"\n'
            '.file\t2 "D:/alt/wt-bbb/src\\\\core/math.cuh"\n'
            '.file\t3 "C:\\\\Program Files\\\\NVIDIA GPU Computing Toolkit\\\\CUDA\\\\v13.5\\\\include\\\\sm_30_intrinsics.hpp"\n'
            '.file\t4 "D:/alt/wt-bbb/build/generated/extra.cuh"\n'
        )
        norm_a = embed_binary.strip_ptx_source_prefixes(
            ptx_a,
            [r"C:\Users\dev\worktrees\wt-aaa", r"C:\Users\dev\worktrees\wt-aaa\build"],
        )
        norm_b = embed_binary.strip_ptx_source_prefixes(
            ptx_b,
            [r"D:\alt\wt-bbb", r"D:\alt\wt-bbb\build"],
        )
        self.assertEqual(norm_a, norm_b)
        self.assertIn("_ZN46_INTERNAL_00000000_17_optix_programs_cu_params", norm_a)
        self.assertIn('.file\t1 "src/accel/optix_programs.cu"', norm_a)
        self.assertIn('.file\t2 "src/core/math.cuh"', norm_a)
        self.assertIn("NVIDIA GPU Computing Toolkit", norm_a)
        self.assertIn('.file\t4 "generated/extra.cuh"', norm_a)
        self.assertNotIn("wt-aaa", norm_a)

    def test_embed_binary_cpp_source_mode_emits_external_linkage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "sample.ptx"
            out = Path(td) / "sample.cpp"
            inp.write_text(".version 8.5\n", encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "embed_binary.py",
                    str(inp),
                    str(out),
                    "--symbol",
                    "kSampleIR",
                    "--ptx-max-version",
                    "8.5",
                    "--cpp-source",
                ]
                rc = embed_binary.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")
            self.assertIn("extern const unsigned char kSampleIR[] = {", text)
            self.assertIn("extern const std::size_t kSampleIRSize = ", text)
            self.assertNotIn("#pragma once", text)


class TestClangTidyCrossWorktreeCache(unittest.TestCase):
    def _write_mini_tree(self, root: Path, header_body: str) -> tuple[Path, Path]:
        src_dir = root / "src"
        build_dir = root / "build"
        src_dir.mkdir(parents=True, exist_ok=True)
        build_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "helper.hpp").write_text(header_body, encoding="utf-8")
        cpp = src_dir / "unit.cpp"
        cpp.write_text('#include "helper.hpp"\nint f() { return kVal; }\n', encoding="utf-8")
        return cpp, build_dir

    def test_fingerprint_matches_across_distinct_worktrees_and_invalidates_on_edits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            wt_a = base / "worktree-alpha"
            wt_b = base / "worktree-beta"
            cpp_a, build_a = self._write_mini_tree(wt_a, "constexpr int kVal = 1;\n")
            cpp_b, build_b = self._write_mini_tree(wt_b, "constexpr int kVal = 1;\n")

            cmd_a = f'cl.exe -I"{wt_a / "src"}" -I"{build_a / "generated"}" /c "{cpp_a}"'
            cmd_b = f'cl.exe -I"{wt_b / "src"}" -I"{build_b / "generated"}" /c "{cpp_b}"'

            fp_a = run_clang_tidy._compute_tu_fingerprint(
                cpp_a.resolve(),
                wt_a.resolve(),
                build_a.resolve(),
                (wt_a / "src",),
                "cfg-hash",
                "LLVM 20.1.0",
                cmd_a,
                {},
                {},
                {},
            )
            fp_b = run_clang_tidy._compute_tu_fingerprint(
                cpp_b.resolve(),
                wt_b.resolve(),
                build_b.resolve(),
                (wt_b / "src",),
                "cfg-hash",
                "LLVM 20.1.0",
                cmd_b,
                {},
                {},
                {},
            )
            self.assertEqual(fp_a, fp_b)

            # Version bump invalidates fingerprint.
            fp_ver = run_clang_tidy._compute_tu_fingerprint(
                cpp_b.resolve(),
                wt_b.resolve(),
                build_b.resolve(),
                (wt_b / "src",),
                "cfg-hash",
                "LLVM 21.0.0",
                cmd_b,
                {},
                {},
                {},
            )
            self.assertNotEqual(fp_a, fp_ver)

            # Header edit invalidates fingerprint.
            (wt_b / "src" / "helper.hpp").write_text("constexpr int kVal = 2;\n", encoding="utf-8")
            fp_hdr = run_clang_tidy._compute_tu_fingerprint(
                cpp_b.resolve(),
                wt_b.resolve(),
                build_b.resolve(),
                (wt_b / "src",),
                "cfg-hash",
                "LLVM 20.1.0",
                cmd_b,
                {},
                {},
                {},
            )
            self.assertNotEqual(fp_a, fp_hdr)

    def test_atomic_merge_save_cache_preserves_peer_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "clang_tidy_cache.json"
            run_clang_tidy._atomic_merge_save_cache(
                cache_file,
                {"src/a.cpp": "hash-a", "src/stale.cpp": "hash-stale"},
                set(),
            )
            run_clang_tidy._atomic_merge_save_cache(
                cache_file,
                {"src/b.cpp": "hash-b"},
                {"src/stale.cpp"},
            )
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], run_clang_tidy.CACHE_VERSION)
            self.assertEqual(data["entries"], {"src/a.cpp": "hash-a", "src/b.cpp": "hash-b"})


class TestToolchainSccacheAndCommonCache(unittest.TestCase):
    def test_msvc_shell_command_sets_sccache_basedirs(self) -> None:
        root = _SCRIPTS_DIR.parent
        cmd = _toolchain.msvc_shell_command(root, "cmake --build build")
        self.assertIn("SCCACHE_BASEDIRS=", cmd)
        self.assertIn(str(root.resolve()), cmd)

    def test_parse_sccache_basedirs(self) -> None:
        self.assertEqual(_toolchain._parse_sccache_basedirs("Base directories   (none)\n"), set())
        parsed = _toolchain._parse_sccache_basedirs(
            "Cache size 1 GiB\nBase directories   C:/Repo/A/, C:/Repo/B/\n"
        )
        self.assertEqual(len(parsed), 2)

    def test_resolve_git_common_cache_dir_in_repo(self) -> None:
        cache_dir = _toolchain.resolve_git_common_cache_dir(_SCRIPTS_DIR.parent)
        self.assertIsNotNone(cache_dir)
        assert cache_dir is not None
        self.assertEqual(cache_dir.name, "momonga-cache")


if __name__ == "__main__":
    unittest.main()
