#!/usr/bin/env python3
"""Unit tests for scripts/tools/build_profiler.py and scripts/tools/gpu_profiler.py blame."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "scripts" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_profiler
import gpu_profiler


def _write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _mangle_kernel(ns1: str, ns2: str, fn: str, suffix: str = "Ev") -> str:
    return f"_ZN{len(ns1)}{ns1}{len(ns2)}{ns2}{len(fn)}{fn}{suffix}"


class TestBuildProfilerNinjaLog(unittest.TestCase):
    def test_parse_ninja_v5_deduplication_and_grouping(self) -> None:
        ninja_v5 = "\n".join(
            [
                "# ninja log v5",
                # Initial build of shade.cu (12000 ms)
                "1000\t13000\t1700000001\tCMakeFiles/momonga.dir/src/gpu/wavefront_shade.cu.obj\thash_old",
                # C++ compile (1500 ms)
                "0\t1500\t1700000002\tCMakeFiles/momonga.dir/src/main.cpp.obj\thash_main",
                # CUDA PTX compile (4000 ms)
                "200\t4200\t1700000003\tgenerated/optix_programs.ptx\thash_ptx",
                # Device link + executable link (2200 ms + 800 ms = 3000 ms)
                "5000\t7200\t1700000004\tCMakeFiles/momonga.dir/cmake_device_link.obj\thash_dlink",
                "7200\t8000\t1700000005\tmomonga.exe\thash_exe",
                # Other custom rule (300 ms)
                "0\t300\t1700000006\tgenerated/luts.stamp\thash_lut",
                # Incremental rebuild resets start_ms to 0; latest entry for shade.cu is 8500 ms!
                "0\t8500\t1700000099\tCMakeFiles/momonga.dir/src/gpu/wavefront_shade.cu.obj\thash_new",
                # Malformed line should be skipped cleanly
                "not_an_int\t500\t1\tbad_target\tbad_hash",
            ]
        )

        res = build_profiler.analyze_ninja_log_text(ninja_v5, log_path="build/.ninja_log", top=20)
        self.assertEqual(res["version"], 5)
        self.assertEqual(res["raw_entries"], 7)
        self.assertEqual(res["unique_targets"], 6)
        self.assertEqual(res["duplicate_entries_collapsed"], 1)
        self.assertEqual(res["malformed_lines"], 1)

        # Latest shade.cu entry (8500 ms) must replace stale 12000 ms entry.
        slowest = res["slowest_targets"]
        self.assertEqual(slowest[0]["target"], "CMakeFiles/momonga.dir/src/gpu/wavefront_shade.cu.obj")
        self.assertEqual(slowest[0]["elapsed_ms"], 8500)
        self.assertEqual(slowest[0]["hash"], "hash_new")
        self.assertEqual(slowest[0]["category"], "cuda")

        # Total = 8500 + 4000 (cuda) + 1500 (cpp) + 2200 + 800 (link) + 300 (other) = 17300 ms
        self.assertEqual(res["total_ms"], 17300)
        bd = res["breakdown"]
        self.assertEqual(bd["cuda"]["count"], 2)
        self.assertEqual(bd["cuda"]["total_ms"], 12500)
        self.assertEqual(bd["cpp"]["count"], 1)
        self.assertEqual(bd["cpp"]["total_ms"], 1500)
        self.assertEqual(bd["link"]["count"], 2)
        self.assertEqual(bd["link"]["total_ms"], 3000)
        self.assertEqual(bd["other"]["count"], 1)
        self.assertEqual(bd["other"]["total_ms"], 300)

    def test_parse_ninja_v6_filter_and_top(self) -> None:
        ninja_v6 = "\n".join(
            [
                "# ninja log v6",
                "10\t9010\t1700000000123456789\tCMakeFiles/momonga.dir/src/gpu/wavefront_trace.cu.o\tabcdef0123456789",
                "20\t3020\t1700000000123456790\tCMakeFiles/momonga.dir/src/gpu/wavefront_post.cu.o\t1234567890abcdef",
                "30\t1030\t1700000000123456791\tCMakeFiles/momonga.dir/src/scene/scene.cpp.o\tdeadbeefcafebabe",
                "40\t640\t1700000000123456792\tCMakeFiles/momonga.dir/src/scene/loader.cc.o\t0011223344556677",
            ]
        )

        res = build_profiler.analyze_ninja_log_text(
            ninja_v6,
            log_path="v6/.ninja_log",
            top=1,
            target_filter=r"wavefront_.*\.cu",
        )
        self.assertEqual(res["version"], 6)
        self.assertEqual(res["unique_targets"], 4)
        self.assertEqual(res["matched_targets"], 2)
        self.assertEqual(res["total_ms"], 12000)
        self.assertEqual(len(res["slowest_targets"]), 1)
        self.assertEqual(res["slowest_targets"][0]["elapsed_ms"], 9000)
        self.assertEqual(res["breakdown"]["cuda"]["count"], 2)
        self.assertEqual(res["breakdown"]["cpp"]["count"], 0)

    def test_ninja_log_cli_json_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = _write_text(
                Path(tmp) / ".ninja_log",
                "# ninja log v5\n0\t2500\t100\tCMakeFiles/a.dir/src/foo.cu.obj\th1\n0\t500\t101\tCMakeFiles/a.dir/src/bar.cpp.obj\th2\n",
            )
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "build_profiler.py"), "ninja-log", "--log", str(log_file), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["total_ms"], 3000)
            self.assertEqual(payload["slowest_targets"][0]["category"], "cuda")

            proc_missing = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "build_profiler.py"),
                    "ninja-log",
                    "--log",
                    str(Path(tmp) / "does_not_exist.log"),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_missing.returncode, 0)
            err_payload = json.loads(proc_missing.stdout)
            self.assertFalse(err_payload["ok"])


class TestBuildProfilerIncludeFanout(unittest.TestCase):
    def _make_synthetic_repo(self, root: Path) -> None:
        _write_text(root / "src/core/base.cuh", "#pragma once\n")
        _write_text(root / "src/core/mid.cuh", '#pragma once\n#include "core/base.cuh"\n')
        _write_text(root / "src/gpu/common.cuh", '#pragma once\n#include "core/mid.cuh"\n')
        _write_text(root / "src/host/host_only.hpp", "#pragma once\n")
        _write_text(
            root / "src/gpu/k1.cu",
            '// #include "host/host_only.hpp"\n/* #include "host/host_only.hpp" */\n#include "gpu/common.cuh"\n',
        )
        _write_text(root / "src/gpu/k2.cu", '#include "core/mid.cuh"\n')
        _write_text(root / "src/app/main.cpp", '#include "core/base.cuh"\n#include "host/host_only.hpp"\n')
        for idx in range(1, 4):
            _write_text(root / f"tests/t{idx}.cpp", '#include "host/host_only.hpp"\n')

    def test_transitive_fanout_cuda_weighting_and_depths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_synthetic_repo(root)
            res = build_profiler.analyze_include_fanout(root, top=25, cuda_weight=5)

            self.assertEqual(res["cu_tu_total"], 2)
            self.assertEqual(res["cpp_tu_total"], 4)
            self.assertEqual(res["header_total"], 4)
            self.assertEqual(res["cycle_count"], 0)

            by_hdr = {h["header"]: h for h in res["top_headers"]}
            # base.cuh: 2 .cu (k1 via common->mid, k2 via mid) + 1 .cpp (main.cpp) => 2*5 + 1 = 11
            self.assertEqual(by_hdr["src/core/base.cuh"]["cu_tu_count"], 2)
            self.assertEqual(by_hdr["src/core/base.cuh"]["cpp_tu_count"], 1)
            self.assertEqual(by_hdr["src/core/base.cuh"]["weighted_score"], 11)
            self.assertEqual(by_hdr["src/core/base.cuh"]["include_depth"], 0)
            self.assertEqual(by_hdr["src/core/base.cuh"]["min_tu_depth"], 1)
            self.assertEqual(by_hdr["src/core/base.cuh"]["max_tu_depth"], 3)

            # mid.cuh: 2 .cu + 0 .cpp => 10; depth 1 (includes base.cuh)
            self.assertEqual(by_hdr["src/core/mid.cuh"]["weighted_score"], 10)
            self.assertEqual(by_hdr["src/core/mid.cuh"]["include_depth"], 1)
            self.assertEqual(by_hdr["src/core/mid.cuh"]["transitive_include_count"], 1)

            # common.cuh: 1 .cu + 0 .cpp => 5; depth 2 (mid -> base)
            self.assertEqual(by_hdr["src/gpu/common.cuh"]["include_depth"], 2)
            self.assertEqual(by_hdr["src/gpu/common.cuh"]["transitive_include_count"], 2)

            # host_only.hpp: commented includes in k1.cu MUST be ignored => 0 .cu + 4 .cpp => 4
            self.assertEqual(by_hdr["src/host/host_only.hpp"]["cu_tu_count"], 0)
            self.assertEqual(by_hdr["src/host/host_only.hpp"]["cpp_tu_count"], 4)
            self.assertEqual(by_hdr["src/host/host_only.hpp"]["weighted_score"], 4)

            # Ranking order: base (11) > mid (10) > common (5) > host_only (4)
            ranked_names = [h["header"] for h in res["top_headers"]]
            self.assertEqual(
                ranked_names,
                [
                    "src/core/base.cuh",
                    "src/core/mid.cuh",
                    "src/gpu/common.cuh",
                    "src/host/host_only.hpp",
                ],
            )

    def test_include_cycles_handled_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2-node cycle
            _write_text(root / "src/a.cuh", '#include "b.cuh"\n')
            _write_text(root / "src/b.cuh", '#include "a.cuh"\n#include "leaf.h"\n')
            _write_text(root / "src/leaf.h", "#pragma once\n")
            # 3-node cycle
            _write_text(root / "src/x.hpp", '#include "y.hpp"\n')
            _write_text(root / "src/y.hpp", '#include "z.hpp"\n')
            _write_text(root / "src/z.hpp", '#include "x.hpp"\n')
            # Self-cycle
            _write_text(root / "src/self.h", '#include "self.h"\n')
            # TUs pulling them in
            _write_text(root / "src/k.cu", '#include "a.cuh"\n')
            _write_text(root / "src/m.cpp", '#include "x.hpp"\n#include "self.h"\n')

            res = build_profiler.analyze_include_fanout(root, top=25)
            self.assertEqual(res["cycle_count"], 3)
            self.assertIn(["src/a.cuh", "src/b.cuh", "src/a.cuh"], res["cycles"])
            self.assertIn(["src/x.hpp", "src/y.hpp", "src/z.hpp", "src/x.hpp"], res["cycles"])
            self.assertIn(["src/self.h", "src/self.h"], res["cycles"])

            by_hdr = {h["header"]: h for h in res["top_headers"]}
            self.assertTrue(by_hdr["src/a.cuh"]["in_cycle"])
            self.assertTrue(by_hdr["src/b.cuh"]["in_cycle"])
            self.assertFalse(by_hdr["src/leaf.h"]["in_cycle"])
            self.assertEqual(by_hdr["src/leaf.h"]["cu_tu_count"], 1)
            self.assertEqual(by_hdr["src/leaf.h"]["include_depth"], 0)
            self.assertGreaterEqual(by_hdr["src/a.cuh"]["include_depth"], 1)

    def test_header_reverse_dependents_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_synthetic_repo(root)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "build_profiler.py"),
                    "include-fanout",
                    "--root",
                    str(root),
                    "--header",
                    "core/base.cuh",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            detail = payload["header_detail"]
            self.assertTrue(detail["found"])
            self.assertEqual(detail["header"], "src/core/base.cuh")
            self.assertEqual(detail["direct_dependents"], ["src/app/main.cpp", "src/core/mid.cuh"])
            self.assertEqual(detail["reverse_dependents"]["cu_tus"], ["src/gpu/k1.cu", "src/gpu/k2.cu"])
            self.assertEqual(detail["reverse_dependents"]["cpp_tus"], ["src/app/main.cpp"])
            self.assertEqual(
                detail["reverse_dependents"]["headers"],
                ["src/core/mid.cuh", "src/gpu/common.cuh"],
            )
            self.assertEqual(
                detail["sample_include_chains"]["cu_tus"]["src/gpu/k1.cu"],
                ["src/gpu/k1.cu", "src/gpu/common.cuh", "src/core/mid.cuh", "src/core/base.cuh"],
            )

            # Nonexistent header should exit non-zero with found=False
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "build_profiler.py"),
                    "include-fanout",
                    "--root",
                    str(root),
                    "--header",
                    "missing/nope.cuh",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            bad_payload = json.loads(proc_bad.stdout)
            self.assertFalse(bad_payload["header_detail"]["found"])

    def test_summary_with_and_without_ninja_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_synthetic_repo(root)

            # Without .ninja_log: graceful unavailable state, exit 0
            res_no_log = build_profiler.build_summary(root, root / "build/.ninja_log", top=5)
            self.assertFalse(res_no_log["ninja_log"]["available"])
            self.assertEqual(res_no_log["include_fanout"]["header_total"], 4)

            # With .ninja_log: cross-references estimated_rebuild_ms
            _write_text(
                root / "build/.ninja_log",
                "\n".join(
                    [
                        "# ninja log v5",
                        "0\t7000\t1\tCMakeFiles/m.dir/src/gpu/k1.cu.obj\th1",
                        "0\t5000\t2\tCMakeFiles/m.dir/src/gpu/k2.cu.obj\th2",
                        "0\t1200\t3\tCMakeFiles/m.dir/src/app/main.cpp.obj\th3",
                    ]
                ),
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "build_profiler.py"),
                    "summary",
                    "--root",
                    str(root),
                    "--log",
                    "build/.ninja_log",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ninja_log"]["available"])
            top_base = next(
                h for h in payload["include_fanout"]["top_headers"] if h["header"] == "src/core/base.cuh"
            )
            # k1 (7000) + k2 (5000) + main (1200) = 13200 ms
            self.assertEqual(top_base["estimated_rebuild_ms"], 13200)
            self.assertEqual(top_base["matched_ninja_tus"], 3)


class TestGpuProfilerBlame(unittest.TestCase):
    def _make_synthetic_cuda_repo(self, root: Path) -> None:
        heavy_lines = "\n".join(f"    acc = acc * 1.01f + static_cast<float>({i});" for i in range(16))
        _write_text(
            root / "src/materials/helpers.cuh",
            f"""#pragma once
PBRT_HD float TinyInlineMath(float x) {{
    return x * x + 1.0f;
}}

PBRT_HD float HeavyLoopInlineHelper(float x) {{
    float acc = x;
{heavy_lines}
    return acc;
}}

PBRT_D float OutsideLoopHeavyHelper(float x) {{
    float acc = x;
{heavy_lines}
    return acc;
}}

PBRT_D_NOINLINE float AlreadyNoInlineDev(float x) {{
    float acc = x;
{heavy_lines}
    return acc;
}}
""",
        )
        _write_text(
            root / "src/gpu/sample_kernels.cu",
            """#include "materials/helpers.cuh"

namespace pbrt {
namespace kernels {

__global__ __launch_bounds__(128, 3) void ZeroHeadroomKernel(float* out, int n) {
    float v = OutsideLoopHeavyHelper(out[0]);
    for (int i = 0; i < n; ++i) {
        v += TinyInlineMath(v);
        v += HeavyLoopInlineHelper(v);
        v += AlreadyNoInlineDev(v);
    }
    out[0] = v;
}

__global__ __launch_bounds__(256, 2) void SpillingKernel(float* out, int n) {
    float v = 0.0f;
    int i = 0;
    while (i < n) {
        v += HeavyLoopInlineHelper(v);
        ++i;
    }
    out[0] = v;
}

template <bool kSpecial>
__global__ __launch_bounds__(128, kSpecial ? 2 : 3) void TemplatedClosureKernel(float* out) {
    out[0] = TinyInlineMath(out[0]);
}

__global__ __launch_bounds__(256, 4) void HealthyKernel(float* out) {
    out[0] = TinyInlineMath(out[0]);
}

} // namespace kernels
} // namespace pbrt
""",
        )

    def test_parse_cuobjdump_kernels_and_device_functions(self) -> None:
        sym_k1 = _mangle_kernel("pbrt", "kernels", "ZeroHeadroomKernel")
        sym_k2 = _mangle_kernel("pbrt", "kernels", "HealthyKernel")
        sym_dev = _mangle_kernel("pbrt", "kernels", "AlreadyNoInlineDev")
        cuobj_text = f"""Fatbin elf code:
================
arch = sm_86
code version = [1,7]
host = windows
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:256 CONSTANT[3]:128
 Function {sym_k1}:
  REG:168 STACK:256 SHARED:1024 LOCAL:16 CONSTANT[0]:512 CONSTANT[2]:64 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function {sym_k2}:
  REG:48 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:320
 Function {sym_dev}:
  REG:72 STACK:384
  SHARED:0 LOCAL:32 CONSTANT[0]:256 CONSTANT[2]:32
"""
        parsed = gpu_profiler.parse_cuobjdump_resource_usage(cuobj_text)
        self.assertEqual(len(parsed), 3)
        by_sym = {p["symbol"]: p for p in parsed}

        self.assertEqual(by_sym[sym_k1]["registers"], 168)
        self.assertEqual(by_sym[sym_k1]["stack_bytes"], 256)
        self.assertEqual(by_sym[sym_k1]["local_bytes"], 16)
        self.assertEqual(by_sym[sym_k1]["smem_bytes"], 1024)
        self.assertEqual(by_sym[sym_k1]["cmem_bytes"], 576)
        self.assertEqual(by_sym[sym_k1]["arch"], "sm_86")

        # Multi-line wrapped device function entry must parse cleanly
        self.assertEqual(by_sym[sym_dev]["registers"], 72)
        self.assertEqual(by_sym[sym_dev]["stack_bytes"], 384)
        self.assertEqual(by_sym[sym_dev]["local_bytes"], 32)
        self.assertEqual(by_sym[sym_dev]["cmem_bytes"], 288)
        self.assertEqual(by_sym[sym_dev]["spill_stores"], 32)
        self.assertEqual(by_sym[sym_dev]["spill_loads"], 32)

    def test_combined_ptxas_cuobjdump_zero_headroom_and_callee_blame(self) -> None:
        sym_zh = _mangle_kernel("pbrt", "kernels", "ZeroHeadroomKernel")
        sym_sp = _mangle_kernel("pbrt", "kernels", "SpillingKernel")
        sym_tpl0 = _mangle_kernel("pbrt", "kernels", "TemplatedClosureKernel", "ILb0EEEv")
        sym_tpl1 = _mangle_kernel("pbrt", "kernels", "TemplatedClosureKernel", "ILb1EEEv")
        sym_ok = _mangle_kernel("pbrt", "kernels", "HealthyKernel")
        sym_dev = _mangle_kernel("pbrt", "kernels", "AlreadyNoInlineDev")

        ptxas_log = f"""ptxas info    : Compiling entry function '{sym_zh}' for 'sm_86'
ptxas info    : Function properties for {sym_zh}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for {sym_dev}
    256 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers, used 0 barriers, 512 bytes cmem[0], 48 bytes cmem[2]
ptxas info    : Compiling entry function '{sym_sp}' for 'sm_86'
ptxas info    : Function properties for {sym_sp}
    64 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads
ptxas info    : Used 128 registers, used 0 barriers, 384 bytes cmem[0]
ptxas info    : Compiling entry function '{sym_tpl0}' for 'sm_86'
ptxas info    : Used 168 registers, 320 bytes cmem[0]
ptxas info    : Compiling entry function '{sym_tpl1}' for 'sm_86'
ptxas info    : Used 168 registers, 320 bytes cmem[0]
ptxas info    : Compiling entry function '{sym_ok}' for 'sm_86'
ptxas info    : Used 40 registers, 256 bytes cmem[0]
"""
        cuobj_text = f"""Fatbin elf code:
arch = sm_86
Resource usage:
 Function {sym_zh}:
  REG:168 STACK:256 SHARED:0 LOCAL:0 CONSTANT[0]:512 CONSTANT[2]:48
 Function {sym_sp}:
  REG:128 STACK:64 SHARED:0 LOCAL:16 CONSTANT[0]:384
 Function {sym_dev}:
  REG:72 STACK:256 SHARED:0 LOCAL:0 CONSTANT[0]:256
"""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_synthetic_cuda_repo(root)

            report, _baseline = gpu_profiler.analyze_blame(
                ptxas_text=ptxas_log,
                cuobjdump_texts=[("momonga.exe", cuobj_text)],
                root=root,
                top=20,
            )

            self.assertEqual(report["source"], "ptxas_log+cuobjdump")
            self.assertEqual(report["total_kernel_count"], 5)
            self.assertEqual(report["total_device_function_count"], 1)
            self.assertEqual(report["spill_kernel_count"], 1)
            # ZeroHeadroomKernel (168/168), SpillingKernel (128/128), TemplatedClosureKernel<false> (168/168)
            self.assertEqual(report["zero_headroom_count"], 3)

            by_sym = {k["symbol"]: k for k in report["kernels"]}

            # Exact ptxas spill_stores/spill_loads preserved on SpillingKernel (not overwritten by cuobj LOCAL=16)
            sp = by_sym[sym_sp]
            self.assertEqual(sp["spill_stores"], 32)
            self.assertEqual(sp["spill_loads"], 48)
            self.assertEqual(sp["local_bytes"], 16)
            self.assertEqual(sp["reg_headroom"], 0)
            self.assertTrue(sp["has_spills"])
            self.assertEqual(
                [h["callee"] for h in sp["flagged_heavy_loop_callees"]],
                ["HeavyLoopInlineHelper"],
            )

            # ZeroHeadroomKernel: flags HeavyLoopInlineHelper in loop, NOT TinyInlineMath, NOT OutsideLoopHeavyHelper, NOT AlreadyNoInlineDev
            zh = by_sym[sym_zh]
            self.assertEqual(zh["launch_bounds"], "(128, 3)")
            self.assertEqual(zh["launch_bounds_ceiling"], 168)
            self.assertEqual(zh["reg_headroom"], 0)
            self.assertTrue(zh["zero_headroom"])
            self.assertEqual(
                [h["callee"] for h in zh["flagged_heavy_loop_callees"]],
                ["HeavyLoopInlineHelper"],
            )
            self.assertEqual(zh["flagged_heavy_loop_callees"][0]["suggested_qualifier"], "PBRT_HD_NOINLINE")
            self.assertIn("OutsideLoopHeavyHelper", [h["callee"] for h in zh["callee_hints"]])
            self.assertNotIn("TinyInlineMath", [h["callee"] for h in zh["flagged_heavy_loop_callees"]])
            self.assertEqual(zh["noinline_callees"][0]["callee"], "AlreadyNoInlineDev")
            self.assertEqual(zh["noinline_callees"][0]["registers"], 72)
            self.assertEqual(zh["noinline_callees"][0]["stack_bytes"], 256)

            # Template launch_bounds evaluation: ILb0E -> (128, 3) ceiling 168 (zero headroom); ILb1E -> (128, 2) ceiling 255 (headroom 87)
            self.assertEqual(by_sym[sym_tpl0]["launch_bounds"], "(128, 3)")
            self.assertEqual(by_sym[sym_tpl0]["reg_headroom"], 0)
            self.assertTrue(by_sym[sym_tpl0]["zero_headroom"])
            self.assertEqual(by_sym[sym_tpl1]["launch_bounds"], "(128, 2)")
            self.assertEqual(by_sym[sym_tpl1]["reg_headroom"], 87)
            self.assertFalse(by_sym[sym_tpl1]["zero_headroom"])

            # Device function merged REG from cuobjdump + called_by_kernels from ptxas
            dev = report["device_functions"][0]
            self.assertEqual(dev["symbol"], sym_dev)
            self.assertEqual(dev["registers"], 72)
            self.assertEqual(dev["stack_bytes"], 256)
            self.assertEqual(dev["called_by_kernels"], ["kernels::ZeroHeadroomKernel"])

    def test_baseline_save_and_compare_delta_sorting(self) -> None:
        sym_a = _mangle_kernel("pbrt", "kernels", "AlphaSpillKernel")
        sym_b = _mangle_kernel("pbrt", "kernels", "BetaOccDropKernel")
        sym_c = _mangle_kernel("pbrt", "kernels", "GammaRegBumpKernel")
        sym_d = _mangle_kernel("pbrt", "kernels", "DeltaStackBumpKernel")
        sym_e = _mangle_kernel("pbrt", "kernels", "EpsilonImprovedKernel")
        sym_removed = _mangle_kernel("pbrt", "kernels", "RemovedOldKernel")
        sym_added = _mangle_kernel("pbrt", "kernels", "AddedNewKernel")
        sym_dev = _mangle_kernel("pbrt", "kernels", "HelperNoInlineDev")

        base_cuobj = f"""arch = sm_86
Resource usage:
 Function {sym_a}:
  REG:96 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_b}:
  REG:64 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_c}:
  REG:42 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_d}:
  REG:48 STACK:64 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_e}:
  REG:96 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_removed}:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:128
 Function {sym_dev}:
  REG:48 STACK:64 SHARED:0 LOCAL:0 CONSTANT[0]:128
"""
        after_cuobj = f"""arch = sm_86
Resource usage:
 Function {sym_a}:
  REG:100 STACK:0 SHARED:0 LOCAL:32 CONSTANT[0]:256
 Function {sym_b}:
  REG:80 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_c}:
  REG:46 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_d}:
  REG:48 STACK:192 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_e}:
  REG:64 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_added}:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:128
 Function {sym_dev}:
  REG:56 STACK:192 SHARED:0 LOCAL:0 CONSTANT[0]:128
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_log = _write_text(tmp_path / "base.txt", base_cuobj)
            after_log = _write_text(tmp_path / "after.txt", after_cuobj)
            baseline_json = tmp_path / "baseline.json"

            # Save baseline even with --top 2; saved baseline must contain all kernels!
            p_save = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "blame",
                    "--log",
                    str(base_log),
                    "--root",
                    str(tmp_path),
                    "--top",
                    "2",
                    "--save-baseline",
                    str(baseline_json),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_save.returncode, 0, msg=p_save.stderr)
            saved_data = json.loads(baseline_json.read_text(encoding="utf-8"))
            self.assertEqual(saved_data["kernel_count"], 6)
            self.assertEqual(saved_data["device_function_count"], 1)

            # Compare using --compare-baseline
            p_cmp = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "blame",
                    "--log",
                    str(after_log),
                    "--root",
                    str(tmp_path),
                    "--compare-baseline",
                    str(baseline_json),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cmp.returncode, 0, msg=p_cmp.stderr)
            payload = json.loads(p_cmp.stdout)
            comp = payload["comparison"]

            # Expected worst-first order:
            # 1. AlphaSpillKernel (new spills +64B)
            # 2. BetaOccDropKernel (occupancy drop 66.7% -> 50.0%, +16 regs)
            # 3. GammaRegBumpKernel (+4 regs, same occupancy bucket 48)
            # 4. DeltaStackBumpKernel (+128B stack, 0 reg delta)
            # 5. EpsilonImprovedKernel (-32 regs, occupancy improved -> regressed=False)
            changed_names = [d["kernel"] for d in comp["changed_kernels"]]
            self.assertEqual(
                changed_names,
                [
                    "kernels::AlphaSpillKernel",
                    "kernels::BetaOccDropKernel",
                    "kernels::GammaRegBumpKernel",
                    "kernels::DeltaStackBumpKernel",
                    "kernels::EpsilonImprovedKernel",
                ],
            )
            self.assertEqual(len(comp["regressions"]), 4)
            self.assertFalse(comp["changed_kernels"][-1]["regressed"])
            self.assertEqual(comp["added_kernels"], ["kernels::AddedNewKernel"])
            self.assertEqual(comp["removed_kernels"], ["kernels::RemovedOldKernel"])
            self.assertEqual(len(comp["changed_device_functions"]), 1)
            self.assertEqual(comp["changed_device_functions"][0]["stack_delta"], 128)
            self.assertEqual(comp["regression_count"], 5)

            # Verify --compare alias produces identical comparison
            p_cmp_alias = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "blame",
                    "--log",
                    str(after_log),
                    "--root",
                    str(tmp_path),
                    "--compare",
                    str(baseline_json),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cmp_alias.returncode, 0)
            self.assertEqual(
                json.loads(p_cmp_alias.stdout)["comparison"]["changed_kernels"],
                comp["changed_kernels"],
            )

    def test_blame_cli_json_schema_and_ptxas_backward_compat(self) -> None:
        sym_k = _mangle_kernel("pbrt", "kernels", "ZeroHeadroomKernel")
        ptxas_log = f"""ptxas info    : Compiling entry function '{sym_k}' for 'sm_86'
ptxas info    : Function properties for {sym_k}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers, used 0 barriers, 512 bytes cmem[0]
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_synthetic_cuda_repo(root)
            log_file = _write_text(root / "build.log", ptxas_log)

            # 1. Verify blame --json schema
            p_blame = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "blame",
                    "--log",
                    str(log_file),
                    "--root",
                    str(root),
                    "--kernel",
                    "ZeroHeadroom",
                    "--top",
                    "5",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_blame.returncode, 0, msg=p_blame.stderr)
            res = json.loads(p_blame.stdout)
            for key in (
                "source",
                "total_kernel_count",
                "kernel_count",
                "total_device_function_count",
                "device_function_count",
                "spill_kernel_count",
                "zero_headroom_count",
                "max_registers",
                "max_stack_bytes",
                "spills_detected",
                "zero_headroom_kernels",
                "kernels",
                "device_functions",
                "callee_blame_summary",
            ):
                self.assertIn(key, res, msg=f"Missing blame JSON key: {key}")
            self.assertEqual(res["kernel_count"], 1)

            # 2. Verify human-readable blame output (no --json)
            p_human = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "blame",
                    "--log",
                    str(log_file),
                    "--root",
                    str(root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_human.returncode, 0, msg=p_human.stderr)
            self.assertIn("CUDA Register-Pressure Blame", p_human.stdout)
            self.assertIn("HeavyLoopInlineHelper", p_human.stdout)

            # 3. Verify existing `ptxas` subcommand remains 100% backward compatible
            p_ptxas = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "gpu_profiler.py"),
                    "ptxas",
                    "--log",
                    str(log_file),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_ptxas.returncode, 0, msg=p_ptxas.stderr)
            ptx_res = json.loads(p_ptxas.stdout)
            self.assertEqual(ptx_res["source"], "build_log")
            self.assertEqual(ptx_res["kernel_count"], 1)
            self.assertEqual(ptx_res["max_registers"], 168)
            self.assertEqual(ptx_res["spill_kernel_count"], 0)

    def test_blame_filters_zero_cost_device_fns_and_normalizes_anon_namespaces(self) -> None:
        sym_k = _mangle_kernel("pbrt", "kernels", "HealthyKernel")
        anon_ns = "_GLOBAL__N__1c3b7a89_20_wavefront_sppm_cu_5d2e9a1f"
        sym_zero_anon = _mangle_kernel("pbrt", anon_ns, "InlinedZeroHelper")
        sym_nonzero_anon = _mangle_kernel("pbrt", anon_ns, "HeavyAnonHelper")

        ptxas_log = f"""ptxas info    : Compiling entry function '{sym_k}' for 'sm_86'
ptxas info    : Function properties for {sym_k}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for {sym_zero_anon}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for {sym_nonzero_anon}
    128 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 0 barriers, 256 bytes cmem[0]
"""
        cuobj_text = f"""arch = sm_86
Resource usage:
 Function {sym_k}:
  REG:40 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:256
 Function {sym_nonzero_anon}:
  REG:64 STACK:128 SHARED:0 LOCAL:0 CONSTANT[0]:128
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report, baseline = gpu_profiler.analyze_blame(
                ptxas_text=ptxas_log,
                cuobjdump_texts=[("momonga.exe", cuobj_text)],
                root=root,
                top=20,
            )
            self.assertEqual(baseline["device_function_count"], 2)
            self.assertEqual(report["total_device_function_count"], 2)
            self.assertEqual(report["zero_cost_device_function_count"], 1)
            self.assertEqual(report["device_function_count"], 1)
            self.assertEqual(len(report["device_functions"]), 1)
            self.assertEqual(report["device_functions"][0]["name"], "(anon)::HeavyAnonHelper")

            rendered = gpu_profiler.format_blame_report(report)
            self.assertIn("(anon)::HeavyAnonHelper", rendered)
            self.assertNotIn("_GLOBAL__N__", rendered)
            self.assertNotIn("InlinedZeroHelper", rendered)
            self.assertIn("1 zero-cost device function(s) omitted", rendered)

            zero_only_log = f"""ptxas info    : Compiling entry function '{sym_k}' for 'sm_86'
ptxas info    : Function properties for {sym_k}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Function properties for {sym_zero_anon}
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 0 barriers, 256 bytes cmem[0]
"""
            report_zero, baseline_zero = gpu_profiler.analyze_blame(
                ptxas_text=zero_only_log,
                root=root,
                top=20,
            )
            self.assertEqual(baseline_zero["device_function_count"], 1)
            self.assertEqual(report_zero["total_device_function_count"], 1)
            self.assertEqual(report_zero["device_function_count"], 0)
            self.assertEqual(report_zero["zero_cost_device_function_count"], 1)
            rendered_zero = gpu_profiler.format_blame_report(report_zero)
            self.assertIn("Top Device Functions:", rendered_zero)
            self.assertIn("none with non-zero registers, stack, or spills; 1 zero-cost omitted", rendered_zero)
            self.assertNotIn("_GLOBAL__N__", rendered_zero)


if __name__ == "__main__":
    unittest.main()
