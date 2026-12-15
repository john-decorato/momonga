#!/usr/bin/env python3
"""Unit and synthetic end-to-end tests for scripts/visual_regression.py and tests/regression_matrix.json."""

from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import visual_regression as vr


def _write_synthetic_png(path: Path, arr_float01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(arr_float01 * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _make_pattern_image(w: int, h: int, bias_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    xs = np.linspace(0.15, 0.85, w, dtype=np.float32)
    ys = np.linspace(0.15, 0.85, h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    checker = (((np.floor(gx * 8.0) + np.floor(gy * 8.0)) % 2) * 0.15).astype(np.float32)
    r = np.clip(gx * 0.7 + checker + bias_rgb[0], 0.0, 1.0)
    g = np.clip(gy * 0.7 + checker + bias_rgb[1], 0.0, 1.0)
    b = np.clip(0.5 * (1.0 - gx) + 0.3 * gy + bias_rgb[2], 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _sample_stats(*, max_lum: float = 0.9, mean_lum: float = 0.4, nan_px: int = 0, inf_px: int = 0) -> dict[str, Any]:
    return {
        "width": 64,
        "height": 64,
        "is_hdr": False,
        "layer": "rgb",
        "available_layers": ["rgb"],
        "luminance": {
            "min": 0.0,
            "max": max_lum,
            "mean": mean_lum,
            "median": mean_lum,
            "p95": max_lum,
            "p99": max_lum,
        },
        "channel_means": [mean_lum, mean_lum, mean_lum],
        "defects": {
            "nan_pixels": nan_px,
            "inf_pixels": inf_px,
            "negative_pixels": 0,
            "clipped_white_pct": 0.0,
            "firefly_pixels": 0,
            "top_fireflies": [],
        },
    }


def _sample_diff(
    *,
    rmse: float = 0.002,
    psnr_db: float = 54.0,
    ssim: float = 0.999,
    signed_rgb: list[float] | None = None,
) -> dict[str, Any]:
    srgb = signed_rgb if signed_rgb is not None else [0.0005, -0.0004, 0.0002]
    return {
        "width": 64,
        "height": 64,
        "rmse": rmse,
        "mae": rmse * 0.8,
        "psnr_db": psnr_db,
        "ssim": ssim,
        "signed_mean_diff_rgb": srgb,
        "signed_mean_diff_lum": round(0.2126 * srgb[0] + 0.7152 * srgb[1] + 0.0722 * srgb[2], 6),
        "perceptual_srgb_mae": rmse * 0.8,
        "perceptual_srgb_p95": rmse * 1.5,
        "max_abs_diff": rmse * 3.0,
    }


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = vr.main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


class TestManifestValidation(unittest.TestCase):
    def test_real_manifest_loads_and_validates(self) -> None:
        manifest = vr.load_manifest(vr.DEFAULT_MANIFEST, validate_flags=True)
        self.assertEqual(manifest["schema_version"], 1)
        parity_names = {p["name"] for p in manifest["parity_pairs"]}
        golden_names = {g["name"] for g in manifest["golden_scenes"]}
        self.assertIn("cornell_optix_vs_cwbvh", parity_names)
        self.assertIn("showcase_optix_vs_cwbvh", parity_names)
        self.assertIn("cornell_rgb_vs_spectral", parity_names)
        self.assertIn("materials_rgb_vs_spectral", parity_names)
        for req in ("cornell", "materials", "volumes", "many_lights", "showcase"):
            self.assertIn(req, golden_names)

    def test_schema_rejects_bad_manifest_variants(self) -> None:
        base = vr.load_manifest(vr.DEFAULT_MANIFEST)

        bad_ver = copy.deepcopy(base)
        bad_ver["schema_version"] = 2
        self.assertTrue(vr.validate_manifest_schema(bad_ver))

        dup_name = copy.deepcopy(base)
        dup_name["parity_pairs"].append(copy.deepcopy(dup_name["parity_pairs"][0]))
        errs = vr.validate_manifest_schema(dup_name)
        self.assertTrue(any("duplicate case" in e for e in errs))

        both_scene_file = copy.deepcopy(base)
        both_scene_file["golden_scenes"][0]["file"] = "assets/samples/cornell_sample.pbrt"
        errs = vr.validate_manifest_schema(both_scene_file)
        self.assertTrue(any("exactly one of 'scene' or 'file'" in e for e in errs))

        bool_width = copy.deepcopy(base)
        bool_width["golden_scenes"][0]["width"] = True
        errs = vr.validate_manifest_schema(bool_width)
        self.assertTrue(any(".width must be a positive integer" in e for e in errs))

        missing_bias = copy.deepcopy(base)
        del missing_bias["parity_pairs"][0]["thresholds"]["max_abs_mean_bias"]
        errs = vr.validate_manifest_schema(missing_bias)
        self.assertTrue(any("max_abs_mean_bias" in e for e in errs))

        bad_ssim = copy.deepcopy(base)
        bad_ssim["golden_scenes"][0]["thresholds"]["min_ssim"] = 1.2
        errs = vr.validate_manifest_schema(bad_ssim)
        self.assertTrue(any("min_ssim must be in [-1, 1]" in e for e in errs))

        bad_trials = copy.deepcopy(base)
        bad_trials["golden_scenes"][0]["bench_trials"] = 0
        errs = vr.validate_manifest_schema(bad_trials)
        self.assertTrue(any("bench_trials" in e for e in errs))

    def test_select_cases_filtering_and_unknown_rejection(self) -> None:
        manifest = vr.load_manifest(vr.DEFAULT_MANIFEST)
        golden = manifest["golden_scenes"]
        self.assertEqual(len(vr.select_cases(golden, None)), len(golden))
        picked = vr.select_cases(golden, ["showcase,cornell", "cornell"])
        self.assertEqual([c["name"] for c in picked], ["showcase", "cornell"])
        with self.assertRaises(ValueError):
            vr.select_cases(golden, ["does_not_exist"])


class TestCliFlagVerification(unittest.TestCase):
    def test_extract_flags_and_builtin_scenes_from_cpp(self) -> None:
        flags = vr.extract_cli_flags_from_main_cpp(vr.DEFAULT_MAIN_CPP)
        self.assertGreater(len(flags), 100)
        self.assertEqual(flags["--backend"], "<name>")
        self.assertEqual(flags["--spectral"], "<0|1>")
        self.assertEqual(flags["--sort-rays"], "<0|1>")
        self.assertEqual(flags["--bvh-builder"], "<name>")
        self.assertEqual(flags["--headless"], "")
        self.assertIn("-h", flags)
        self.assertIn("--lens", flags)
        self.assertIn("--restir-spatial-samples", flags)

        scenes = vr.extract_builtin_scenes_from_header(vr.DEFAULT_BUILTIN_SCENES_HPP)
        for name in ("cornell", "materials", "many_lights", "volumes", "showcase"):
            self.assertIn(name, scenes)

    def test_real_manifest_has_zero_cli_flag_errors(self) -> None:
        manifest = vr.load_manifest(vr.DEFAULT_MANIFEST)
        errors = vr.validate_manifest_flags(manifest)
        self.assertEqual(errors, [])

    def test_validate_cli_arg_list_catches_invalid_and_reserved_flags(self) -> None:
        flags = vr.extract_cli_flags_from_main_cpp(vr.DEFAULT_MAIN_CPP)

        self.assertEqual(
            vr.validate_cli_arg_list(
                ["--backend", "optix", "--denoise", "0", "--max-diffuse-depth", "-1", "--physical-sky"],
                flags,
                context="ok",
            ),
            [],
        )
        # Optional [0|1] flag works with and without value
        self.assertEqual(
            vr.validate_cli_arg_list(["--adaptive-subdiv", "--denoise", "0"], flags, context="opt0"),
            [],
        )
        self.assertEqual(
            vr.validate_cli_arg_list(["--adaptive-subdiv", "1", "--denoise", "0"], flags, context="opt1"),
            [],
        )

        # Unknown flag rejected
        errs_unknown = vr.validate_cli_arg_list(["--tier1", "1"], flags, context="bad")
        self.assertTrue(any("unknown momonga CLI flag '--tier1'" in e for e in errs_unknown))

        # Reserved flag rejected in case args
        errs_res = vr.validate_cli_arg_list(["--output", "foo.png"], flags, context="res")
        self.assertTrue(any("runner-managed" in e for e in errs_res))

        # Missing required value rejected
        errs_missing = vr.validate_cli_arg_list(["--backend"], flags, context="miss")
        self.assertTrue(any("requires value" in e for e in errs_missing))

        errs_flag_as_val = vr.validate_cli_arg_list(["--backend", "--denoise", "0"], flags, context="miss2")
        self.assertTrue(any("missing value" in e for e in errs_flag_as_val))

    def test_validate_manifest_flags_rejects_bad_scene(self) -> None:
        manifest = copy.deepcopy(vr.load_manifest(vr.DEFAULT_MANIFEST))
        manifest["golden_scenes"][0]["scene"] = "not_a_real_scene"
        errs = vr.validate_manifest_flags(manifest)
        self.assertTrue(any("not_a_real_scene" in e for e in errs))


class TestDryRunCommands(unittest.TestCase):
    def test_list_json(self) -> None:
        rc, out, err = _run_cli(["list", "--validate-flags", "--json"])
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertEqual(data["schema_version"], 1)
        self.assertGreaterEqual(len(data["parity_pairs"]), 5)
        self.assertEqual(len(data["golden_scenes"]), 5)

    def test_parity_dry_run_command_generation(self) -> None:
        rc, out, err = _run_cli(
            [
                "parity",
                "--case",
                "cornell_optix_vs_cwbvh",
                "--spp-override",
                "4",
                "--exe",
                "C:/fake/momonga.exe",
                "--out-dir",
                "build/regression/test_dry_parity",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["case_count"], 1)
        case = data["cases"][0]
        self.assertEqual(case["name"], "cornell_optix_vs_cwbvh")
        self.assertIn("--headless", case["render_a_cmd"])
        self.assertIn("--spp", case["render_a_cmd"])
        spp_idx = case["render_a_cmd"].index("--spp")
        self.assertEqual(case["render_a_cmd"][spp_idx + 1], "4")
        self.assertIn("optix", case["render_a_cmd"])
        self.assertIn("cwbvh8", case["render_b_cmd"])
        self.assertIn("--exr", case["render_a_cmd"])
        self.assertIn("diff", case["diff_cmd"])
        self.assertIn("--out", case["diff_cmd"])

    def test_baseline_dry_run_with_bench_splits_denoise_and_extra(self) -> None:
        rc, out, err = _run_cli(
            [
                "baseline",
                "--case",
                "many_lights",
                "--tag",
                "v1.0-test",
                "--with-bench",
                "--exe",
                "C:/fake/momonga.exe",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["dry_run"])
        self.assertTrue(data["with_bench"])
        self.assertIn("build/regression/baselines/v1.0-test", data["out_dir"])
        case = data["cases"][0]
        bcmd = case["bench_cmd"]
        self.assertIsNotNone(bcmd)
        self.assertIn("bench", bcmd)
        self.assertIn("--trials", bcmd)
        self.assertEqual(bcmd[bcmd.index("--denoise") + 1], "0")
        extra_args = [tok for tok in bcmd if tok.startswith("--extra=")]
        self.assertEqual(len(extra_args), 1)
        self.assertIn("--restir 1", extra_args[0])
        self.assertNotIn("--denoise", extra_args[0])

    def test_compare_dry_run_with_bench(self) -> None:
        rc, out, err = _run_cli(
            [
                "compare",
                "--baseline",
                "build/regression/baselines/nonexistent_tag",
                "--case",
                "cornell",
                "--with-bench",
                "--exe",
                "C:/fake/momonga.exe",
                "--dry-run",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["dry_run"])
        self.assertFalse(data["baseline_exists"])
        case = data["cases"][0]
        self.assertIn("--compare", case["bench_cmd"])
        self.assertIn("--max-regression-pct", case["bench_cmd"])

    def test_baseline_rejects_path_traversal_tag(self) -> None:
        rc, _out, err = _run_cli(["baseline", "--tag", "../escape", "--dry-run"])
        self.assertNotEqual(rc, 0)
        self.assertIn("Invalid baseline tag", err)


class TestThresholdGating(unittest.TestCase):
    def setUp(self) -> None:
        self.thresholds = {
            "max_rmse": 0.02,
            "min_psnr": 34.0,
            "min_ssim": 0.98,
            "max_abs_mean_bias": 0.005,
            "allow_nan": False,
        }

    def test_passing_metrics_pass(self) -> None:
        res = vr.evaluate_diff_thresholds(
            _sample_diff(rmse=0.005, psnr_db=46.0, ssim=0.995, signed_rgb=[0.001, -0.002, 0.0005]),
            self.thresholds,
            stats_a=_sample_stats(),
            stats_b=_sample_stats(),
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["failures"], [])
        self.assertAlmostEqual(res["metrics"]["max_abs_mean_bias"], 0.002, places=6)

    def test_rmse_psnr_ssim_violations_fail(self) -> None:
        res = vr.evaluate_diff_thresholds(
            _sample_diff(rmse=0.04, psnr_db=28.0, ssim=0.91, signed_rgb=[0.0, 0.0, 0.0]),
            self.thresholds,
            stats_a=_sample_stats(),
            stats_b=_sample_stats(),
        )
        self.assertFalse(res["passed"])
        joined = "\n".join(res["failures"])
        self.assertIn("RMSE", joined)
        self.assertIn("PSNR", joined)
        self.assertIn("SSIM", joined)

    def test_per_channel_signed_mean_bias_rejection(self) -> None:
        # Chroma shift where luminance bias nearly cancels (+0.02 R, -0.006 G) must still fail per-channel bias gate.
        res = vr.evaluate_diff_thresholds(
            _sample_diff(rmse=0.01, psnr_db=40.0, ssim=0.99, signed_rgb=[0.02, -0.006, 0.0]),
            self.thresholds,
            stats_a=_sample_stats(),
            stats_b=_sample_stats(),
        )
        self.assertFalse(res["passed"])
        self.assertTrue(any("signed mean bias" in f for f in res["failures"]))
        self.assertAlmostEqual(res["metrics"]["max_abs_mean_bias"], 0.02, places=6)

    def test_nan_and_inf_rejection_on_png_and_exr(self) -> None:
        res_nan = vr.evaluate_diff_thresholds(
            _sample_diff(),
            self.thresholds,
            stats_a=_sample_stats(nan_px=3),
            stats_b=_sample_stats(),
        )
        self.assertFalse(res_nan["passed"])
        self.assertTrue(any("NaN" in f for f in res_nan["failures"]))

        res_exr_inf = vr.evaluate_diff_thresholds(
            _sample_diff(),
            self.thresholds,
            stats_a=_sample_stats(),
            stats_b=_sample_stats(),
            exr_stats_b=_sample_stats(inf_px=2),
        )
        self.assertFalse(res_exr_inf["passed"])
        self.assertTrue(any("Inf" in f for f in res_exr_inf["failures"]))

    def test_all_black_rejection_even_when_rmse_is_zero(self) -> None:
        res = vr.evaluate_diff_thresholds(
            _sample_diff(rmse=0.0, psnr_db=120.0, ssim=1.0, signed_rgb=[0.0, 0.0, 0.0]),
            self.thresholds,
            stats_a=_sample_stats(max_lum=0.0, mean_lum=0.0),
            stats_b=_sample_stats(max_lum=0.0, mean_lum=0.0),
        )
        self.assertFalse(res["passed"])
        self.assertGreaterEqual(sum("all-black" in f for f in res["failures"]), 2)

        allow_black_th = {**self.thresholds, "allow_black": True}
        res_ok = vr.evaluate_diff_thresholds(
            _sample_diff(rmse=0.0, psnr_db=120.0, ssim=1.0, signed_rgb=[0.0, 0.0, 0.0]),
            allow_black_th,
            stats_a=_sample_stats(max_lum=0.0, mean_lum=0.0),
            stats_b=_sample_stats(max_lum=0.0, mean_lum=0.0),
        )
        self.assertTrue(res_ok["passed"])

    def test_perf_regression_gating(self) -> None:
        base = {"parsed": True, "mrays_per_sec": 100.0, "gpu_ms": 50.0}
        ok_cur = {"parsed": True, "mrays_per_sec": 95.0, "gpu_ms": 52.5}
        slow_cur = {"parsed": True, "mrays_per_sec": 88.0, "gpu_ms": 56.8}
        fast_cur = {"parsed": True, "mrays_per_sec": 112.0, "gpu_ms": 44.6}

        r_ok = vr.evaluate_perf_regression(base, ok_cur, max_regression_pct=8.0)
        self.assertTrue(r_ok["passed"])
        self.assertAlmostEqual(r_ok["mrays_delta_pct"], -5.0, places=2)

        r_slow = vr.evaluate_perf_regression(base, slow_cur, max_regression_pct=8.0)
        self.assertFalse(r_slow["passed"])
        self.assertAlmostEqual(r_slow["mrays_delta_pct"], -12.0, places=2)
        self.assertTrue(any("regressed" in f for f in r_slow["failures"]))

        r_fast = vr.evaluate_perf_regression(base, fast_cur, max_regression_pct=8.0)
        self.assertTrue(r_fast["passed"])
        self.assertGreater(r_fast["mrays_delta_pct"], 0.0)

        r_unparsed = vr.evaluate_perf_regression(base, {"parsed": False}, max_regression_pct=8.0)
        self.assertFalse(r_unparsed["passed"])

    def test_rank_compare_results_orders_worst_regressed_first(self) -> None:
        results = [
            {
                "name": "scene_good",
                "passed": True,
                "thresholds": {"max_rmse": 0.02, "min_ssim": 0.98},
                "metrics": {"rmse": 0.001, "psnr_db": 60.0, "ssim": 0.999, "max_abs_mean_bias": 0.0001},
                "failures": [],
            },
            {
                "name": "scene_mild_fail",
                "passed": False,
                "thresholds": {"max_rmse": 0.02, "min_ssim": 0.98},
                "metrics": {"rmse": 0.03, "psnr_db": 30.5, "ssim": 0.96, "max_abs_mean_bias": 0.004},
                "failures": ["RMSE too high"],
            },
            {
                "name": "scene_severe_fail",
                "passed": False,
                "thresholds": {"max_rmse": 0.02, "min_ssim": 0.98},
                "metrics": {"rmse": 0.12, "psnr_db": 18.4, "ssim": 0.72, "max_abs_mean_bias": 0.05},
                "failures": ["RMSE too high", "SSIM too low"],
            },
        ]
        ranking = vr.rank_compare_results(results)
        self.assertEqual([r["name"] for r in ranking], ["scene_severe_fail", "scene_mild_fail", "scene_good"])
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3])


class TestSyntheticWorkflowAndContactSheets(unittest.TestCase):
    def test_contact_sheet_generation_with_synthetic_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ref_a = tdir / "a.png"
            tst_a = tdir / "b.png"
            ref_b = tdir / "c.png"
            tst_b = tdir / "d.png"
            hmap_a = tdir / "hmap_a.png"
            hmap_b = tdir / "hmap_b.png"

            _write_synthetic_png(ref_a, _make_pattern_image(96, 64))
            _write_synthetic_png(tst_a, _make_pattern_image(96, 64, bias_rgb=(0.004, 0.0, 0.0)))
            _write_synthetic_png(ref_b, _make_pattern_image(80, 80))
            _write_synthetic_png(tst_b, _make_pattern_image(80, 80, bias_rgb=(0.12, -0.05, 0.0)))

            for r, t, h in ((ref_a, tst_a, hmap_a), (ref_b, tst_b, hmap_b)):
                proc = subprocess.run(
                    vr.build_inspector_diff_command(r, t, heatmap_out=h, gain=4.0),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                diff_json = json.loads(proc.stdout)
                self.assertIn("rmse", diff_json)
                self.assertTrue(h.exists())

            diff_sheet_path = tdir / "diff_contact.png"
            diff_info = vr.build_diff_contact_sheet(
                [
                    {
                        "name": "pair_pass",
                        "passed": True,
                        "heatmap_path": hmap_a,
                        "summary_line": "[PASS] pair_pass RMSE=0.004",
                    },
                    {
                        "name": "pair_fail",
                        "passed": False,
                        "heatmap_path": hmap_b,
                        "summary_line": "[FAIL] pair_fail RMSE=0.090",
                    },
                ],
                diff_sheet_path,
                title="Synthetic Parity Contact Sheet",
            )
            self.assertTrue(diff_sheet_path.exists())
            self.assertEqual(diff_info["row_count"], 2)
            with Image.open(diff_sheet_path) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.size, (diff_info["width"], diff_info["height"]))
                self.assertGreater(im.width, 400)
                self.assertGreater(im.height, 200)
                arr = np.asarray(im)
                self.assertGreater(float(np.std(arr)), 10.0)

            base_sheet_path = tdir / "base_contact.png"
            base_info = vr.build_baseline_contact_sheet(
                [
                    {"name": "cornell", "passed": True, "image_path": ref_a, "summary_line": "[OK] cornell"},
                    {"name": "showcase", "passed": True, "image_path": ref_b, "summary_line": "[OK] showcase"},
                ],
                base_sheet_path,
                title="Synthetic Baseline Contact Sheet",
            )
            self.assertTrue(base_sheet_path.exists())
            self.assertEqual(base_info["tile_count"], 2)
            with Image.open(base_sheet_path) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.width, 600)

    def test_end_to_end_parity_pass_fail_and_all_black_with_real_inspector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_exe = tdir / "momonga.exe"
            fake_exe.write_bytes(b"stub")

            manifest = {
                "schema_version": 1,
                "parity_pairs": [
                    {
                        "name": "pair_ok",
                        "scene": "cornell",
                        "width": 64,
                        "height": 64,
                        "spp": 4,
                        "a_args": ["--backend", "optix", "--denoise", "0"],
                        "b_args": ["--backend", "cwbvh8", "--denoise", "0"],
                        "thresholds": {
                            "max_rmse": 0.02,
                            "min_psnr": 34.0,
                            "min_ssim": 0.98,
                            "max_abs_mean_bias": 0.01,
                            "allow_nan": False,
                        },
                    },
                    {
                        "name": "pair_biased",
                        "scene": "cornell",
                        "width": 64,
                        "height": 64,
                        "spp": 4,
                        "a_args": ["--backend", "optix", "--denoise", "0"],
                        "b_args": ["--backend", "cwbvh8", "--denoise", "0"],
                        "thresholds": {
                            "max_rmse": 0.02,
                            "min_psnr": 34.0,
                            "min_ssim": 0.98,
                            "max_abs_mean_bias": 0.005,
                            "allow_nan": False,
                        },
                    },
                    {
                        "name": "pair_black",
                        "scene": "cornell",
                        "width": 64,
                        "height": 64,
                        "spp": 4,
                        "a_args": ["--backend", "optix", "--denoise", "0"],
                        "b_args": ["--backend", "cwbvh8", "--denoise", "0"],
                        "thresholds": {
                            "max_rmse": 0.02,
                            "min_psnr": 34.0,
                            "min_ssim": 0.98,
                            "max_abs_mean_bias": 0.005,
                            "allow_nan": False,
                        },
                    },
                ],
                "golden_scenes": [],
            }
            manifest_path = tdir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            def fake_render(cmd: list[str], cwd: Path = vr.REPO_ROOT) -> dict[str, Any]:
                out_png = Path(cmd[cmd.index("--output") + 1])
                stem = out_png.stem
                if stem.startswith("pair_black"):
                    arr = np.zeros((64, 64, 3), dtype=np.float32)
                elif stem == "pair_biased_b":
                    arr = _make_pattern_image(64, 64, bias_rgb=(0.08, 0.0, 0.0))
                else:
                    arr = _make_pattern_image(64, 64)
                _write_synthetic_png(out_png, arr)
                return {"command": cmd, "exit_code": 0, "wall_ms": 12.0, "telemetry": {}, "stdout": "", "stderr": ""}

            with mock.patch.object(vr, "_run_momonga_render", side_effect=fake_render):
                # Passing pair only -> exit 0
                out_ok = tdir / "out_ok"
                rc_ok, stdout_ok, err_ok = _run_cli(
                    [
                        "parity",
                        "--manifest",
                        str(manifest_path),
                        "--case",
                        "pair_ok",
                        "--exe",
                        str(fake_exe),
                        "--out-dir",
                        str(out_ok),
                        "--no-exr",
                        "--json",
                    ]
                )
                self.assertEqual(rc_ok, 0, err_ok)
                rep_ok = json.loads(stdout_ok)
                self.assertTrue(rep_ok["ok"])
                self.assertTrue((out_ok / "parity_contact_sheet.png").exists())
                self.assertTrue((out_ok / "parity_report.json").exists())

                # All 3 pairs -> exit 1 due to biased + all-black
                out_all = tdir / "out_all"
                rc_all, stdout_all, _err_all = _run_cli(
                    [
                        "parity",
                        "--manifest",
                        str(manifest_path),
                        "--exe",
                        str(fake_exe),
                        "--out-dir",
                        str(out_all),
                        "--no-exr",
                        "--json",
                    ]
                )
                self.assertEqual(rc_all, 1)
                rep_all = json.loads(stdout_all)
                self.assertFalse(rep_all["ok"])
                self.assertEqual(rep_all["summary"], {"total": 3, "passed": 1, "failed": 2})
                by_name = {r["name"]: r for r in rep_all["results"]}
                self.assertTrue(by_name["pair_ok"]["passed"])
                self.assertFalse(by_name["pair_biased"]["passed"])
                self.assertFalse(by_name["pair_black"]["passed"])
                self.assertTrue(any("all-black" in f for f in by_name["pair_black"]["failures"]))
                self.assertTrue((out_all / "parity_contact_sheet.png").exists())

    def test_end_to_end_baseline_and_compare_with_perf_and_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_exe = tdir / "momonga.exe"
            fake_exe.write_bytes(b"stub")

            manifest = {
                "schema_version": 1,
                "parity_pairs": [],
                "golden_scenes": [
                    {
                        "name": "cornell",
                        "scene": "cornell",
                        "width": 64,
                        "height": 64,
                        "spp": 4,
                        "extra_args": ["--backend", "optix", "--denoise", "0"],
                        "thresholds": {
                            "max_rmse": 0.02,
                            "min_psnr": 34.0,
                            "min_ssim": 0.98,
                            "max_abs_mean_bias": 0.01,
                            "allow_nan": False,
                        },
                        "bench_trials": 3,
                        "max_perf_regression_pct": 8.0,
                    },
                    {
                        "name": "materials",
                        "scene": "materials",
                        "width": 64,
                        "height": 64,
                        "spp": 4,
                        "extra_args": ["--backend", "optix", "--denoise", "0"],
                        "thresholds": {
                            "max_rmse": 0.02,
                            "min_psnr": 34.0,
                            "min_ssim": 0.98,
                            "max_abs_mean_bias": 0.01,
                            "allow_nan": False,
                        },
                        "bench_trials": 3,
                        "max_perf_regression_pct": 8.0,
                    },
                ],
            }
            manifest_path = tdir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            state = {"mode": "baseline"}
            real_run_json = vr._run_json_subprocess

            def fake_render(cmd: list[str], cwd: Path = vr.REPO_ROOT) -> dict[str, Any]:
                out_png = Path(cmd[cmd.index("--output") + 1])
                scene_name = out_png.stem
                if state["mode"] == "compare_regressed" and scene_name == "materials":
                    arr = _make_pattern_image(64, 64, bias_rgb=(0.15, -0.05, 0.0))
                else:
                    arr = _make_pattern_image(64, 64)
                _write_synthetic_png(out_png, arr)
                return {"command": cmd, "exit_code": 0, "wall_ms": 10.0, "telemetry": {}, "stdout": "", "stderr": ""}

            def fake_json_subproc(cmd: list[str], cwd: Path = vr.REPO_ROOT) -> tuple[int, dict[str, Any]]:
                # Let real render_inspector.py execute; mock gpu_profiler.py bench only
                if len(cmd) >= 3 and Path(cmd[1]).name == "gpu_profiler.py":
                    sc = cmd[cmd.index("--scene") + 1]
                    mrays = 120.0
                    if state["mode"] == "compare_regressed" and sc == "cornell":
                        mrays = 95.0  # -20.8% perf regression
                    payload = {
                        "parsed": True,
                        "scene": sc,
                        "mrays_per_sec": mrays,
                        "gpu_ms": round(1000.0 / mrays, 2),
                        "trials": [{"trial": 1, "mrays_per_sec": mrays}],
                    }
                    if "--save-baseline" in cmd:
                        bp = Path(cmd[cmd.index("--save-baseline") + 1])
                        bp.parent.mkdir(parents=True, exist_ok=True)
                        bp.write_text(json.dumps(payload), encoding="utf-8")
                    if "--out" in cmd:
                        op = Path(cmd[cmd.index("--out") + 1])
                        op.parent.mkdir(parents=True, exist_ok=True)
                        op.write_text(json.dumps(payload), encoding="utf-8")
                    return 0, payload
                return real_run_json(cmd, cwd=cwd)

            base_dir = tdir / "baseline_v1"
            cmp_ok_dir = tdir / "compare_ok"
            cmp_bad_dir = tdir / "compare_bad"

            with (
                mock.patch.object(vr, "_run_momonga_render", side_effect=fake_render),
                mock.patch.object(vr, "_run_json_subprocess", side_effect=fake_json_subproc),
            ):
                # 1. Capture baseline with bench
                rc_b, out_b, err_b = _run_cli(
                    [
                        "baseline",
                        "--manifest",
                        str(manifest_path),
                        "--out-dir",
                        str(base_dir),
                        "--exe",
                        str(fake_exe),
                        "--with-bench",
                        "--no-exr",
                        "--json",
                    ]
                )
                self.assertEqual(rc_b, 0, err_b)
                b_doc = json.loads(out_b)
                self.assertTrue(b_doc["ok"])
                self.assertTrue((base_dir / "baseline.json").exists())
                self.assertTrue((base_dir / "baseline_contact_sheet.png").exists())
                self.assertTrue((base_dir / "bench" / "cornell_bench.json").exists())

                # 2. Compare identical -> PASS
                state["mode"] = "compare_ok"
                rc_c1, out_c1, err_c1 = _run_cli(
                    [
                        "compare",
                        "--manifest",
                        str(manifest_path),
                        "--baseline",
                        str(base_dir),
                        "--out-dir",
                        str(cmp_ok_dir),
                        "--exe",
                        str(fake_exe),
                        "--with-bench",
                        "--no-exr",
                        "--json",
                    ]
                )
                self.assertEqual(rc_c1, 0, err_c1)
                c1_doc = json.loads(out_c1)
                self.assertTrue(c1_doc["ok"])
                self.assertTrue((cmp_ok_dir / "compare_contact_sheet.png").exists())

                # 3. Compare regressed (materials visual fail + cornell perf fail) -> FAIL
                state["mode"] = "compare_regressed"
                rc_c2, out_c2, _err_c2 = _run_cli(
                    [
                        "compare",
                        "--manifest",
                        str(manifest_path),
                        "--baseline",
                        str(base_dir),
                        "--out-dir",
                        str(cmp_bad_dir),
                        "--exe",
                        str(fake_exe),
                        "--with-bench",
                        "--no-exr",
                        "--json",
                    ]
                )
                self.assertEqual(rc_c2, 1)
                c2_doc = json.loads(out_c2)
                self.assertFalse(c2_doc["ok"])
                self.assertEqual(c2_doc["summary"], {"total": 2, "passed": 0, "failed": 2})
                # materials has higher severity (~5.5x RMSE + bias) than cornell (~2.6x perf), ranked #1
                self.assertEqual(c2_doc["ranking"][0]["name"], "materials")
                self.assertEqual(c2_doc["ranking"][1]["name"], "cornell")
                self.assertTrue(any("regressed" in f for f in c2_doc["ranking"][1]["failures"]))
                self.assertTrue((cmp_bad_dir / "compare_contact_sheet.png").exists())


if __name__ == "__main__":
    unittest.main()
