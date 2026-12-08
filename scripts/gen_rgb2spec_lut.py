#!/usr/bin/env python3
"""Generate Jakob & Hanika (2019) RGBSigmoidPolynomial LUT calibrated to Wyman 2013 CIE XYZ."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

LAMBDA_MIN = 380.0
LAMBDA_MAX = 720.0
LAMBDA_SPAN = 340.0
CIE_NORM = np.array(
    [LAMBDA_SPAN / 112.27017, LAMBDA_SPAN / 106.93597, LAMBDA_SPAN / 98.09272],
    dtype=np.float64,
)

XYZ_TO_RGB = np.array(
    [
        [3.240479, -1.537150, -0.498535],
        [-0.969256, 1.875991, 0.041556],
        [0.055648, -0.204043, 1.057311],
    ],
    dtype=np.float64,
)

RES = 16
B_MIN = 0.015
B_MAX = 0.998


def wyman_gaussian(x: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    t = (x - mu) * np.where(x < mu, s1, s2)
    return np.exp(-0.5 * t * t)


def eval_cie_xyz(lam: np.ndarray) -> np.ndarray:
    x = (
        1.056 * wyman_gaussian(lam, 599.8, 0.0264, 0.0323)
        + 0.362 * wyman_gaussian(lam, 442.0, 0.0624, 0.0374)
        - 0.065 * wyman_gaussian(lam, 501.1, 0.0490, 0.0382)
    )
    y = 0.821 * wyman_gaussian(lam, 568.8, 0.0213, 0.0247) + 0.286 * wyman_gaussian(
        lam, 530.9, 0.0613, 0.0322
    )
    z = 1.217 * wyman_gaussian(lam, 437.0, 0.0845, 0.0278) + 0.681 * wyman_gaussian(
        lam, 459.0, 0.0385, 0.0725
    )
    return np.maximum(0.0, np.stack([x, y, z], axis=-1))


def b_schedule(res: int = RES) -> np.ndarray:
    tz = np.linspace(0.0, 1.0, res, dtype=np.float64)
    return B_MIN + (B_MAX - B_MIN) * (tz * tz * (3.0 - 2.0 * tz))


def optimize_batch(
    target_rgb: np.ndarray, init_c: np.ndarray, basis: np.ndarray, rgb_w: np.ndarray, iters: int = 60
) -> np.ndarray:
    coeffs = init_c.copy()
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    for _ in range(iters):
        x = coeffs @ basis.T
        inv_s = 1.0 / np.sqrt(x * x + 1.0)
        s = 0.5 + 0.5 * x * inv_s
        ds_dx = 0.5 * (inv_s**3)
        pred_rgb = s @ rgb_w
        err = pred_rgb - target_rgb
        J = np.einsum("nm,mk,mc->nck", ds_dx, basis, rgb_w)
        JTJ = np.einsum("nck,ncj->nkj", J, J) + 1e-8 * eye3
        JTe = np.einsum("nck,nc->nk", J, err)
        step = np.linalg.solve(JTJ, JTe[..., None])[..., 0]
        sn = np.linalg.norm(step, axis=1, keepdims=True)
        step = np.where(sn > 6.0, step * (6.0 / np.maximum(sn, 1e-8)), step)
        coeffs -= step
        coeffs = np.clip(coeffs, -220.0, 220.0)
    return coeffs


def solve_cube(res: int = RES):
    n_quad = 128
    u = (np.arange(n_quad, dtype=np.float64) + 0.5) / n_quad
    lam = LAMBDA_MIN + u * LAMBDA_SPAN
    rgb_w = (eval_cie_xyz(lam) * CIE_NORM[None, :]) @ XYZ_TO_RGB.T / n_quad
    basis = np.stack([u * u, u, np.ones_like(u)], axis=-1)

    lin_xy = np.linspace(0.0, 1.0, res, dtype=np.float64)
    b_vals = b_schedule(res)
    xx, yy = np.meshgrid(lin_xy, lin_xy, indexing="ij")

    lut = np.zeros((3, res, res, res, 3), dtype=np.float64)
    z_mid = res // 2

    for max_ch in range(3):
        def make_slice(b_scalar: float) -> np.ndarray:
            rgb = np.zeros((res, res, 3), dtype=np.float64)
            rgb[..., max_ch] = b_scalar
            rgb[..., (max_ch + 1) % 3] = xx * b_scalar
            rgb[..., (max_ch + 2) % 3] = yy * b_scalar
            return rgb.reshape(-1, 3)

        tgt_mid = make_slice(b_vals[z_mid])
        init_mid = np.zeros((res * res, 3), dtype=np.float64)
        c_mid = optimize_batch(tgt_mid, init_mid, basis, rgb_w, iters=80)
        lut[max_ch, :, :, z_mid, :] = c_mid.reshape(res, res, 3)

        prev = c_mid
        for iz in range(z_mid + 1, res):
            prev = optimize_batch(make_slice(b_vals[iz]), prev, basis, rgb_w, iters=70)
            lut[max_ch, :, :, iz, :] = prev.reshape(res, res, 3)

        prev = c_mid
        for iz in range(z_mid - 1, -1, -1):
            prev = optimize_batch(make_slice(b_vals[iz]), prev, basis, rgb_w, iters=70)
            lut[max_ch, :, :, iz, :] = prev.reshape(res, res, 3)

    return lut, u, rgb_w


def eval_lut(lut: np.ndarray, rgb_in: np.ndarray, res: int = RES):
    rgb = np.maximum(0.0, rgb_in)
    b = rgb.max(axis=-1)
    scale = np.where(b > B_MAX, b / B_MAX, np.where(b < B_MIN, b / B_MIN, 1.0))
    safe_b = np.maximum(b, 1e-8)
    max_ch = np.argmax(rgb, axis=-1)
    rx = np.take_along_axis(rgb, ((max_ch + 1) % 3)[..., None], axis=-1)[..., 0] / safe_b
    ry = np.take_along_axis(rgb, ((max_ch + 2) % 3)[..., None], axis=-1)[..., 0] / safe_b

    t_b = np.clip((b - B_MIN) / (B_MAX - B_MIN), 0.0, 1.0)
    z = 0.5 - np.sin(np.arcsin(np.clip(1.0 - 2.0 * t_b, -1.0, 1.0)) / 3.0)
    z = np.clip(z, 0.0, 1.0)

    def idx_frac(val):
        s = np.clip(val, 0.0, 1.0) * (res - 1)
        i0 = np.minimum(res - 2, np.floor(s).astype(np.int32))
        return i0, s - i0

    ix0, fx = idx_frac(rx)
    iy0, fy = idx_frac(ry)
    iz0, fz = idx_frac(z)

    out = np.zeros_like(rgb)
    for dx in (0, 1):
        wx = fx if dx else (1.0 - fx)
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            for dz in (0, 1):
                wz = fz if dz else (1.0 - fz)
                out += (wx * wy * wz)[..., None] * lut[max_ch, ix0 + dx, iy0 + dy, iz0 + dz]
    return out, scale


def write_outputs(lut: np.ndarray, root: Path) -> None:
    flat = lut.astype(np.float32).ravel()
    total = flat.size
    header_path = root / "src" / "spectral" / "rgb2spec_lut.cuh"
    cpp_path = root / "src" / "spectral" / "rgb2spec_lut.cpp"

    header = f"""#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {{

inline constexpr uint32_t kRgb2SpecRes = {RES}u;
inline constexpr uint32_t kRgb2SpecLutFloats = {total}u;
inline constexpr float kRgb2SpecBMin = {B_MIN:.6f}f;
inline constexpr float kRgb2SpecBMax = {B_MAX:.6f}f;

extern const float kRgb2SpecLutHost[kRgb2SpecLutFloats];

}} // namespace pbrt
"""
    header_path.write_text(header, encoding="utf-8", newline="\n")

    lines = [
        '#include "spectral/rgb2spec_lut.cuh"',
        "",
        "namespace pbrt {",
        "",
        "// clang-format off",
        "const float kRgb2SpecLutHost[kRgb2SpecLutFloats] = {",
    ]
    row = []
    for v in flat:
        s = f"{float(v):.6g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        row.append(s + "f")
        if len(row) == 8:
            lines.append("    " + ", ".join(row) + ",")
            row.clear()
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.extend(["};", "// clang-format on", "", "} // namespace pbrt", ""])
    cpp_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {header_path} and {cpp_path} ({total} floats)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    lut, u, rgb_w = solve_cube(RES)
    rng = np.random.default_rng(42)
    test_rgb = np.vstack(
        [
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                    [0.5, 0.5, 0.5],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [0.72, 0.14, 0.12],
                    [0.14, 0.65, 0.16],
                    [0.25, 0.45, 0.85],
                ]
            ),
            rng.uniform(0.0, 1.0, size=(2000, 3)),
        ]
    )
    c, scale = eval_lut(lut, test_rgb, RES)
    x = c[:, 0:1] * (u * u) + c[:, 1:2] * u + c[:, 2:3]
    s = (0.5 + x / (2.0 * np.sqrt(x * x + 1.0))) * scale[:, None]
    rec = s @ rgb_w
    err = np.abs(rec - test_rgb)
    print(
        f"Round-trip: mean_mae={err.mean():.6f} p95={np.percentile(err, 95):.6f} max={err.max():.6f}"
    )
    for i in range(12):
        print(
            f"  target={np.round(test_rgb[i], 3)} -> rec={np.round(rec[i], 4)} err={np.round(err[i], 4)}"
        )

    if args.write:
        write_outputs(lut, args.root)


if __name__ == "__main__":
    main()
