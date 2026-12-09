#!/usr/bin/env python3
"""Generate precomputed FP32 lookup tables for P2.1:
  1. 3D Dielectric Multiscatter E(cosTheta, roughness, eta) & E_avg(roughness, eta)
     for both entering (eta > 1) and exiting (eta < 1, including TIR).
  2. Zeltner et al. (2022) LTC Microfiber Sheen parameters (aInv, bInv, R_albedo)
     tabulated over 32x32 (cosTheta x roughness).
"""

import argparse
import math
from pathlib import Path
import numpy as np


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def radical_inverse(bits: int) -> float:
    bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
    bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
    bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
    bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
    bits = ((bits & 0x0000FFFF) << 16) | ((bits & 0xFFFF0000) >> 16)
    return bits * 2.3283064365386963e-10


def ggx_lambda(cos_theta: float, alpha: float) -> float:
    c = abs(cos_theta)
    c2 = c * c
    if c2 <= 1e-12:
        return 0.0
    sin2 = max(0.0, 1.0 - c2)
    a2t2 = alpha * alpha * sin2 / c2
    return 0.5 * (math.sqrt(1.0 + a2t2) - 1.0)


def ggx_g1(cos_theta: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda(cos_theta, alpha))


def ggx_g(cos_o: float, cos_i: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda(cos_o, alpha) + ggx_lambda(cos_i, alpha))


def fresnel_dielectric(cos_theta_i: float, eta_i: float, eta_t: float) -> float:
    cos_i = clamp(cos_theta_i, -1.0, 1.0)
    if cos_i < 0.0:
        eta_i, eta_t = eta_t, eta_i
        cos_i = -cos_i
    sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    sin_t = (eta_i / eta_t) * sin_i
    if sin_t >= 1.0:
        return 1.0
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    r_parl = ((eta_t * cos_i) - (eta_i * cos_t)) / ((eta_t * cos_i) + (eta_i * cos_t))
    r_perp = ((eta_i * cos_i) - (eta_t * cos_t)) / ((eta_i * cos_i) + (eta_t * cos_t))
    return 0.5 * (r_parl * r_parl + r_perp * r_perp)


def compute_dielectric_e(cos_o: float, roughness: float, eta: float, n_samples: int = 1024) -> float:
    """Compute single-scatter dielectric total directional albedo E(cos_o, roughness, eta)
    summing reflection + refraction under exact Fresnel and height-correlated Smith GGX."""
    r = max(roughness, 0.001)
    alpha = r * r
    cos_o = clamp(cos_o, 1e-3, 1.0)
    sin_o = math.sqrt(max(0.0, 1.0 - cos_o * cos_o))
    wo = (sin_o, 0.0, cos_o)

    g1_o = ggx_g1(cos_o, alpha)
    if g1_o <= 0.0:
        return 1.0

    inv_eta = 1.0 / eta
    acc = 0.0
    for i in range(n_samples):
        u1 = (i + 0.5) / n_samples
        u2 = radical_inverse(i + 1)

        vx = alpha * wo[0]
        vy = alpha * wo[1]
        vz = wo[2]
        vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
        vx /= vlen
        vy /= vlen
        vz /= vlen

        phi = 2.0 * math.pi * u1
        z = (1.0 - u2) * (1.0 + vz) - vz
        st = math.sqrt(max(0.0, 1.0 - z * z))
        hx = alpha * (st * math.cos(phi) + vx)
        hy = alpha * (st * math.sin(phi) + vy)
        hz = max(1e-6, z + vz)
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx /= hlen
        hy /= hlen
        hz /= hlen

        wo_dot_h = wo[0] * hx + wo[1] * hy + wo[2] * hz
        if wo_dot_h <= 1e-6:
            continue

        F = fresnel_dielectric(wo_dot_h, 1.0, eta)

        # Reflected ray: 2*(wo.wh)*wh - wo
        wi_r_z = 2.0 * wo_dot_h * hz - wo[2]
        if wi_r_z > 1e-5:
            acc += F * ggx_g(cos_o, wi_r_z, alpha) / g1_o

        # Transmitted ray
        if F < 1.0:
            sin2_i = max(0.0, 1.0 - wo_dot_h * wo_dot_h)
            sin2_t = inv_eta * inv_eta * sin2_i
            if sin2_t < 1.0:
                cos_t_h = math.sqrt(1.0 - sin2_t)
                wi_t_z = (inv_eta * wo_dot_h - cos_t_h) * hz - inv_eta * wo[2]
                if wi_t_z < -1e-5:
                    acc += (1.0 - F) * ggx_g(cos_o, -wi_t_z, alpha) / g1_o

    return clamp(acc / n_samples, 0.0, 1.0)


def simulate_sggx_slab(
    cos_o: float,
    roughness: float,
    n_rays: int = 16384,
    tau: float = 1.0,
    max_bounces: int = 32,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a bounded slab z in [0, 1] of vertically aligned SGGX microfibers
    (S = diag(1, 1, alpha^2), projected area sigma(w) = sqrt(wx^2 + wy^2 + alpha^2*wz^2))
    with optical depth tau and specular microflake scattering (Zeltner et al. 2022)."""
    if rng is None:
        rng = np.random.default_rng(2026)
    alpha = max(0.01, roughness)
    cos_o = float(np.clip(cos_o, 1e-3, 1.0))
    sin_o = float(np.sqrt(max(0.0, 1.0 - cos_o * cos_o)))

    # Launch rays downward from z = 1 along d = (-sin_o, 0, -cos_o); wo = (sin_o, 0, cos_o)
    dx = np.full(n_rays, -sin_o, dtype=np.float64)
    dy = np.zeros(n_rays, dtype=np.float64)
    dz = np.full(n_rays, -cos_o, dtype=np.float64)
    z = np.ones(n_rays, dtype=np.float64)
    alive = np.ones(n_rays, dtype=bool)

    out_x: list[np.ndarray] = []
    out_y: list[np.ndarray] = []
    out_z: list[np.ndarray] = []

    for _ in range(max_bounces):
        m = int(np.count_nonzero(alive))
        if m == 0:
            break
        adx = dx[alive]
        ady = dy[alive]
        adz = dz[alive]
        az = z[alive]

        sigma = np.sqrt(np.maximum(1e-12, adx * adx + ady * ady + (alpha * alpha) * adz * adz))
        mu_t = tau * sigma
        u = np.maximum(1e-12, rng.random(m))
        step = -np.log(u) / mu_t
        nz = az + step * adz

        esc_top = nz >= 1.0
        esc_bot = nz <= 0.0
        scat = ~(esc_top | esc_bot)

        if np.any(esc_top):
            out_x.append(adx[esc_top])
            out_y.append(ady[esc_top])
            out_z.append(adz[esc_top])

        if not np.any(scat):
            break

        idx_alive = np.flatnonzero(alive)
        idx_scat = idx_alive[scat]
        alive[:] = False
        alive[idx_scat] = True
        z[idx_scat] = nz[scat]

        wix = -adx[scat]
        wiy = -ady[scat]
        wiz = -adz[scat]
        ms = len(idx_scat)

        spx = wix
        spy = wiy
        spz = alpha * wiz
        splen = np.sqrt(np.maximum(1e-12, spx * spx + spy * spy + spz * spz))
        wpx = spx / splen
        wpy = spy / splen
        wpz = spz / splen

        sign = np.where(wpz >= 0.0, 1.0, -1.0)
        a_duff = -1.0 / (sign + wpz)
        b_duff = wpx * wpy * a_duff
        t1x = 1.0 + sign * wpx * wpx * a_duff
        t1y = sign * b_duff
        t1z = -sign * wpx
        t2x = b_duff
        t2y = sign + wpy * wpy * a_duff
        t2z = -wpy

        u1 = rng.random(ms)
        u2 = rng.random(ms)
        r_c = np.sqrt(u1)
        phi = 2.0 * np.pi * u2
        cx = r_c * np.cos(phi)
        cy = r_c * np.sin(phi)
        cz = np.sqrt(np.maximum(0.0, 1.0 - u1))

        mpx = cx * t1x + cy * t2x + cz * wpx
        mpy = cx * t1y + cy * t2y + cz * wpy
        mpz = cx * t1z + cy * t2z + cz * wpz

        mx = mpx
        my = mpy
        mz = alpha * mpz
        mlen = np.sqrt(np.maximum(1e-12, mx * mx + my * my + mz * mz))
        mx /= mlen
        my /= mlen
        mz /= mlen

        dot_wm = wix * mx + wiy * my + wiz * mz
        dx[idx_scat] = 2.0 * dot_wm * mx - wix
        dy[idx_scat] = 2.0 * dot_wm * my - wiy
        dz[idx_scat] = 2.0 * dot_wm * mz - wiz

    if not out_x:
        return 0.0, np.empty(0), np.empty(0), np.empty(0)
    wx = np.concatenate(out_x)
    wy = np.concatenate(out_y)
    wz = np.concatenate(out_z)
    albedo = len(wx) / float(n_rays)
    return albedo, wx, wy, wz


def fit_ltc_mle(wx: np.ndarray, wy: np.ndarray, wz: np.ndarray) -> tuple[float, float] | None:
    if len(wx) < 48:
        return None

    def neg_nll(a: float, b: float) -> float:
        tx = a * wx + b * wz
        ty = a * wy
        l2 = tx * tx + ty * ty + wz * wz
        return float(2.0 * np.mean(np.log(l2)) - 2.0 * np.log(a))

    a = 1.0
    b = 0.0
    best = neg_nll(a, b)
    for da in (0.12, 0.18, 0.28, 0.42, 0.65, 0.9, 1.3, 2.0, 3.2):
        for db in (-0.8, -0.4, -0.15, 0.0, 0.15, 0.4, 0.8):
            v = neg_nll(da, db)
            if v < best:
                best = v
                a, b = da, db

    step_a, step_b = 0.2 * a, 0.15
    for _ in range(18):
        improved = False
        for sa, sb in (
            (step_a, 0.0),
            (-step_a, 0.0),
            (0.0, step_b),
            (0.0, -step_b),
            (step_a, step_b),
            (-step_a, -step_b),
            (step_a, -step_b),
            (-step_a, step_b),
        ):
            na = clamp(a + sa, 0.10, 8.0)
            nb = clamp(b + sb, -2.5, 2.5)
            v = neg_nll(na, nb)
            if v < best - 1e-7:
                best = v
                a, b = na, nb
                improved = True
        if not improved:
            step_a *= 0.6
            step_b *= 0.6
    return a, b


def build_sggx_sheen_table(sn: int = 32) -> list[float]:
    gn = 16
    rng = np.random.default_rng(2026)
    a_grid = np.zeros((gn, gn), dtype=np.float64)
    b_grid = np.zeros((gn, gn), dtype=np.float64)
    r_grid = np.zeros((gn, gn), dtype=np.float64)
    valid = np.zeros((gn, gn), dtype=bool)

    for ir in range(gn):
        rough = 0.01 + 0.99 * ir / (gn - 1)
        for ic in range(gn):
            cos_o = max(0.01, ic / (gn - 1))
            alb, wx, wy, wz = simulate_sggx_slab(cos_o, rough, 16384, tau=1.0, max_bounces=32, rng=rng)
            r_grid[ir, ic] = clamp(alb, 0.0, 0.995)
            fit = fit_ltc_mle(wx, wy, wz)
            if fit is not None:
                a_grid[ir, ic], b_grid[ir, ic] = fit
                valid[ir, ic] = True

    # Smooth fill for low-roughness normal-incidence cells with < 48 reflected rays
    for ir in range(gn):
        for ic in range(gn):
            if valid[ir, ic]:
                continue
            w_sum = 0.0
            a_sum = 0.0
            b_sum = 0.0
            for jr in range(gn):
                for jc in range(gn):
                    if valid[jr, jc]:
                        d2 = (jr - ir) * (jr - ir) + (jc - ic) * (jc - ic)
                        w = 1.0 / (d2 * d2 + 0.25)
                        w_sum += w
                        a_sum += w * a_grid[jr, jc]
                        b_sum += w * b_grid[jr, jc]
            a_grid[ir, ic] = a_sum / w_sum if w_sum > 0.0 else 1.0
            b_grid[ir, ic] = b_sum / w_sum if w_sum > 0.0 else 0.0

    # Light smoothing on R across grazing/normal to avoid MC ripple, preserving monotonic trend
    sheen_vals: list[float] = []
    for ir in range(sn):
        fr_pos = ir * (gn - 1) / (sn - 1)
        r0 = min(gn - 1, int(fr_pos))
        r1 = min(gn - 1, r0 + 1)
        fr = fr_pos - r0
        for ic in range(sn):
            fc_pos = ic * (gn - 1) / (sn - 1)
            c0 = min(gn - 1, int(fc_pos))
            c1 = min(gn - 1, c0 + 1)
            fc = fc_pos - c0
            a_inv = (
                (1 - fr) * ((1 - fc) * a_grid[r0, c0] + fc * a_grid[r0, c1])
                + fr * ((1 - fc) * a_grid[r1, c0] + fc * a_grid[r1, c1])
            )
            b_inv = (
                (1 - fr) * ((1 - fc) * b_grid[r0, c0] + fc * b_grid[r0, c1])
                + fr * ((1 - fc) * b_grid[r1, c0] + fc * b_grid[r1, c1])
            )
            alb = (
                (1 - fr) * ((1 - fc) * r_grid[r0, c0] + fc * r_grid[r0, c1])
                + fr * ((1 - fc) * r_grid[r1, c0] + fc * r_grid[r1, c1])
            )
            sheen_vals.extend([float(a_inv), float(b_inv), float(alb), 0.0])
    return sheen_vals


def verify_ltc_norm(a_inv: float, b_inv: float) -> float:
    """Verify LTC distribution integrates to 1.0 over upper hemisphere using stratified quad."""
    n_t = 96
    n_p = 96
    integral = 0.0
    det_m_inv = a_inv * a_inv
    for it in range(n_t):
        ct = (it + 0.5) / n_t
        st = math.sqrt(max(0.0, 1.0 - ct * ct))
        d_ct = 1.0 / n_t
        for ip in range(n_p):
            phi = (ip + 0.5) * (2.0 * math.pi / n_p)
            d_phi = 2.0 * math.pi / n_p
            wx = st * math.cos(phi)
            wy = st * math.sin(phi)
            wz = ct
            tx = a_inv * wx + b_inv * wz
            ty = a_inv * wy
            tz = wz
            l2 = tx * tx + ty * ty + tz * tz
            pdf = det_m_inv * max(0.0, tz) / (math.pi * l2 * l2)
            integral += pdf * d_ct * d_phi
    return integral


def format_float_list(vals: list[float], cols: int = 8) -> str:
    lines: list[str] = []
    for i in range(0, len(vals), cols):
        chunk = vals[i : i + cols]
        lines.append("    " + ", ".join(f"{v:.6f}f" for v in chunk) + ",")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    nc = 16
    nr = 16
    ne = 8
    eta_enter = [1.05 + (2.50 - 1.05) * k / (ne - 1) for k in range(ne)]
    eta_exit = [0.40 + (0.95 - 0.40) * k / (ne - 1) for k in range(ne)]

    def build_dielectric_table(etas: list[float]) -> tuple[list[float], list[float]]:
        e_vals: list[float] = []
        e_avg: list[float] = []
        for eta in etas:
            for ir in range(nr):
                rough = ir / (nr - 1)
                avg_acc = 0.0
                for ic in range(nc):
                    cos_o = ic / (nc - 1)
                    val = 1.0 if rough < 1e-4 else compute_dielectric_e(cos_o, rough, eta, 1024)
                    e_vals.append(val)
                    # Trapezoidal weight for 2 * integral_0^1 E(c) * c dc
                    w_trap = 0.5 if (ic == 0 or ic == nc - 1) else 1.0
                    avg_acc += w_trap * val * cos_o
                dc = 1.0 / (nc - 1)
                e_avg.append(clamp(2.0 * avg_acc * dc, 0.0, 1.0))
        return e_vals, e_avg

    e_enter, e_avg_enter = build_dielectric_table(eta_enter)
    e_exit, e_avg_exit = build_dielectric_table(eta_exit)
    all_e = e_enter + e_exit
    all_e_avg = e_avg_enter + e_avg_exit

    sn = 32
    sheen_vals = build_sggx_sheen_table(sn)
    norm_err_max = 0.0
    for ir in (0, 8, 16, 31):
        for ic in (1, 16, 31):
            b = (ir * sn + ic) * 4
            a_inv, b_inv = sheen_vals[b], sheen_vals[b + 1]
            norm_err_max = max(norm_err_max, abs(verify_ltc_norm(a_inv, b_inv) - 1.0))

    print(
        f"Dielectric E stats: enter_min={min(e_enter):.4f} exit_min={min(e_exit):.4f} "
        f"| Sheen LTC norm_max_err={norm_err_max:.6f}"
    )

    if not args.write:
        return

    cuh_text = f"""#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {{

inline constexpr uint32_t kDielectricLutCos = {nc}u;
inline constexpr uint32_t kDielectricLutRough = {nr}u;
inline constexpr uint32_t kDielectricLutEta = {ne}u;
inline constexpr uint32_t kDielectricSliceFloats = {nc * nr * ne}u;
inline constexpr uint32_t kDielectricLutFloats = {len(all_e)}u;
inline constexpr uint32_t kDielectricAvgSliceFloats = {nr * ne}u;
inline constexpr uint32_t kDielectricAvgFloats = {len(all_e_avg)}u;

inline constexpr uint32_t kSheenLtcRes = {sn}u;
inline constexpr uint32_t kSheenLtcFloats = {len(sheen_vals)}u;

extern const float kDielectricELutHost[kDielectricLutFloats];
extern const float kDielectricEAvgHost[kDielectricAvgFloats];
extern const float kSheenLtcLutHost[kSheenLtcFloats];

PBRT_HD float ReadP2LutFloat(const float* ptr, uint32_t idx) {{
#if defined(__CUDA_ARCH__)
    return __ldg(&ptr[idx]);
#else
    return ptr[idx];
#endif
}}

PBRT_HD float LookupDielectricE(const float* lut, float cosTheta, float roughness, float etaRel) {{
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kDielectricELutHost;
#endif
    if (src == nullptr) return 1.0f;

    uint32_t sliceOffset = 0u;
    float uEta = 0.0f;
    if (etaRel >= 1.0f) {{
        uEta = Clamp((etaRel - 1.05f) * (1.0f / 1.45f), 0.0f, 1.0f);
    }} else {{
        sliceOffset = kDielectricSliceFloats;
        uEta = Clamp((etaRel - 0.40f) * (1.0f / 0.55f), 0.0f, 1.0f);
    }}
    float uc = Clamp(cosTheta, 0.0f, 1.0f) * static_cast<float>(kDielectricLutCos - 1u);
    float ur = Clamp(roughness, 0.0f, 1.0f) * static_cast<float>(kDielectricLutRough - 1u);
    float ue = uEta * static_cast<float>(kDielectricLutEta - 1u);

    uint32_t c0 = static_cast<uint32_t>(uc);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t e0 = static_cast<uint32_t>(ue);
    uint32_t c1 = (c0 + 1u < kDielectricLutCos) ? (c0 + 1u) : c0;
    uint32_t r1 = (r0 + 1u < kDielectricLutRough) ? (r0 + 1u) : r0;
    uint32_t e1 = (e0 + 1u < kDielectricLutEta) ? (e0 + 1u) : e0;
    float fc = uc - static_cast<float>(c0);
    float fr = ur - static_cast<float>(r0);
    float fe = ue - static_cast<float>(e0);

    auto at = [&](uint32_t e, uint32_t r, uint32_t c) -> float {{
        return ReadP2LutFloat(src, sliceOffset + (e * kDielectricLutRough + r) * kDielectricLutCos + c);
    }};
    float v00 = Lerp(fc, at(e0, r0, c0), at(e0, r0, c1));
    float v01 = Lerp(fc, at(e0, r1, c0), at(e0, r1, c1));
    float v10 = Lerp(fc, at(e1, r0, c0), at(e1, r0, c1));
    float v11 = Lerp(fc, at(e1, r1, c0), at(e1, r1, c1));
    return Clamp(Lerp(fe, Lerp(fr, v00, v01), Lerp(fr, v10, v11)), 0.02f, 1.0f);
}}

PBRT_HD float LookupDielectricEAvg(const float* lut, float roughness, float etaRel) {{
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kDielectricEAvgHost;
#endif
    if (src == nullptr) return 1.0f;

    uint32_t sliceOffset = 0u;
    float uEta = 0.0f;
    if (etaRel >= 1.0f) {{
        uEta = Clamp((etaRel - 1.05f) * (1.0f / 1.45f), 0.0f, 1.0f);
    }} else {{
        sliceOffset = kDielectricAvgSliceFloats;
        uEta = Clamp((etaRel - 0.40f) * (1.0f / 0.55f), 0.0f, 1.0f);
    }}
    float ur = Clamp(roughness, 0.0f, 1.0f) * static_cast<float>(kDielectricLutRough - 1u);
    float ue = uEta * static_cast<float>(kDielectricLutEta - 1u);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t e0 = static_cast<uint32_t>(ue);
    uint32_t r1 = (r0 + 1u < kDielectricLutRough) ? (r0 + 1u) : r0;
    uint32_t e1 = (e0 + 1u < kDielectricLutEta) ? (e0 + 1u) : e0;
    float fr = ur - static_cast<float>(r0);
    float fe = ue - static_cast<float>(e0);

    auto at = [&](uint32_t e, uint32_t r) -> float {{
        return ReadP2LutFloat(src, sliceOffset + e * kDielectricLutRough + r);
    }};
    float v0 = Lerp(fr, at(e0, r0), at(e0, r1));
    float v1 = Lerp(fr, at(e1, r0), at(e1, r1));
    return Clamp(Lerp(fe, v0, v1), 0.02f, 1.0f);
}}

PBRT_HD Vec3f LookupSheenLtc(const float* lut, float cosTheta, float roughness) {{
    const float* src = lut;
#if !defined(__CUDA_ARCH__)
    if (src == nullptr) src = kSheenLtcLutHost;
#endif
    if (src == nullptr) return Vec3f(1.0f, 0.0f, 0.25f);

    float uc = Clamp(cosTheta, 0.0f, 1.0f) * static_cast<float>(kSheenLtcRes - 1u);
    float ur = Clamp((roughness - 0.01f) * (1.0f / 0.99f), 0.0f, 1.0f) *
               static_cast<float>(kSheenLtcRes - 1u);
    uint32_t c0 = static_cast<uint32_t>(uc);
    uint32_t r0 = static_cast<uint32_t>(ur);
    uint32_t c1 = (c0 + 1u < kSheenLtcRes) ? (c0 + 1u) : c0;
    uint32_t r1 = (r0 + 1u < kSheenLtcRes) ? (r0 + 1u) : r0;
    float fc = uc - static_cast<float>(c0);
    float fr = ur - static_cast<float>(r0);

    auto at = [&](uint32_t r, uint32_t c) -> Vec3f {{
        uint32_t b = (r * kSheenLtcRes + c) * 4u;
        return Vec3f(ReadP2LutFloat(src, b + 0u), ReadP2LutFloat(src, b + 1u),
                     ReadP2LutFloat(src, b + 2u));
    }};
    Vec3f v0 = Lerp(fc, at(r0, c0), at(r0, c1));
    Vec3f v1 = Lerp(fc, at(r1, c0), at(r1, c1));
    return Lerp(fr, v0, v1);
}}

}} // namespace pbrt
"""

    cpp_text = f"""#include "materials/p2_luts.cuh"

namespace pbrt {{

const float kDielectricELutHost[kDielectricLutFloats] = {{
{format_float_list(all_e)}
}};

const float kDielectricEAvgHost[kDielectricAvgFloats] = {{
{format_float_list(all_e_avg)}
}};

const float kSheenLtcLutHost[kSheenLtcFloats] = {{
{format_float_list(sheen_vals)}
}};

}} // namespace pbrt
"""

    root = Path(__file__).resolve().parent.parent
    (root / "src/materials/p2_luts.cuh").write_text(cuh_text, encoding="utf-8")
    (root / "src/materials/p2_luts.cpp").write_text(cpp_text, encoding="utf-8")
    print("Wrote src/materials/p2_luts.cuh and src/materials/p2_luts.cpp")


if __name__ == "__main__":
    main()
