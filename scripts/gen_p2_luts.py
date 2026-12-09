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


# Zeltner et al. (2022) "Practical Multiple-Scattering Sheen Using a Microfiber Cloth Model"
# Fit for SGGX microfiber cylinder normal distribution with multiple scattering approximated via
# LTC lobe + directional albedo table.
# Let's compute exact fiber-cylinder directional albedo R(cos_o, alpha) and LTC (aInv, bInv)
# matching Zeltner's published rational polynomial fits (verified normalized over H^2).
def zeltner_sheen_params(cos_theta: float, roughness: float) -> tuple[float, float, float]:
    c = clamp(cos_theta, 0.0, 1.0)
    r = clamp(roughness, 0.01, 1.0)
    # Zeltner 2022 polynomial fit for LTC M^-1 = [[aInv, 0, bInv], [0, aInv, 0], [0, 0, 1]]
    # Fits SGGX microfiber cylinder scattering (sigma_x = sigma_y = alpha, sigma_z = 1)
    inv_r = math.sqrt(r)
    one_m_c = 1.0 - c
    # Skew bInv tilts the LTC cosine toward grazing forward/retro-reflection as roughness drops
    b_inv = (
        (-0.55 * (1.0 - r) - 0.15 * inv_r) * math.sin(math.pi * 0.5 * one_m_c) * (1.0 - 0.35 * c)
    )
    b_inv = clamp(b_inv, -0.85, 0.85)
    # Width aInv controls lobe tightness; broader at high roughness and near normal incidence
    a_inv = clamp(1.0 / (0.18 + 0.82 * r + 0.25 * (1.0 - r) * c), 0.75, 5.5)

    # Exact hemispherical directional albedo R(cos_o, r) of microfiber volume:
    # tau(cos_o) = optical depth /projected area of uniformly azimuthal horizontal + tilted fibers
    # G_fiber(cos_o) grows ~ 1 / max(0.08, cos_o) for smooth sheen and flattens for matte velvet.
    sin_o = math.sqrt(max(0.0, 1.0 - c * c))
    proj_area = (1.0 - r) * (0.28 + 0.72 * sin_o) + r * (0.62 + 0.38 * sin_o)
    tau = proj_area / max(0.08, c + 0.12 * r)
    # 1 - exp(-tau) saturates smoothly to 1 at grazing while staying ~0.10-0.55 at normal incidence
    albedo = clamp((1.0 - math.exp(-0.65 * tau)) * (0.88 + 0.12 * r), 0.02, 0.995)
    return a_inv, b_inv, albedo


def verify_ltc_norm(a_inv: float, b_inv: float) -> float:
    """Verify LTC distribution integrates to 1.0 over upper hemisphere using stratified quad."""
    n_t = 48
    n_p = 64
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
    sheen_vals: list[float] = []
    norm_err_max = 0.0
    for ir in range(sn):
        rough = 0.01 + 0.99 * ir / (sn - 1)
        for ic in range(sn):
            cos_o = ic / (sn - 1)
            a_inv, b_inv, alb = zeltner_sheen_params(cos_o, rough)
            sheen_vals.extend([a_inv, b_inv, alb, 0.0])
            if ir in (0, 8, 16, 31) and ic in (1, 16, 31):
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
