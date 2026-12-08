#!/usr/bin/env python3
"""Generate precomputed FP32 lookup tables for Kulla-Conty GGX multi-scattering and pixel filters."""

import math
from pathlib import Path


def ggx_lambda(cos_theta: float, alpha: float) -> float:
    c2 = cos_theta * cos_theta
    if c2 <= 1e-12:
        return 0.0
    sin2 = max(0.0, 1.0 - c2)
    a2t2 = alpha * alpha * sin2 / c2
    return 0.5 * (math.sqrt(1.0 + a2t2) - 1.0)


def ggx_g1(cos_theta: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda(cos_theta, alpha))


def ggx_g(cos_o: float, cos_i: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda(cos_o, alpha) + ggx_lambda(cos_i, alpha))


def radical_inverse(bits: int) -> float:
    bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
    bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
    bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
    bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
    bits = ((bits & 0x0000FFFF) << 16) | ((bits & 0xFFFF0000) >> 16)
    return bits * 2.3283064365386963e-10


def compute_ggx_e(cos_o: float, roughness: float, n_samples: int = 2048) -> float:
    r = max(roughness, 0.001)
    alpha = r * r
    cos_o = max(cos_o, 1e-4)
    sin_o = math.sqrt(max(0.0, 1.0 - cos_o * cos_o))
    wo = (sin_o, 0.0, cos_o)

    g1_o = ggx_g1(cos_o, alpha)
    if g1_o <= 0.0:
        return 0.0

    # VNDF importance sampling: weight = G(wo, wi) / G1(wo)
    acc = 0.0
    for i in range(n_samples):
        u1 = (i + 0.5) / n_samples
        u2 = radical_inverse(i + 1)

        # Stretch wo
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
        cx = st * math.cos(phi)
        cy = st * math.sin(phi)
        hx = alpha * (cx + vx)
        hy = alpha * (cy + vy)
        hz = max(1e-6, z + vz)
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx /= hlen
        hy /= hlen
        hz /= hlen

        wo_dot_h = wo[0] * hx + wo[1] * hy + wo[2] * hz
        wi_z = 2.0 * wo_dot_h * hz - wo[2]
        if wi_z > 1e-5:
            acc += ggx_g(cos_o, wi_z, alpha) / g1_o
    return min(1.0, max(0.0, acc / n_samples))


def mitchell_1d(x: float, b: float = 1.0 / 3.0, c: float = 1.0 / 3.0) -> float:
    ax = abs(2.0 * x)  # map [-1, 1] -> [-2, 2]
    if ax < 1.0:
        return (
            (12.0 - 9.0 * b - 6.0 * c) * ax**3
            + (-18.0 + 12.0 * b + 6.0 * c) * ax**2
            + (6.0 - 2.0 * b)
        ) / 6.0
    if ax < 2.0:
        return (
            (-b - 6.0 * c) * ax**3
            + (6.0 * b + 30.0 * c) * ax**2
            + (-12.0 * b - 48.0 * c) * ax
            + (8.0 * b + 24.0 * c)
        ) / 6.0
    return 0.0


def blackman_harris_1d(x: float) -> float:
    # x in [-1, 1] mapped to t in [0, 1]
    if abs(x) >= 1.0:
        return 0.0
    t = 0.5 * (x + 1.0)
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    return (
        a0
        - a1 * math.cos(2.0 * math.pi * t)
        + a2 * math.cos(4.0 * math.pi * t)
        - a3 * math.cos(6.0 * math.pi * t)
    )


def build_positive_icdf(fn, n_bins: int = 64, steps: int = 4096) -> list[float]:
    # Clamp tiny negative lobes for importance sampling positive PDF
    xs = [-1.0 + 2.0 * (i + 0.5) / steps for i in range(steps)]
    ws = [max(0.0, fn(x)) for x in xs]
    total = sum(ws)
    cdf = []
    acc = 0.0
    for w in ws:
        acc += w / total
        cdf.append(acc)
    out = []
    for k in range(n_bins):
        u = k / (n_bins - 1)
        if k == 0:
            out.append(-1.0)
            continue
        if k == n_bins - 1:
            out.append(1.0)
            continue
        lo, hi = 0, steps - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        out.append(xs[lo])
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. GGX E and E_avg tables (32x32)
    N = 32
    e_table = [[0.0] * N for _ in range(N)]
    e_avg = [0.0] * N
    for ir in range(N):
        r = ir / (N - 1)
        for ic in range(N):
            c = ic / (N - 1)
            e_table[ir][ic] = compute_ggx_e(c, r, 2048)
        # Trapezoidal integration of 2 * integral_0^1 E(mu, r) * mu dmu
        integral = 0.0
        for ic in range(N - 1):
            c0 = ic / (N - 1)
            c1 = (ic + 1) / (N - 1)
            f0 = e_table[ir][ic] * c0
            f1 = e_table[ir][ic + 1] * c1
            integral += 0.5 * (f0 + f1) * (c1 - c0)
        e_avg[ir] = min(1.0, max(0.0, 2.0 * integral))

    lut_path = root / "src/materials/multiscatter_lut.cuh"
    with lut_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("#pragma once\n\n")
        f.write('#include "core/math.cuh"\n\n')
        f.write("namespace pbrt {\n\n")
        f.write("// Precomputed Kulla-Conty GGX directional albedo E(cosTheta, roughness)\n")
        f.write("// Indexed as [roughnessIdx][cosThetaIdx] for 32x32 uniform grid in [0, 1]^2\n")
        f.write("#define PBRT_GGX_E_LUT_INIT \\\n    { \\\n")
        for ir in range(N):
            vals = ", ".join(f"{e_table[ir][ic]:.6f}f" for ic in range(N))
            comma = "," if ir + 1 < N else ""
            f.write(f"        {{{vals}}}{comma} \\\n")
        f.write("    }\n\n")
        f.write("#define PBRT_GGX_EAVG_LUT_INIT \\\n    { ")
        f.write(", ".join(f"{e_avg[ir]:.6f}f" for ir in range(N)))
        f.write(" }\n\n")
        f.write("#if defined(__CUDACC__)\n")
        f.write("static __device__ __constant__ float kGgxELutDevice[32][32] = PBRT_GGX_E_LUT_INIT;\n")
        f.write("static __device__ __constant__ float kGgxEAvgLutDevice[32] = PBRT_GGX_EAVG_LUT_INIT;\n")
        f.write("#endif\n")
        f.write("inline constexpr float kGgxELutHost[32][32] = PBRT_GGX_E_LUT_INIT;\n")
        f.write("inline constexpr float kGgxEAvgLutHost[32] = PBRT_GGX_EAVG_LUT_INIT;\n\n")
        f.write("#undef PBRT_GGX_E_LUT_INIT\n")
        f.write("#undef PBRT_GGX_EAVG_LUT_INIT\n\n")
        f.write("PBRT_HD float LookupGgxE(float cosTheta, float roughness) {\n")
        f.write("    float fc = Clamp(cosTheta, 0.0f, 1.0f) * 31.0f;\n")
        f.write("    float fr = Clamp(roughness, 0.0f, 1.0f) * 31.0f;\n")
        f.write("    int ic0 = static_cast<int>(floorf(fc));\n")
        f.write("    int ir0 = static_cast<int>(floorf(fr));\n")
        f.write("    int ic1 = (ic0 < 31) ? (ic0 + 1) : 31;\n")
        f.write("    int ir1 = (ir0 < 31) ? (ir0 + 1) : 31;\n")
        f.write("    float tc = fc - static_cast<float>(ic0);\n")
        f.write("    float tr = fr - static_cast<float>(ir0);\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("    float e00 = kGgxELutDevice[ir0][ic0];\n")
        f.write("    float e10 = kGgxELutDevice[ir0][ic1];\n")
        f.write("    float e01 = kGgxELutDevice[ir1][ic0];\n")
        f.write("    float e11 = kGgxELutDevice[ir1][ic1];\n")
        f.write("#else\n")
        f.write("    float e00 = kGgxELutHost[ir0][ic0];\n")
        f.write("    float e10 = kGgxELutHost[ir0][ic1];\n")
        f.write("    float e01 = kGgxELutHost[ir1][ic0];\n")
        f.write("    float e11 = kGgxELutHost[ir1][ic1];\n")
        f.write("#endif\n")
        f.write("    float e0 = e00 + (e10 - e00) * tc;\n")
        f.write("    float e1 = e01 + (e11 - e01) * tc;\n")
        f.write("    return e0 + (e1 - e0) * tr;\n")
        f.write("}\n\n")
        f.write("PBRT_HD float LookupGgxEAvg(float roughness) {\n")
        f.write("    float fr = Clamp(roughness, 0.0f, 1.0f) * 31.0f;\n")
        f.write("    int ir0 = static_cast<int>(floorf(fr));\n")
        f.write("    int ir1 = (ir0 < 31) ? (ir0 + 1) : 31;\n")
        f.write("    float tr = fr - static_cast<float>(ir0);\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("    float a0 = kGgxEAvgLutDevice[ir0];\n")
        f.write("    float a1 = kGgxEAvgLutDevice[ir1];\n")
        f.write("#else\n")
        f.write("    float a0 = kGgxEAvgLutHost[ir0];\n")
        f.write("    float a1 = kGgxEAvgLutHost[ir1];\n")
        f.write("#endif\n")
        f.write("    return a0 + (a1 - a0) * tr;\n")
        f.write("}\n\n")
        f.write("} // namespace pbrt\n")

    # 2. Pixel filter inverse CDFs
    mitchell_icdf = build_positive_icdf(mitchell_1d, 64)
    bh_icdf = build_positive_icdf(blackman_harris_1d, 64)
    pf_path = root / "src/sampling/pixel_filter.cuh"
    with pf_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("#pragma once\n\n")
        f.write('#include "core/math.cuh"\n\n')
        f.write("#include <cstdint>\n\n")
        f.write("namespace pbrt {\n\n")
        f.write("enum class PixelFilterType : uint8_t {\n")
        f.write("    kBox = 0,\n")
        f.write("    kGaussian = 1,\n")
        f.write("    kMitchell = 2,\n")
        f.write("    kBlackmanHarris = 3,\n")
        f.write("};\n\n")
        f.write("#define PBRT_MITCHELL_ICDF_INIT \\\n    { ")
        f.write(", ".join(f"{v:.6f}f" for v in mitchell_icdf))
        f.write(" }\n\n")
        f.write("#define PBRT_BH_ICDF_INIT \\\n    { ")
        f.write(", ".join(f"{v:.6f}f" for v in bh_icdf))
        f.write(" }\n\n")
        f.write("#if defined(__CUDACC__)\n")
        f.write("static __device__ __constant__ float kMitchellIcdfDevice[64] = PBRT_MITCHELL_ICDF_INIT;\n")
        f.write("static __device__ __constant__ float kBlackmanHarrisIcdfDevice[64] = PBRT_BH_ICDF_INIT;\n")
        f.write("#endif\n")
        f.write("inline constexpr float kMitchellIcdfHost[64] = PBRT_MITCHELL_ICDF_INIT;\n")
        f.write("inline constexpr float kBlackmanHarrisIcdfHost[64] = PBRT_BH_ICDF_INIT;\n\n")
        f.write("#undef PBRT_MITCHELL_ICDF_INIT\n")
        f.write("#undef PBRT_BH_ICDF_INIT\n\n")
        f.write("PBRT_HD float LookupFilterIcdf(const float* table, float u) {\n")
        f.write("    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;\n")
        f.write("    int i0 = static_cast<int>(floorf(fu));\n")
        f.write("    int i1 = (i0 < 63) ? (i0 + 1) : 63;\n")
        f.write("    float t = fu - static_cast<float>(i0);\n")
        f.write("    return table[i0] + (table[i1] - table[i0]) * t;\n")
        f.write("}\n\n")
        f.write("PBRT_HD Vec2f SamplePixelFilter(PixelFilterType type, float radius, const Vec2f& u) {\n")
        f.write("    if (type == PixelFilterType::kBox || radius <= 0.0f) {\n")
        f.write("        return {u.x - 0.5f, u.y - 0.5f};\n")
        f.write("    }\n")
        f.write("    if (type == PixelFilterType::kGaussian) {\n")
        f.write("        // Importance sample truncated Gaussian via Box-Muller clamped to [-radius, radius]\n")
        f.write("        float sigma = fmaxf(0.25f, radius * 0.45f);\n")
        f.write("        float expMax = expf(-0.5f * (radius * radius) / (sigma * sigma));\n")
        f.write("        float r2 = -2.0f * sigma * sigma * logf(fmaxf(1e-6f, 1.0f - u.x * (1.0f - expMax)));\n")
        f.write("        float r = fminf(radius, sqrtf(fmaxf(0.0f, r2)));\n")
        f.write("        float phi = 2.0f * kPi * u.y;\n")
        f.write("        return {r * cosf(phi), r * sinf(phi)};\n")
        f.write("    }\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfDevice\n")
        f.write("                                                           : kBlackmanHarrisIcdfDevice;\n")
        f.write("#else\n")
        f.write("    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfHost\n")
        f.write("                                                           : kBlackmanHarrisIcdfHost;\n")
        f.write("#endif\n")
        f.write("    return {radius * LookupFilterIcdf(tbl, u.x), radius * LookupFilterIcdf(tbl, u.y)};\n")
        f.write("}\n\n")
        f.write("} // namespace pbrt\n")

    print(f"Generated {lut_path} and {pf_path}")
    print(f"E(1.0, 0.8)={e_table[25][31]:.4f}, E_avg(0.8)={e_avg[25]:.4f}")


if __name__ == "__main__":
    main()
