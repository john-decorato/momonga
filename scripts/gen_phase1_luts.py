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


def build_abs_icdf(fn, n_bins: int = 64, steps: int = 8192) -> list[float]:
    # Build piecewise-linear inverse CDF of |fn(x)| over [-1, 1] so negative lobes are sampled.
    dx = 2.0 / steps
    xs_edges = [-1.0 + i * dx for i in range(steps + 1)]
    ws = [max(1e-7, abs(fn(-1.0 + (i + 0.5) * dx))) for i in range(steps)]
    total = sum(ws)
    cdf = [0.0]
    acc = 0.0
    for w in ws:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    out = [-1.0]
    for k in range(1, n_bins - 1):
        u = k / (n_bins - 1)
        lo, hi = 0, steps - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid + 1] < u:
                lo = mid + 1
            else:
                hi = mid
        c0 = cdf[lo]
        c1 = cdf[lo + 1]
        frac = (u - c0) / max(1e-12, c1 - c0)
        x = xs_edges[lo] + frac * dx
        # Guarantee strict monotonicity for exact positive PDF in every ICDF bin
        if x <= out[-1] + 1e-5:
            x = out[-1] + 1e-5
        out.append(x)
    out.append(1.0)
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

    # 2. Pixel filter inverse CDFs (importance-sampling |k(x)| so Mitchell negative lobes are sampled)
    mitchell_icdf = build_abs_icdf(mitchell_1d, 64)
    bh_icdf = build_abs_icdf(blackman_harris_1d, 64)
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
        f.write("struct FilterSample {\n")
        f.write("    Vec2f offset;\n")
        f.write("    float weight;\n")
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
        f.write("// Giles (2010) single-precision erfinvf for host-side Gaussian filter sampling\n")
        f.write("PBRT_HD float EvalErfInvf(float x) {\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("    return erfinvf(Clamp(x, -0.999999f, 0.999999f));\n")
        f.write("#else\n")
        f.write("    float cx = Clamp(x, -0.999999f, 0.999999f);\n")
        f.write("    float w = -logf((1.0f - cx) * (1.0f + cx));\n")
        f.write("    float p = 0.0f;\n")
        f.write("    if (w < 5.0f) {\n")
        f.write("        w = w - 2.5f;\n")
        f.write("        p = 2.81022636e-08f;\n")
        f.write("        p = 3.43273939e-07f + p * w;\n")
        f.write("        p = -3.5233877e-06f + p * w;\n")
        f.write("        p = -4.39150654e-06f + p * w;\n")
        f.write("        p = 0.00021858087f + p * w;\n")
        f.write("        p = -0.00125372503f + p * w;\n")
        f.write("        p = -0.00417768164f + p * w;\n")
        f.write("        p = 0.246640727f + p * w;\n")
        f.write("        p = 1.50140941f + p * w;\n")
        f.write("    } else {\n")
        f.write("        w = sqrtf(w) - 3.0f;\n")
        f.write("        p = -0.000200214257f;\n")
        f.write("        p = 0.000100950558f + p * w;\n")
        f.write("        p = 0.00134934322f + p * w;\n")
        f.write("        p = -0.00367342844f + p * w;\n")
        f.write("        p = 0.00573950773f + p * w;\n")
        f.write("        p = -0.0076224613f + p * w;\n")
        f.write("        p = 0.00943887047f + p * w;\n")
        f.write("        p = 1.00167406f + p * w;\n")
        f.write("        p = 2.83297682f + p * w;\n")
        f.write("    }\n")
        f.write("    return p * cx;\n")
        f.write("#endif\n")
        f.write("}\n\n")
        f.write("PBRT_HD float EvalMitchell1D(float x, float radius, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {\n")
        f.write("    if (radius <= 0.0f) return 0.0f;\n")
        f.write("    float ax = fabsf(2.0f * x / radius);\n")
        f.write("    if (ax >= 2.0f) return 0.0f;\n")
        f.write("    float k = 0.0f;\n")
        f.write("    if (ax < 1.0f) {\n")
        f.write("        k = ((12.0f - 9.0f * B - 6.0f * C) * ax * ax * ax +\n")
        f.write("             (-18.0f + 12.0f * B + 6.0f * C) * ax * ax + (6.0f - 2.0f * B)) *\n")
        f.write("            (1.0f / 6.0f);\n")
        f.write("    } else {\n")
        f.write("        k = ((-B - 6.0f * C) * ax * ax * ax + (6.0f * B + 30.0f * C) * ax * ax +\n")
        f.write("             (-12.0f * B - 48.0f * C) * ax + (8.0f * B + 24.0f * C)) *\n")
        f.write("            (1.0f / 6.0f);\n")
        f.write("    }\n")
        f.write("    // Mitchell-Netravali kernel integrates to 1 over [-2, 2], so integral_{-r}^{r} = 1\n")
        f.write("    return k * (2.0f / radius);\n")
        f.write("}\n\n")
        f.write("PBRT_HD float EvalBlackmanHarris1D(float x, float radius) {\n")
        f.write("    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;\n")
        f.write("    float t = 0.5f * (x / radius + 1.0f);\n")
        f.write("    float w = 0.35875f - 0.48829f * cosf(2.0f * kPi * t) +\n")
        f.write("              0.14128f * cosf(4.0f * kPi * t) - 0.01168f * cosf(6.0f * kPi * t);\n")
        f.write("    return fmaxf(0.0f, w) / (2.0f * radius * 0.35875f);\n")
        f.write("}\n\n")
        f.write("PBRT_HD float EvalGaussian1D(float x, float radius, float sigma = 0.5f) {\n")
        f.write("    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;\n")
        f.write("    float s = (sigma > 1e-4f) ? sigma : 0.5f;\n")
        f.write("    float inv2s2 = 0.5f / (s * s);\n")
        f.write("    float expR = expf(-radius * radius * inv2s2);\n")
        f.write("    float num = fmaxf(0.0f, expf(-x * x * inv2s2) - expR);\n")
        f.write("    constexpr float kSqrt2 = 1.41421356f;\n")
        f.write("    constexpr float kSqrt2Pi = 2.50662827f;\n")
        f.write("    float erfMax = erff(radius / (kSqrt2 * s));\n")
        f.write("    float norm = fmaxf(1e-20f, kSqrt2Pi * s * erfMax - 2.0f * radius * expR);\n")
        f.write("    return num / norm;\n")
        f.write("}\n\n")
        f.write("PBRT_HD float EvalPixelFilter(PixelFilterType type, const Vec2f& offset, float radius,\n")
        f.write("                              float sigma = 0.5f, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {\n")
        f.write("    float effR = (radius > 0.0f) ? radius : 0.5f;\n")
        f.write("    if (type == PixelFilterType::kBox) {\n")
        f.write("        return (fabsf(offset.x) <= effR && fabsf(offset.y) <= effR)\n")
        f.write("                   ? (1.0f / (4.0f * effR * effR))\n")
        f.write("                   : 0.0f;\n")
        f.write("    }\n")
        f.write("    if (type == PixelFilterType::kGaussian) {\n")
        f.write("        return EvalGaussian1D(offset.x, effR, sigma) * EvalGaussian1D(offset.y, effR, sigma);\n")
        f.write("    }\n")
        f.write("    if (type == PixelFilterType::kMitchell) {\n")
        f.write("        return EvalMitchell1D(offset.x, effR, B, C) * EvalMitchell1D(offset.y, effR, B, C);\n")
        f.write("    }\n")
        f.write("    return EvalBlackmanHarris1D(offset.x, effR) * EvalBlackmanHarris1D(offset.y, effR);\n")
        f.write("}\n\n")
        f.write("PBRT_HD float LookupFilterIcdf(const float* table, float u) {\n")
        f.write("    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;\n")
        f.write("    int i0 = static_cast<int>(floorf(fu));\n")
        f.write("    if (i0 >= 63) i0 = 62;\n")
        f.write("    int i1 = i0 + 1;\n")
        f.write("    float t = fu - static_cast<float>(i0);\n")
        f.write("    return table[i0] + (table[i1] - table[i0]) * t;\n")
        f.write("}\n\n")
        f.write("PBRT_HD float LookupFilterIcdfWithPdf(const float* table, float radius, float u, float* outPdf) {\n")
        f.write("    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;\n")
        f.write("    int i0 = static_cast<int>(floorf(fu));\n")
        f.write("    if (i0 >= 63) i0 = 62;\n")
        f.write("    int i1 = i0 + 1;\n")
        f.write("    float t = fu - static_cast<float>(i0);\n")
        f.write("    float dx = fmaxf(1e-6f, table[i1] - table[i0]);\n")
        f.write("    if (outPdf != nullptr) {\n")
        f.write("        *outPdf = 1.0f / (63.0f * radius * dx);\n")
        f.write("    }\n")
        f.write("    return radius * (table[i0] + dx * t);\n")
        f.write("}\n\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("__device__ __noinline__\n")
        f.write("#else\n")
        f.write("inline\n")
        f.write("#endif\n")
        f.write("    FilterSample\n")
        f.write("    SamplePixelFilterWeighted(PixelFilterType type, float radius, float sigma, float B, float C,\n")
        f.write("                              const Vec2f& u) {\n")
        f.write("    if (type == PixelFilterType::kBox) {\n")
        f.write("        float effR = (radius > 0.0f) ? radius : 0.5f;\n")
        f.write("        return {{(2.0f * u.x - 1.0f) * effR, (2.0f * u.y - 1.0f) * effR}, 1.0f};\n")
        f.write("    }\n")
        f.write("    float effR = (radius > 0.0f) ? radius : 1.5f;\n")
        f.write("    if (type == PixelFilterType::kGaussian) {\n")
        f.write("        // Separable truncated Gaussian importance sampling + exact edge-zeroed filter weight\n")
        f.write("        float s = (sigma > 1e-4f) ? sigma : 0.5f;\n")
        f.write("        constexpr float kSqrt2 = 1.41421356f;\n")
        f.write("        constexpr float kSqrt2Pi = 2.50662827f;\n")
        f.write("        float erfMax = erff(effR / (kSqrt2 * s));\n")
        f.write("        float sx = Clamp((2.0f * u.x - 1.0f) * erfMax, -0.999999f, 0.999999f);\n")
        f.write("        float sy = Clamp((2.0f * u.y - 1.0f) * erfMax, -0.999999f, 0.999999f);\n")
        f.write("        float ox = Clamp(kSqrt2 * s * EvalErfInvf(sx), -effR, effR);\n")
        f.write("        float oy = Clamp(kSqrt2 * s * EvalErfInvf(sy), -effR, effR);\n")
        f.write("        float inv2s2 = 0.5f / (s * s);\n")
        f.write("        float expR = expf(-effR * effR * inv2s2);\n")
        f.write("        float gaussInt = kSqrt2Pi * s * erfMax;\n")
        f.write("        float norm = fmaxf(1e-20f, gaussInt - 2.0f * effR * expR);\n")
        f.write("        float expX = expf(-ox * ox * inv2s2);\n")
        f.write("        float expY = expf(-oy * oy * inv2s2);\n")
        f.write("        float wx = (expX > expR && expX > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expX)) : 0.0f;\n")
        f.write("        float wy = (expY > expR && expY > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expY)) : 0.0f;\n")
        f.write("        return {{ox, oy}, wx * wy};\n")
        f.write("    }\n")
        f.write("#if defined(__CUDA_ARCH__)\n")
        f.write("    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfDevice\n")
        f.write("                                                           : kBlackmanHarrisIcdfDevice;\n")
        f.write("#else\n")
        f.write("    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfHost\n")
        f.write("                                                           : kBlackmanHarrisIcdfHost;\n")
        f.write("#endif\n")
        f.write("    float pdfX = 1.0f;\n")
        f.write("    float pdfY = 1.0f;\n")
        f.write("    float ox = LookupFilterIcdfWithPdf(tbl, effR, u.x, &pdfX);\n")
        f.write("    float oy = LookupFilterIcdfWithPdf(tbl, effR, u.y, &pdfY);\n")
        f.write("    if (type == PixelFilterType::kMitchell) {\n")
        f.write("        float wx = EvalMitchell1D(ox, effR, B, C) / fmaxf(1e-6f, pdfX);\n")
        f.write("        float wy = EvalMitchell1D(oy, effR, B, C) / fmaxf(1e-6f, pdfY);\n")
        f.write("        return {{ox, oy}, wx * wy};\n")
        f.write("    }\n")
        f.write("    float wx = EvalBlackmanHarris1D(ox, effR) / fmaxf(1e-6f, pdfX);\n")
        f.write("    float wy = EvalBlackmanHarris1D(oy, effR) / fmaxf(1e-6f, pdfY);\n")
        f.write("    return {{ox, oy}, wx * wy};\n")
        f.write("}\n\n")
        f.write("PBRT_HD Vec2f SamplePixelFilter(PixelFilterType type, float radius, const Vec2f& u) {\n")
        f.write("    return SamplePixelFilterWeighted(type, radius, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f, u).offset;\n")
        f.write("}\n\n")
        f.write("} // namespace pbrt\n")

    print(f"Generated {lut_path} and {pf_path}")
    print(f"E(1.0, 0.8)={e_table[25][31]:.4f}, E_avg(0.8)={e_avg[25]:.4f}")


if __name__ == "__main__":
    main()
