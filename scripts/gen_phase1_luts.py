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


_MULTISCATTER_BODY = """#if defined(__CUDACC__)
static __device__ __constant__ float kGgxELutDevice[32][32] = PBRT_GGX_E_LUT_INIT;
static __device__ __constant__ float kGgxEAvgLutDevice[32] = PBRT_GGX_EAVG_LUT_INIT;
#endif
inline constexpr float kGgxELutHost[32][32] = PBRT_GGX_E_LUT_INIT;
inline constexpr float kGgxEAvgLutHost[32] = PBRT_GGX_EAVG_LUT_INIT;

#undef PBRT_GGX_E_LUT_INIT
#undef PBRT_GGX_EAVG_LUT_INIT

PBRT_HD float LookupGgxE(float cosTheta, float roughness) {
    float fc = Clamp(cosTheta, 0.0f, 1.0f) * 31.0f;
    float fr = Clamp(roughness, 0.0f, 1.0f) * 31.0f;
    int ic0 = static_cast<int>(floorf(fc));
    int ir0 = static_cast<int>(floorf(fr));
    int ic1 = (ic0 < 31) ? (ic0 + 1) : 31;
    int ir1 = (ir0 < 31) ? (ir0 + 1) : 31;
    float tc = fc - static_cast<float>(ic0);
    float tr = fr - static_cast<float>(ir0);
#if defined(__CUDA_ARCH__)
    float e00 = kGgxELutDevice[ir0][ic0];
    float e10 = kGgxELutDevice[ir0][ic1];
    float e01 = kGgxELutDevice[ir1][ic0];
    float e11 = kGgxELutDevice[ir1][ic1];
#else
    float e00 = kGgxELutHost[ir0][ic0];
    float e10 = kGgxELutHost[ir0][ic1];
    float e01 = kGgxELutHost[ir1][ic0];
    float e11 = kGgxELutHost[ir1][ic1];
#endif
    float e0 = e00 + (e10 - e00) * tc;
    float e1 = e01 + (e11 - e01) * tc;
    return e0 + (e1 - e0) * tr;
}

PBRT_HD float LookupGgxEAvg(float roughness) {
    float fr = Clamp(roughness, 0.0f, 1.0f) * 31.0f;
    int ir0 = static_cast<int>(floorf(fr));
    int ir1 = (ir0 < 31) ? (ir0 + 1) : 31;
    float tr = fr - static_cast<float>(ir0);
#if defined(__CUDA_ARCH__)
    float a0 = kGgxEAvgLutDevice[ir0];
    float a1 = kGgxEAvgLutDevice[ir1];
#else
    float a0 = kGgxEAvgLutHost[ir0];
    float a1 = kGgxEAvgLutHost[ir1];
#endif
    return a0 + (a1 - a0) * tr;
}

} // namespace pbrt
"""

_PIXEL_FILTER_HEADER = """#pragma once

#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

enum class PixelFilterType : uint8_t {
    kBox = 0,
    kGaussian = 1,
    kMitchell = 2,
    kBlackmanHarris = 3,
};

struct FilterSample {
    Vec2f offset;
    float weight;
};

"""

_PIXEL_FILTER_BODY = """#if defined(__CUDACC__)
static __device__ __constant__ float kMitchellIcdfDevice[64] = PBRT_MITCHELL_ICDF_INIT;
static __device__ __constant__ float kBlackmanHarrisIcdfDevice[64] = PBRT_BH_ICDF_INIT;
#endif
inline constexpr float kMitchellIcdfHost[64] = PBRT_MITCHELL_ICDF_INIT;
inline constexpr float kBlackmanHarrisIcdfHost[64] = PBRT_BH_ICDF_INIT;

#undef PBRT_MITCHELL_ICDF_INIT
#undef PBRT_BH_ICDF_INIT

// Giles (2010) single-precision erfinvf for host-side Gaussian filter sampling
PBRT_HD float EvalErfInvf(float x) {
#if defined(__CUDA_ARCH__)
    return erfinvf(Clamp(x, -0.999999f, 0.999999f));
#else
    float cx = Clamp(x, -0.999999f, 0.999999f);
    float w = -logf((1.0f - cx) * (1.0f + cx));
    float p = 0.0f;
    if (w < 5.0f) {
        w = w - 2.5f;
        p = 2.81022636e-08f;
        p = 3.43273939e-07f + p * w;
        p = -3.5233877e-06f + p * w;
        p = -4.39150654e-06f + p * w;
        p = 0.00021858087f + p * w;
        p = -0.00125372503f + p * w;
        p = -0.00417768164f + p * w;
        p = 0.246640727f + p * w;
        p = 1.50140941f + p * w;
    } else {
        w = sqrtf(w) - 3.0f;
        p = -0.000200214257f;
        p = 0.000100950558f + p * w;
        p = 0.00134934322f + p * w;
        p = -0.00367342844f + p * w;
        p = 0.00573950773f + p * w;
        p = -0.0076224613f + p * w;
        p = 0.00943887047f + p * w;
        p = 1.00167406f + p * w;
        p = 2.83297682f + p * w;
    }
    return p * cx;
#endif
}

PBRT_HD float EvalMitchell1D(float x, float radius, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {
    if (radius <= 0.0f) return 0.0f;
    float ax = fabsf(2.0f * x / radius);
    if (ax >= 2.0f) return 0.0f;
    float k = 0.0f;
    if (ax < 1.0f) {
        k = ((12.0f - 9.0f * B - 6.0f * C) * ax * ax * ax +
             (-18.0f + 12.0f * B + 6.0f * C) * ax * ax + (6.0f - 2.0f * B)) *
            (1.0f / 6.0f);
    } else {
        k = ((-B - 6.0f * C) * ax * ax * ax + (6.0f * B + 30.0f * C) * ax * ax +
             (-12.0f * B - 48.0f * C) * ax + (8.0f * B + 24.0f * C)) *
            (1.0f / 6.0f);
    }
    // Mitchell-Netravali kernel integrates to 1 over [-2, 2], so integral_{-r}^{r} = 1
    return k * (2.0f / radius);
}

PBRT_HD float EvalBlackmanHarris1D(float x, float radius) {
    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;
    float t = 0.5f * (x / radius + 1.0f);
    float w = 0.35875f - 0.48829f * cosf(2.0f * kPi * t) +
              0.14128f * cosf(4.0f * kPi * t) - 0.01168f * cosf(6.0f * kPi * t);
    return fmaxf(0.0f, w) / (2.0f * radius * 0.35875f);
}

PBRT_HD float EvalGaussian1D(float x, float radius, float sigma = 0.5f) {
    if (radius <= 0.0f || fabsf(x) >= radius) return 0.0f;
    float s = (sigma > 1e-4f) ? sigma : 0.5f;
    float inv2s2 = 0.5f / (s * s);
    float expR = expf(-radius * radius * inv2s2);
    float num = fmaxf(0.0f, expf(-x * x * inv2s2) - expR);
    constexpr float kSqrt2 = 1.41421356f;
    constexpr float kSqrt2Pi = 2.50662827f;
    float erfMax = erff(radius / (kSqrt2 * s));
    float norm = fmaxf(1e-20f, kSqrt2Pi * s * erfMax - 2.0f * radius * expR);
    return num / norm;
}

PBRT_HD float EvalPixelFilter(PixelFilterType type, const Vec2f& offset, float radius,
                              float sigma = 0.5f, float B = 1.0f / 3.0f, float C = 1.0f / 3.0f) {
    float effR = (radius > 0.0f) ? radius : 0.5f;
    if (type == PixelFilterType::kBox) {
        return (fabsf(offset.x) <= effR && fabsf(offset.y) <= effR)
                   ? (1.0f / (4.0f * effR * effR))
                   : 0.0f;
    }
    if (type == PixelFilterType::kGaussian) {
        return EvalGaussian1D(offset.x, effR, sigma) * EvalGaussian1D(offset.y, effR, sigma);
    }
    if (type == PixelFilterType::kMitchell) {
        return EvalMitchell1D(offset.x, effR, B, C) * EvalMitchell1D(offset.y, effR, B, C);
    }
    return EvalBlackmanHarris1D(offset.x, effR) * EvalBlackmanHarris1D(offset.y, effR);
}

PBRT_HD float LookupFilterIcdf(const float* table, float u) {
    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;
    int i0 = static_cast<int>(floorf(fu));
    if (i0 >= 63) i0 = 62;
    int i1 = i0 + 1;
    float t = fu - static_cast<float>(i0);
    return table[i0] + (table[i1] - table[i0]) * t;
}

PBRT_HD float LookupFilterIcdfWithPdf(const float* table, float radius, float u, float* outPdf) {
    float fu = Clamp(u, 0.0f, 1.0f) * 63.0f;
    int i0 = static_cast<int>(floorf(fu));
    if (i0 >= 63) i0 = 62;
    int i1 = i0 + 1;
    float t = fu - static_cast<float>(i0);
    float dx = fmaxf(1e-6f, table[i1] - table[i0]);
    if (outPdf != nullptr) {
        *outPdf = 1.0f / (63.0f * radius * dx);
    }
    return radius * (table[i0] + dx * t);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    FilterSample
    SamplePixelFilterWeighted(PixelFilterType type, float radius, float sigma, float B, float C,
                              const Vec2f& u) {
    if (type == PixelFilterType::kBox) {
        float effR = (radius > 0.0f) ? radius : 0.5f;
        return {{(2.0f * u.x - 1.0f) * effR, (2.0f * u.y - 1.0f) * effR}, 1.0f};
    }
    float effR = (radius > 0.0f) ? radius : 1.5f;
    if (type == PixelFilterType::kGaussian) {
        // Separable truncated Gaussian importance sampling + exact edge-zeroed filter weight
        float s = (sigma > 1e-4f) ? sigma : 0.5f;
        constexpr float kSqrt2 = 1.41421356f;
        constexpr float kSqrt2Pi = 2.50662827f;
        float erfMax = erff(effR / (kSqrt2 * s));
        float sx = Clamp((2.0f * u.x - 1.0f) * erfMax, -0.999999f, 0.999999f);
        float sy = Clamp((2.0f * u.y - 1.0f) * erfMax, -0.999999f, 0.999999f);
        float ox = Clamp(kSqrt2 * s * EvalErfInvf(sx), -effR, effR);
        float oy = Clamp(kSqrt2 * s * EvalErfInvf(sy), -effR, effR);
        float inv2s2 = 0.5f / (s * s);
        float expR = expf(-effR * effR * inv2s2);
        float gaussInt = kSqrt2Pi * s * erfMax;
        float norm = fmaxf(1e-20f, gaussInt - 2.0f * effR * expR);
        float expX = expf(-ox * ox * inv2s2);
        float expY = expf(-oy * oy * inv2s2);
        float wx = (expX > expR && expX > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expX)) : 0.0f;
        float wy = (expY > expR && expY > 1e-30f) ? ((gaussInt / norm) * (1.0f - expR / expY)) : 0.0f;
        return {{ox, oy}, wx * wy};
    }
#if defined(__CUDA_ARCH__)
    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfDevice
                                                           : kBlackmanHarrisIcdfDevice;
#else
    const float* tbl = (type == PixelFilterType::kMitchell) ? kMitchellIcdfHost
                                                           : kBlackmanHarrisIcdfHost;
#endif
    float pdfX = 1.0f;
    float pdfY = 1.0f;
    float ox = LookupFilterIcdfWithPdf(tbl, effR, u.x, &pdfX);
    float oy = LookupFilterIcdfWithPdf(tbl, effR, u.y, &pdfY);
    if (type == PixelFilterType::kMitchell) {
        float wx = EvalMitchell1D(ox, effR, B, C) / fmaxf(1e-6f, pdfX);
        float wy = EvalMitchell1D(oy, effR, B, C) / fmaxf(1e-6f, pdfY);
        return {{ox, oy}, wx * wy};
    }
    float wx = EvalBlackmanHarris1D(ox, effR) / fmaxf(1e-6f, pdfX);
    float wy = EvalBlackmanHarris1D(oy, effR) / fmaxf(1e-6f, pdfY);
    return {{ox, oy}, wx * wy};
}

PBRT_HD Vec2f SamplePixelFilter(PixelFilterType type, float radius, const Vec2f& u) {
    return SamplePixelFilterWeighted(type, radius, 0.5f, 1.0f / 3.0f, 1.0f / 3.0f, u).offset;
}

} // namespace pbrt
"""


def _compute_ggx_tables(grid_size: int = 32) -> tuple[list[list[float]], list[float]]:
    e_table = [[0.0] * grid_size for _ in range(grid_size)]
    e_avg = [0.0] * grid_size
    for ir in range(grid_size):
        r = ir / (grid_size - 1)
        for ic in range(grid_size):
            c = ic / (grid_size - 1)
            e_table[ir][ic] = compute_ggx_e(c, r, 2048)
        integral = 0.0
        for ic in range(grid_size - 1):
            c0 = ic / (grid_size - 1)
            c1 = (ic + 1) / (grid_size - 1)
            integral += 0.5 * (e_table[ir][ic] * c0 + e_table[ir][ic + 1] * c1) * (c1 - c0)
        e_avg[ir] = min(1.0, max(0.0, 2.0 * integral))
    return e_table, e_avg


def _write_multiscatter_lut(
    lut_path: Path, e_table: list[list[float]], e_avg: list[float]
) -> None:
    n = len(e_avg)
    with lut_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("#pragma once\n\n")
        f.write('#include "core/math.cuh"\n\n')
        f.write("namespace pbrt {\n\n")
        f.write("// Precomputed Kulla-Conty GGX directional albedo E(cosTheta, roughness)\n")
        f.write("// Indexed as [roughnessIdx][cosThetaIdx] for 32x32 uniform grid in [0, 1]^2\n")
        f.write("#define PBRT_GGX_E_LUT_INIT \\\n    { \\\n")
        for ir in range(n):
            vals = ", ".join(f"{e_table[ir][ic]:.6f}f" for ic in range(n))
            comma = "," if ir + 1 < n else ""
            f.write(f"        {{{vals}}}{comma} \\\n")
        f.write("    }\n\n")
        f.write("#define PBRT_GGX_EAVG_LUT_INIT \\\n    { ")
        f.write(", ".join(f"{e_avg[ir]:.6f}f" for ir in range(n)))
        f.write(" }\n\n")
        f.write(_MULTISCATTER_BODY)


def _write_pixel_filter_header(
    pf_path: Path, mitchell_icdf: list[float], bh_icdf: list[float]
) -> None:
    with pf_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(_PIXEL_FILTER_HEADER)
        f.write("#define PBRT_MITCHELL_ICDF_INIT \\\n    { ")
        f.write(", ".join(f"{v:.6f}f" for v in mitchell_icdf))
        f.write(" }\n\n")
        f.write("#define PBRT_BH_ICDF_INIT \\\n    { ")
        f.write(", ".join(f"{v:.6f}f" for v in bh_icdf))
        f.write(" }\n\n")
        f.write(_PIXEL_FILTER_BODY)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    e_table, e_avg = _compute_ggx_tables(32)
    lut_path = root / "src/materials/multiscatter_lut.cuh"
    _write_multiscatter_lut(lut_path, e_table, e_avg)

    mitchell_icdf = build_abs_icdf(mitchell_1d, 64)
    bh_icdf = build_abs_icdf(blackman_harris_1d, 64)
    pf_path = root / "src/sampling/pixel_filter.cuh"
    _write_pixel_filter_header(pf_path, mitchell_icdf, bh_icdf)

    print(f"Generated {lut_path} and {pf_path}")
    print(f"E(1.0, 0.8)={e_table[25][31]:.4f}, E_avg(0.8)={e_avg[25]:.4f}")


if __name__ == "__main__":
    main()
