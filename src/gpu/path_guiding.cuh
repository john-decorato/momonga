#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kGuidingGridCells = 65536u;
inline constexpr uint32_t kGuidingInvalidCell = 0xFFFFFFFFu;
inline constexpr uint32_t kGuidingProbeSteps = 4u;
inline constexpr uint32_t kGuidingMinSamples = 8u;
inline constexpr uint32_t kGuidingMaxTrainDepth = 4u;

// 2-lobe online EM von Mises-Fisher guiding cell (96 bytes, 16-byte aligned)
struct alignas(16) GuidingCell {
    float sum0X = 0.0f;
    float sum0Y = 0.0f;
    float sum0Z = 0.0f;
    float sum0W = 0.0f;
    float sum1X = 0.0f;
    float sum1Y = 0.0f;
    float sum1Z = 0.0f;
    float sum1W = 0.0f;
    Vec3f dir0{0.0f, 1.0f, 0.0f};
    float kappa0 = 0.0f;
    Vec3f dir1{0.0f, -1.0f, 0.0f};
    float kappa1 = 0.0f;
    float mixWeight = 0.5f;
    uint32_t cellKey = 0u;
    uint32_t sampleCount = 0u;
    float totalWeight = 0.0f;
    float iterSamples = 0.0f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(GuidingCell) == 96, "GuidingCell must be 96 bytes");
static_assert(alignof(GuidingCell) == 16, "GuidingCell must be 16-byte aligned");

struct GuidingGridBuffer {
    DeviceBuffer<GuidingCell> cells;
    uint32_t cellCount = 0u;

    void EnsureAllocated() {
        if (cellCount == kGuidingGridCells) return;
        cellCount = kGuidingGridCells;
        cells.Resize(kGuidingGridCells);
        Reset();
    }

    void Reset() {
        if (cellCount > 0u) cells.Zero();
    }

    void ResetAsync(cudaStream_t stream) {
        if (cellCount > 0u) cells.ZeroAsync(stream);
    }

    GuidingCell* Data() { return cells.Data(); }
    const GuidingCell* Data() const { return cells.Data(); }
};

// SoA per-pixel backward-radiance path recording (zero atomics during shading)
struct GuidingPathBuffer {
    DeviceBuffer<uint32_t> cellKey;
    DeviceBuffer<uint32_t> hashBase;
    DeviceBuffer<uint32_t> wiOct;
    DeviceBuffer<float> betaNextLum;
    DeviceBuffer<float> prevFilmLum;
    DeviceBuffer<float> depthDeltaLum;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        cellKey.Resize(static_cast<size_t>(cap) * kGuidingMaxTrainDepth);
        hashBase.Resize(static_cast<size_t>(cap) * kGuidingMaxTrainDepth);
        wiOct.Resize(static_cast<size_t>(cap) * kGuidingMaxTrainDepth);
        betaNextLum.Resize(static_cast<size_t>(cap) * kGuidingMaxTrainDepth);
        prevFilmLum.Resize(cap);
        depthDeltaLum.Resize(static_cast<size_t>(cap) * (kGuidingMaxTrainDepth + 1u));
    }

    struct View {
        uint32_t* cellKey;
        uint32_t* hashBase;
        uint32_t* wiOct;
        float* betaNextLum;
        float* prevFilmLum;
        float* depthDeltaLum;
        uint32_t tileX;
        uint32_t tileY;
        uint32_t tileW;
        uint32_t frameWidth;
        uint32_t capacity;
    };

    View GetView(uint32_t tileX = 0u, uint32_t tileY = 0u, uint32_t tileW = 0u,
                 uint32_t frameWidth = 0u) {
        return {cellKey.Data(),
                hashBase.Data(),
                wiOct.Data(),
                betaNextLum.Data(),
                prevFilmLum.Data(),
                depthDeltaLum.Data(),
                tileX,
                tileY,
                tileW,
                frameWidth,
                capacity};
    }
};

PBRT_HD void HashGuidingKeyAndSlot(const Point3f& p, const Point3f& bMin, const Vec3f& invDiag,
                                   uint32_t* outKey, uint32_t* outSlot) {
    float qx = Clamp((p.x - bMin.x) * invDiag.x, 0.0f, 0.99999f) * 32.0f;
    float qy = Clamp((p.y - bMin.y) * invDiag.y, 0.0f, 0.99999f) * 32.0f;
    float qz = Clamp((p.z - bMin.z) * invDiag.z, 0.0f, 0.99999f) * 32.0f;
    uint32_t ix = static_cast<uint32_t>(qx);
    uint32_t iy = static_cast<uint32_t>(qy);
    uint32_t iz = static_cast<uint32_t>(qz);
    if (ix > 31u) ix = 31u;
    if (iy > 31u) iy = 31u;
    if (iz > 31u) iz = 31u;
    *outKey = 1u + (ix | (iy << 5u) | (iz << 10u));
    uint32_t h = (ix * 73856093u) ^ (iy * 19349663u) ^ (iz * 83492791u);
    *outSlot = h & (kGuidingGridCells - 1u);
}

PBRT_HD uint32_t HashGuidingCell(const Point3f& p, const Point3f& bMin, const Vec3f& invDiag) {
    uint32_t key = 0u;
    uint32_t slot = 0u;
    HashGuidingKeyAndSlot(p, bMin, invDiag, &key, &slot);
    (void)key;
    return slot;
}

PBRT_HD uint32_t FindGuidingCell(const GuidingCell* cells, const Point3f& p, const Point3f& bMin,
                                 const Vec3f& invDiag) {
    if (cells == nullptr) return kGuidingInvalidCell;
    uint32_t key = 0u;
    uint32_t h0 = 0u;
    HashGuidingKeyAndSlot(p, bMin, invDiag, &key, &h0);
    for (uint32_t s = 0u; s < kGuidingProbeSteps; ++s) {
        uint32_t slot = (h0 + s) & (kGuidingGridCells - 1u);
        if (cells[slot].cellKey == key) return slot;
        if (cells[slot].cellKey == 0u) break;
    }
    return kGuidingInvalidCell;
}

PBRT_HD uint32_t ClaimOrFindGuidingCell(GuidingCell* cells, uint32_t key, uint32_t h0) {
    if (cells == nullptr || key == 0u) return kGuidingInvalidCell;
    for (uint32_t s = 0u; s < kGuidingProbeSteps; ++s) {
        uint32_t slot = (h0 + s) & (kGuidingGridCells - 1u);
#if defined(__CUDA_ARCH__)
        uint32_t prev = atomicCAS(&cells[slot].cellKey, 0u, key);
        if (prev == 0u || prev == key) return slot;
#else
        if (cells[slot].cellKey == 0u || cells[slot].cellKey == key) {
            cells[slot].cellKey = key;
            return slot;
        }
#endif
    }
    return kGuidingInvalidCell;
}

// Numerically stable von Mises-Fisher lobe evaluation (Jakob 2012)
PBRT_HD float EvalVMF(const Vec3f& meanDir, float kappa, const Vec3f& wi) {
    if (kappa <= 1e-4f) return 0.25f * kInvPi;
    float cosTheta = Clamp(Dot(meanDir, wi), -1.0f, 1.0f);
    float eMinus2K = expf(-2.0f * kappa);
    float norm = kappa / (2.0f * kPi * fmaxf(1e-6f, 1.0f - eMinus2K));
    return norm * expf(kappa * (cosTheta - 1.0f));
}

PBRT_HD Vec3f SampleVMF(const Vec3f& meanDir, float kappa, const Vec2f& u, float* pdfOut) {
    float cosTheta = 1.0f;
    if (kappa <= 1e-4f) {
        cosTheta = 1.0f - 2.0f * u.x;
    } else {
        float w = 1.0f + logf(fmaxf(1e-7f, u.x + (1.0f - u.x) * expf(-2.0f * kappa))) / kappa;
        cosTheta = Clamp(w, -1.0f, 1.0f);
    }
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = 2.0f * kPi * u.y;
    Frame f = Frame::FromZ(meanDir);
    Vec3f wi = Normalize(f.ToWorld(Vec3f(sinTheta * cosf(phi), sinTheta * sinf(phi), cosTheta)));
    if (pdfOut != nullptr) {
        *pdfOut = EvalVMF(meanDir, kappa, wi);
    }
    return wi;
}

PBRT_HD float GuidingLobeMixWeight(const GuidingCell& cell, const Normal3f& ns,
                                   bool isTranslucent) {
    float w = Clamp(cell.mixWeight, 0.05f, 0.95f);
    if (isTranslucent) return w;
    float h0 = 0.08f + 0.92f * fmaxf(0.0f, Dot(cell.dir0, ns));
    float h1 = 0.08f + 0.92f * fmaxf(0.0f, Dot(cell.dir1, ns));
    return Clamp((w * h0) / fmaxf(1e-6f, w * h0 + (1.0f - w) * h1), 0.05f, 0.95f);
}

PBRT_HD float ComputeGuidingAlpha(const GuidingCell& cell, const Normal3f& ns, bool isTranslucent,
                                  bool isGlossy, float roughness) {
    if (cell.sampleCount < kGuidingMinSamples || cell.totalWeight < 1e-4f ||
        (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return 0.0f;
    }
    if (!isTranslucent && Dot(cell.dir0, ns) < -0.25f && Dot(cell.dir1, ns) < -0.25f &&
        cell.kappa0 > 3.0f && cell.kappa1 > 3.0f) {
        return 0.0f;
    }
    if (!isGlossy) return 0.5f;
    if (roughness < 0.08f) return 0.0f;
    return 0.5f * Clamp((roughness - 0.08f) / 0.35f, 0.0f, 1.0f);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalGuidingCellPdf(const GuidingCell& cell, const Vec3f& wi) {
    if (cell.totalWeight < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return 0.25f * kInvPi;
    }
    float w = Clamp(cell.mixWeight, 0.05f, 0.95f);
    return w * EvalVMF(cell.dir0, cell.kappa0, wi) +
           (1.0f - w) * EvalVMF(cell.dir1, cell.kappa1, wi);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    SampleGuidingMixture(const GuidingCell* cells, uint32_t cellIdx, const Vec2f& u, float uPick,
                         float* pdfOut) {
    const GuidingCell& cell = cells[cellIdx];
    if (cell.totalWeight < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return SampleVMF(Vec3f(0.0f, 1.0f, 0.0f), 0.0f, u, pdfOut);
    }
    float w = Clamp(cell.mixWeight, 0.05f, 0.95f);
    Vec3f wi = (uPick < w) ? SampleVMF(cell.dir0, cell.kappa0, u, nullptr)
                           : SampleVMF(cell.dir1, cell.kappa1, u, nullptr);
    if (pdfOut != nullptr) {
        *pdfOut = EvalGuidingCellPdf(cell, wi);
    }
    return wi;
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalGuidingCellPdfHemisphere(const GuidingCell& cell, const Normal3f& ns, bool isTranslucent,
                                 const Vec3f& wi) {
    if (cell.totalWeight < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return 0.25f * kInvPi;
    }
    float wEff = GuidingLobeMixWeight(cell, ns, isTranslucent);
    return wEff * EvalVMF(cell.dir0, cell.kappa0, wi) +
           (1.0f - wEff) * EvalVMF(cell.dir1, cell.kappa1, wi);
}

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    Vec3f
    SampleGuidingMixtureHemisphere(const GuidingCell& cell, const Normal3f& ns, bool isTranslucent,
                                   const Vec2f& u, float uPick, float* pdfOut) {
    if (cell.totalWeight < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return SampleVMF(Vec3f(0.0f, 1.0f, 0.0f), 0.0f, u, pdfOut);
    }
    float wEff = GuidingLobeMixWeight(cell, ns, isTranslucent);
    Vec3f wi = (uPick < wEff) ? SampleVMF(cell.dir0, cell.kappa0, u, nullptr)
                              : SampleVMF(cell.dir1, cell.kappa1, u, nullptr);
    if (pdfOut != nullptr) {
        *pdfOut = EvalGuidingCellPdfHemisphere(cell, ns, isTranslucent, wi);
    }
    return wi;
}

PBRT_HD void RecordGuidingSampleAtomic(GuidingCell* cells, uint32_t cellIdx, const Vec3f& wi,
                                       float weightLum) {
    if (weightLum <= 1e-6f || !isfinite(weightLum)) return;
    float wC = fminf(weightLum, 50.0f);
    GuidingCell& cell = cells[cellIdx];

    float r0 = 0.5f;
    if (cell.kappa0 > 1e-3f && cell.kappa1 > 1e-3f) {
        float wMix = Clamp(cell.mixWeight, 0.05f, 0.95f);
        float p0 = wMix * EvalVMF(cell.dir0, cell.kappa0, wi);
        float p1 = (1.0f - wMix) * EvalVMF(cell.dir1, cell.kappa1, wi);
        float pSum = p0 + p1;
        r0 = (pSum > 1e-12f) ? Clamp(p0 / pSum, 0.02f, 0.98f) : 0.5f;
    } else if (cell.sum0W <= 1e-5f) {
        r0 = 1.0f;
    } else {
        Vec3f m0(cell.sum0X / cell.sum0W, cell.sum0Y / cell.sum0W, cell.sum0Z / cell.sum0W);
        float len0 = Length(m0);
        r0 = (len0 > 1e-4f && Dot(wi, m0 / len0) < 0.35f) ? 0.05f : 0.95f;
    }
    float r1 = 1.0f - r0;
    float w0 = wC * r0;
    float w1 = wC * r1;

#if defined(__CUDA_ARCH__)
    atomicAdd(&cell.sum0X, wi.x * w0);
    atomicAdd(&cell.sum0Y, wi.y * w0);
    atomicAdd(&cell.sum0Z, wi.z * w0);
    atomicAdd(&cell.sum0W, w0);
    atomicAdd(&cell.sum1X, wi.x * w1);
    atomicAdd(&cell.sum1Y, wi.y * w1);
    atomicAdd(&cell.sum1Z, wi.z * w1);
    atomicAdd(&cell.sum1W, w1);
    atomicAdd(&cell.sampleCount, 1u);
    atomicAdd(&cell.iterSamples, 1.0f);
#else
    cell.sum0X += wi.x * w0;
    cell.sum0Y += wi.y * w0;
    cell.sum0Z += wi.z * w0;
    cell.sum0W += w0;
    cell.sum1X += wi.x * w1;
    cell.sum1Y += wi.y * w1;
    cell.sum1Z += wi.z * w1;
    cell.sum1W += w1;
    cell.sampleCount += 1u;
    cell.iterSamples += 1.0f;
#endif
}

PBRT_HD void FinalizeGuidingCellStats(GuidingCell* cell) {
    float totW = cell->sum0W + cell->sum1W;
    if (totW <= 1e-5f) return;

    float maxKappa = Clamp(2.0f + 0.5f * static_cast<float>(cell->sampleCount), 2.0f, 64.0f);

    if (cell->sum0W > 1e-5f) {
        Vec3f mean0(cell->sum0X / cell->sum0W, cell->sum0Y / cell->sum0W,
                    cell->sum0Z / cell->sum0W);
        float r0 = Length(mean0);
        if (r0 > 1e-4f) {
            cell->dir0 = mean0 / r0;
            float rC = Clamp(r0, 0.01f, 0.985f);
            // Banerjee (2005) spherical vMF concentration estimate
            cell->kappa0 = Clamp(rC * (3.0f - rC * rC) / (1.0f - rC * rC), 0.25f, maxKappa);
        }
    }

    if (cell->sum1W > 1e-5f) {
        Vec3f mean1(cell->sum1X / cell->sum1W, cell->sum1Y / cell->sum1W,
                    cell->sum1Z / cell->sum1W);
        float r1 = Length(mean1);
        if (r1 > 1e-4f) {
            cell->dir1 = mean1 / r1;
            float rC = Clamp(r1, 0.01f, 0.985f);
            cell->kappa1 = Clamp(rC * (3.0f - rC * rC) / (1.0f - rC * rC), 0.25f, maxKappa);
        }
        cell->mixWeight = Clamp(cell->sum0W / fmaxf(1e-6f, totW), 0.05f, 0.95f);
    } else if (cell->kappa0 > 1e-3f) {
        cell->dir1 = cell->dir0;
        cell->kappa1 = fmaxf(0.25f, cell->kappa0 * 0.25f);
        cell->mixWeight = 0.95f;
    }

    cell->totalWeight = totW;
    if (cell->totalWeight > 32.0f) {
        cell->sum0X *= 0.90f;
        cell->sum0Y *= 0.90f;
        cell->sum0Z *= 0.90f;
        cell->sum0W *= 0.90f;
        cell->sum1X *= 0.90f;
        cell->sum1Y *= 0.90f;
        cell->sum1Z *= 0.90f;
        cell->sum1W *= 0.90f;
    }
    cell->iterSamples = 0.0f;
}

} // namespace pbrt
