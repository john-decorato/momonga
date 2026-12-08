#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kGuidingGridCells = 65536u;

struct alignas(16) GuidingCell {
    float sumX = 0.0f;
    float sumY = 0.0f;
    float sumZ = 0.0f;
    float sumW = 0.0f;
    Vec3f dir0{0.0f, 1.0f, 0.0f};
    float kappa0 = 0.0f;
    Vec3f dir1{0.0f, 1.0f, 0.0f};
    float kappa1 = 0.0f;
    float mixWeight = 0.5f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
    float pad2 = 0.0f;
};
static_assert(sizeof(GuidingCell) == 64, "GuidingCell must be 64 bytes");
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

    GuidingCell* Data() { return cells.Data(); }
    const GuidingCell* Data() const { return cells.Data(); }
};

struct GuidingTrainQueue {
    DeviceBuffer<uint32_t> cellIdx;
    DeviceBuffer<float> wx, wy, wz;
    DeviceBuffer<float> weight;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        cellIdx.Resize(cap);
        wx.Resize(cap);
        wy.Resize(cap);
        wz.Resize(cap);
        weight.Resize(cap);
        count.Resize(1);
    }

    struct View {
        uint32_t* cellIdx;
        float* wx;
        float* wy;
        float* wz;
        float* weight;
        uint32_t* count;
        uint32_t capacity;
    };

    View GetView() {
        return {cellIdx.Data(), wx.Data(),    wy.Data(), wz.Data(),
                weight.Data(),  count.Data(), capacity};
    }
};

PBRT_HD uint32_t HashGuidingCell(const Point3f& p, const Point3f& bMin, const Vec3f& invDiag) {
    float qx = Clamp((p.x - bMin.x) * invDiag.x, 0.0f, 0.9999f) * 48.0f;
    float qy = Clamp((p.y - bMin.y) * invDiag.y, 0.0f, 0.9999f) * 48.0f;
    float qz = Clamp((p.z - bMin.z) * invDiag.z, 0.0f, 0.9999f) * 48.0f;
    uint32_t ix = static_cast<uint32_t>(qx);
    uint32_t iy = static_cast<uint32_t>(qy);
    uint32_t iz = static_cast<uint32_t>(qz);
    uint32_t h = (ix * 73856093u) ^ (iy * 19349663u) ^ (iz * 83492791u);
    return h & (kGuidingGridCells - 1u);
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

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
    float
    EvalGuidingCellPdf(const GuidingCell& cell, const Vec3f& wi) {
    if (cell.sumW < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return 0.25f * kInvPi;
    }
    float w = Clamp(cell.mixWeight, 0.1f, 0.9f);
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
    if (cell.sumW < 1e-4f || (cell.kappa0 <= 1e-3f && cell.kappa1 <= 1e-3f)) {
        return SampleVMF(Vec3f(0.0f, 1.0f, 0.0f), 0.0f, u, pdfOut);
    }
    float w = Clamp(cell.mixWeight, 0.1f, 0.9f);
    Vec3f wi = (uPick < w) ? SampleVMF(cell.dir0, cell.kappa0, u, nullptr)
                           : SampleVMF(cell.dir1, cell.kappa1, u, nullptr);
    if (pdfOut != nullptr) {
        *pdfOut = EvalGuidingCellPdf(cell, wi);
    }
    return wi;
}

PBRT_HD void RecordGuidingSampleAtomic(GuidingCell* cells, uint32_t cellIdx, const Vec3f& wi,
                                       float weightLum) {
    if (weightLum <= 1e-6f || !isfinite(weightLum)) return;
    float wC = fminf(weightLum, 25.0f);
#if defined(__CUDA_ARCH__)
    atomicAdd(&cells[cellIdx].sumX, wi.x * wC);
    atomicAdd(&cells[cellIdx].sumY, wi.y * wC);
    atomicAdd(&cells[cellIdx].sumZ, wi.z * wC);
    atomicAdd(&cells[cellIdx].sumW, wC);
#else
    cells[cellIdx].sumX += wi.x * wC;
    cells[cellIdx].sumY += wi.y * wC;
    cells[cellIdx].sumZ += wi.z * wC;
    cells[cellIdx].sumW += wC;
#endif
}

PBRT_HD void FinalizeGuidingCellStats(GuidingCell* cell) {
    if (cell->sumW <= 1e-5f) return;
    Vec3f meanV(cell->sumX / cell->sumW, cell->sumY / cell->sumW, cell->sumZ / cell->sumW);
    float r = Length(meanV);
    if (r > 1e-4f) {
        cell->dir1 = cell->dir0;
        cell->kappa1 = fmaxf(0.5f, cell->kappa0 * 0.4f);
        cell->dir0 = meanV / r;
        float rClamp = Clamp(r, 0.01f, 0.96f);
        // Banerjee (2005) spherical vMF concentration estimate
        cell->kappa0 =
            Clamp(rClamp * (3.0f - rClamp * rClamp) / (1.0f - rClamp * rClamp), 0.5f, 64.0f);
        cell->mixWeight = 0.7f;
    }
}

} // namespace pbrt
