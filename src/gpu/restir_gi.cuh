#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/restir_di.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kRestirGiMaxM = 20u;

struct GiReservoirBuffer {
    DeviceBuffer<float> xvX, xvY, xvZ;
    DeviceBuffer<uint32_t> nvOct;
    DeviceBuffer<float> albR, albG, albB;
    DeviceBuffer<float> xsX, xsY, xsZ;
    DeviceBuffer<uint32_t> nsOct;
    DeviceBuffer<float> loR, loG, loB;
    DeviceBuffer<float> sourcePdf;
    DeviceBuffer<float> W;
    DeviceBuffer<uint32_t> M;
    DeviceBuffer<uint8_t> valid;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        xvX.Resize(cap);
        xvY.Resize(cap);
        xvZ.Resize(cap);
        nvOct.Resize(cap);
        albR.Resize(cap);
        albG.Resize(cap);
        albB.Resize(cap);
        xsX.Resize(cap);
        xsY.Resize(cap);
        xsZ.Resize(cap);
        nsOct.Resize(cap);
        loR.Resize(cap);
        loG.Resize(cap);
        loB.Resize(cap);
        sourcePdf.Resize(cap);
        W.Resize(cap);
        M.Resize(cap);
        valid.Resize(cap);
    }

    void ZeroAsync(cudaStream_t stream) {
        if (capacity == 0u) return;
        valid.ZeroAsync(stream);
        M.ZeroAsync(stream);
        W.ZeroAsync(stream);
        loR.ZeroAsync(stream);
        loG.ZeroAsync(stream);
        loB.ZeroAsync(stream);
    }

    struct View {
        float* xvX;
        float* xvY;
        float* xvZ;
        uint32_t* nvOct;
        float* albR;
        float* albG;
        float* albB;
        float* xsX;
        float* xsY;
        float* xsZ;
        uint32_t* nsOct;
        float* loR;
        float* loG;
        float* loB;
        float* sourcePdf;
        float* W;
        uint32_t* M;
        uint8_t* valid;
        uint32_t capacity;
    };

    View GetView() {
        return {xvX.Data(),   xvY.Data(),  xvZ.Data(),   nvOct.Data(), albR.Data(),
                albG.Data(),  albB.Data(), xsX.Data(),   xsY.Data(),   xsZ.Data(),
                nsOct.Data(), loR.Data(),  loG.Data(),   loB.Data(),   sourcePdf.Data(),
                W.Data(),     M.Data(),    valid.Data(), capacity};
    }
};

struct GiSnapshotBuffer {
    DeviceBuffer<float> snapR, snapG, snapB;
    DeviceBuffer<uint8_t> captured;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        snapR.Resize(cap);
        snapG.Resize(cap);
        snapB.Resize(cap);
        captured.Resize(cap);
    }

    struct View {
        float* snapR;
        float* snapG;
        float* snapB;
        uint8_t* captured;
        uint32_t capacity;
    };

    View GetView() { return {snapR.Data(), snapG.Data(), snapB.Data(), captured.Data(), capacity}; }
};

// ReSTIR GI Jacobian determinant for path shift x_vOld -> x_vNew connecting to x_s
PBRT_HD float ComputeGiShiftJacobian(const Point3f& xvNew, const Point3f& xvOld, const Point3f& xs,
                                     const Normal3f& ns) {
    Vec3f dOld = xs - xvOld;
    Vec3f dNew = xs - xvNew;
    float dist2Old = LengthSquared(dOld);
    float dist2New = LengthSquared(dNew);
    if (dist2Old < 1e-6f || dist2New < 1e-6f) return 0.0f;
    Vec3f wOld = dOld / sqrtf(dist2Old);
    Vec3f wNew = dNew / sqrtf(dist2New);
    float cosOld = fabsf(Dot(ns, -wOld));
    float cosNew = fabsf(Dot(ns, -wNew));
    if (cosOld < 1e-4f || cosNew < 1e-4f) return 0.0f;
    float j = (cosNew / cosOld) * (dist2Old / dist2New);
    return Clamp(j, 0.05f, 20.0f);
}

// Simple Lambertian-proxy target PDF for ReSTIR GI reservoir weighting
PBRT_HD float EvalGiTargetPdf(const Normal3f& nv, const Vec3f& alb, const Point3f& xv,
                              const Point3f& xs, const Vec3f& lo) {
    Vec3f dir = xs - xv;
    float d2 = LengthSquared(dir);
    if (d2 < 1e-6f) return 0.0f;
    Vec3f wi = dir / sqrtf(d2);
    float cosN = fmaxf(0.0f, Dot(nv, wi));
    if (cosN <= 0.0f) return 0.0f;
    Vec3f f = alb * kInvPi;
    return Luminance(f * lo) * cosN;
}

} // namespace pbrt
