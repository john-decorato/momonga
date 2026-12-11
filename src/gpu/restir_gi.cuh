#pragma once

#include "core/device_buffer.cuh"
#include "core/math.cuh"
#include "gpu/restir_di.cuh"
#include "materials/bsdf_eval.cuh"
#include "scene/scene.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace pbrt {

inline constexpr uint32_t kRestirGiMaxM = 20u;

enum class GiReservoirState : uint8_t {
    kInvalid = 0u,
    kEmpty = 1u,
    kHasSample = 2u,
};

struct GiReservoirBuffer {
    DeviceBuffer<float4> xsPad;    // xyz = xs, w = sample heroLambda (0 if RGB)
    DeviceBuffer<float4> loW;      // xyz = Lo(xs -> xv), w = reservoir weight W
    DeviceBuffer<float> targetPdf; // cached pHat at owner vertex (for RIS/GRIS MIS)
    DeviceBuffer<uint32_t> nsOct;  // face-forwarded surface normal at xs
    DeviceBuffer<uint32_t> M;
    DeviceBuffer<GiReservoirState> valid;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        xsPad.Resize(cap);
        loW.Resize(cap);
        targetPdf.Resize(cap);
        nsOct.Resize(cap);
        M.Resize(cap);
        valid.Resize(cap);
        Zero();
    }

    void Zero() {
        if (capacity == 0u) return;
        xsPad.Zero();
        loW.Zero();
        targetPdf.Zero();
        nsOct.Zero();
        M.Zero();
        valid.Zero();
    }

    void ZeroAsync(cudaStream_t stream) {
        if (capacity == 0u) return;
        valid.ZeroAsync(stream);
        M.ZeroAsync(stream);
        targetPdf.ZeroAsync(stream);
        loW.ZeroAsync(stream);
    }

    struct View {
        float4* xsPad;
        float4* loW;
        float* targetPdf;
        uint32_t* nsOct;
        uint32_t* M;
        GiReservoirState* valid;
        uint32_t capacity;
    };

    View GetView() {
        return {xsPad.Data(), loW.Data(),   targetPdf.Data(), nsOct.Data(),
                M.Data(),     valid.Data(), capacity};
    }
};

struct GiSnapshotBuffer {
    DeviceBuffer<float> snapR, snapG, snapB;
    DeviceBuffer<float> snapDirR, snapDirG, snapDirB;
    DeviceBuffer<float4> bounceBetaPdf; // xyz = bounceBeta (after depth 0 BSDF & RR), w = effPdf
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        snapR.Resize(cap);
        snapG.Resize(cap);
        snapB.Resize(cap);
        snapDirR.Resize(cap);
        snapDirG.Resize(cap);
        snapDirB.Resize(cap);
        bounceBetaPdf.Resize(cap);
        Zero();
    }

    void Zero() {
        if (capacity == 0u) return;
        snapR.Zero();
        snapG.Zero();
        snapB.Zero();
        snapDirR.Zero();
        snapDirG.Zero();
        snapDirB.Zero();
        bounceBetaPdf.Zero();
    }

    struct CaptureView {
        float4* bounceBetaPdf;
        GiReservoirState* giValid;
        uint32_t capacity;
    };

    struct View {
        float* snapR;
        float* snapG;
        float* snapB;
        float* snapDirR;
        float* snapDirG;
        float* snapDirB;
        float4* bounceBetaPdf;
        uint32_t capacity;
    };

    View GetView() {
        return {snapR.Data(),    snapG.Data(),    snapB.Data(),         snapDirR.Data(),
                snapDirG.Data(), snapDirB.Data(), bounceBetaPdf.Data(), capacity};
    }
};

// ReSTIR GI Jacobian determinant for path shift x_vOld -> x_vNew connecting to fixed x_s.
// Same-side normal check prevents thin-wall leaking; symmetric [0.1, 10] bound rejects spikes.
PBRT_HD float ComputeGiShiftJacobian(const Point3f& xvNew, const Point3f& xvOld, const Point3f& xs,
                                     const Normal3f& ns) {
    Vec3f dOld = xs - xvOld;
    Vec3f dNew = xs - xvNew;
    float dist2Old = LengthSquared(dOld);
    float dist2New = LengthSquared(dNew);
    if (dist2Old < 1e-6f || dist2New < 1e-6f) return 0.0f;
    Vec3f wOld = dOld / sqrtf(dist2Old);
    Vec3f wNew = dNew / sqrtf(dist2New);
    float cosOld = Dot(ns, -wOld);
    float cosNew = Dot(ns, -wNew);
    if (cosOld <= 1e-4f || cosNew <= 1e-4f) return 0.0f;
    float j = (cosNew / cosOld) * (dist2Old / dist2New);
    if (!(j >= 0.1f && j <= 10.0f) || !isfinite(j)) return 0.0f;
    return j;
}

// Evaluates full post-shaded Matte/Glossy BSDF at primary G-buffer vertex pix toward x_s with
// error-bounded ray origin offset.
PBRT_D_NOINLINE float EvalGiSample(const DeviceSceneView& scene, const PrimaryGBuffer::View& gb,
                                   uint32_t pix, const Point3f& xs, const Vec3f& lo,
                                   float sampleLambda, Vec3f* outWi, Vec3f* outContrib,
                                   float* outTMax, Point3f* outShadowOrig) {
    *outWi = Vec3f(0.0f, 1.0f, 0.0f);
    *outContrib = Vec3f(0.0f);
    *outTMax = 0.0f;
    *outShadowOrig = Point3f(0.0f);
    if (pix >= gb.capacity || (gb.valid[pix] & kGbFlagGiValid) == 0u) return 0.0f;
    if (Luminance(lo) <= 0.0f && MaxComponent(lo) <= 0.0f) return 0.0f;

    Point3f xv(0.0f);
    float errDist = 0.0f;
    Normal3f ng(0.0f, 1.0f, 0.0f);
    Normal3f ns(0.0f, 1.0f, 0.0f);
    Vec3f wo(0.0f, 1.0f, 0.0f);
    Vec3f dpdu(1.0f, 0.0f, 0.0f);
    GpuMaterial mat{};
    LoadGBufferMaterial(scene, gb, pix, &mat, &xv, &errDist, &ng, &ns, &wo, &dpdu);
    (void)sampleLambda;

    Vec3f toS = xs - xv;
    float d2 = LengthSquared(toS);
    if (d2 <= 1e-10f) return 0.0f;
    Vec3f dirEst = toS / sqrtf(d2);

    Point3f sOrig = OffsetRayOriginDist(xv, errDist, ng, dirEst);
    Vec3f seg = xs - sOrig;
    float segLen2 = LengthSquared(seg);
    if (segLen2 <= 1e-10f) return 0.0f;
    float segLen = sqrtf(segLen2);
    Vec3f wi = seg / segLen;
    float cosSurf = Dot(ns, wi);
    if (cosSurf <= 1e-5f) return 0.0f;

    Frame frame = (fabsf(mat.roughness - mat.roughnessV) > 1e-4f) ? Frame::FromZAndTangent(ns, dpdu)
                                                                  : Frame::FromZ(ns);
    Vec3f woLocal = frame.ToLocal(wo);
    Vec3f wiLocal = frame.ToLocal(wi);
    const GpuMaterialExt* matExt =
        (scene.materialExt != nullptr && (mat.flags & kMatFlagHasExt) != 0u)
            ? &scene.materialExt[gb.matId[pix]]
            : nullptr;
    Vec3f f = (static_cast<MaterialCategory>(mat.category) == MaterialCategory::kMatte)
                  ? EvalMatteBSDF(mat, woLocal, wiLocal, nullptr)
                  : EvalGlossyBSDF(mat, woLocal, wiLocal, nullptr, matExt, scene.sheenLtcLut);
    Vec3f contrib = f * lo * cosSurf;
    if (!IsFinite(contrib)) return 0.0f;
    float pHat = Luminance(contrib);
    if (!(pHat > 0.0f)) return 0.0f;

    *outWi = wi;
    *outContrib = contrib;
    *outTMax = segLen * 0.998f;
    *outShadowOrig = sOrig;
    return pHat;
}

} // namespace pbrt
