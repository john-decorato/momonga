#include "test_kernels.hpp"

#include "accel/cwbvh_traversal.cuh"
#include "core/cuda_check.cuh"
#include "core/interval.cuh"

namespace pbrt_test_kernels {

using namespace pbrt;

__global__ void OracleBVHKernel(const CWBVHNode* nodes, const TriGeom* tris, uint32_t triCount,
                                const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    __shared__ uint32_t sStackBase[kCWBVHSharedStackDepth * 128];
    __shared__ uint16_t sStackMask[kCWBVHSharedStackDepth * 128];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rayCount) return;

    Ray r = rays[idx];
    RayHit bvhHit = IntersectCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u);

    RayHit bruteHit;
    Ray bruteRay = r;
    for (uint32_t t = 0; t < triCount; ++t) {
        if (IntersectTriangleWatertight(bruteRay, tris[t], t, &bruteHit)) {
            bruteRay.tMax = bruteHit.t;
        }
    }

    bool match = (bvhHit.hit == bruteHit.hit);
    if (match && bvhHit.hit && fabsf(bvhHit.t - bruteHit.t) > 1e-4f) {
        match = false;
    }

    if (bvhHit.hit) {
        Ray occRay(r.o, r.d, bvhHit.t * 0.999f);
        if (OccludedCWBVHShared(nodes, tris, occRay, sStackBase, sStackMask, 128u)) {
            match = false;
        }
        Ray occRayHit(r.o, r.d, bvhHit.t * 1.001f);
        if (!OccludedCWBVHShared(nodes, tris, occRayHit, sStackBase, sStackMask, 128u)) {
            match = false;
        }
    } else if (OccludedCWBVHShared(nodes, tris, r, sStackBase, sStackMask, 128u)) {
        match = false;
    }

    if (!match) {
        atomicAdd(mismatchCount, 1u);
    }
}

void LaunchOracleBVH(const CWBVHNode* nodes, const TriGeom* tris, uint32_t triCount,
                     const Ray* rays, uint32_t rayCount, uint32_t* mismatchCount) {
    uint32_t grid = (rayCount + 127u) / 128u;
    OracleBVHKernel<<<grid, 128>>>(nodes, tris, triCount, rays, rayCount, mismatchCount);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

__global__ void P52DeviceInverseKernel(const P52DeviceMathInputs* in, P52DeviceMathOutputs* out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    bool illOk = false;
    out->illCondInv = in->illCondMat.Inverse(&illOk);
    out->illCondInvertible = illOk ? 1u : 0u;

    bool tinyOk = false;
    out->tinyDetInv = in->tinyDetMat.Inverse(&tinyOk);
    out->tinyDetInvertible = tinyOk ? 1u : 0u;

    bool singOk = true;
    out->singularInv = in->singularMat.Inverse(&singOk);
    out->singularInvertible = singOk ? 1u : 0u;
}

__global__ void P52DeviceTransformKernel(const P52DeviceMathInputs* in, P52DeviceMathOutputs* out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    Transform xf = Transform::Translate(Vec3f(3.0f, -5.0f, 7.0f)) *
                   Transform::Rotate(33.0f, Vec3f(1.0f, 2.0f, 3.0f)) *
                   Transform::Scale(2.0f, 0.5f, 4.0f);
    out->composedXf = xf;

    Vec3f ptErr;
    out->ptOut = xf.ApplyPoint(in->testPoint, &ptErr);
    out->ptErrOut = ptErr;

    Vec3f propErr;
    out->ptPropOut = xf.ApplyPoint(in->testPoint, in->testPointErrIn, &propErr);
    out->ptPropErrOut = propErr;

    out->vecOut = xf(in->testVec);
    out->normOut = xf(in->testNormal);
    out->normTangentDot = Dot(out->normOut, xf(in->testTangent));
    out->rayDiffOut = xf(in->testRayDiff);
    out->boundsOut = xf(in->testBounds);

    Transform look = Transform::LookAt(Point3f(3.0f, 4.0f, 5.0f), Point3f(0.0f, 1.0f, -2.0f),
                                       Vec3f(0.0f, 1.0f, 0.0f));
    out->lookAtTargetOut = look(Point3f(0.0f, 1.0f, -2.0f));

    Transform ortho = Transform::Orthographic(2.0f, 102.0f);
    out->orthoMidOut = ortho(Point3f(3.0f, -4.0f, 52.0f));

    Transform persp = Transform::Perspective(90.0f, 1.0f, 101.0f);
    Point3f sampleP(1.5f, -0.8f, 10.0f);
    out->perspRoundTripOut = persp.Inverse()(persp(sampleP));

    uint32_t flags = 0u;
    if (Transform::Identity().IsIdentity()) flags |= 1u;
    if (xf.HasScale()) flags |= 2u;
    if (!look.HasScale()) flags |= 4u;
    if (!look.SwapsHandedness()) flags |= 8u;
    if (Transform::Scale(-1.0f, 1.0f, 1.0f).SwapsHandedness()) flags |= 16u;
    if (xf.Inverse().Inverse() == xf) flags |= 32u;
    out->transformFlagsMask = flags;
}

__global__ void P52DeviceAnimatedKernel(const P52DeviceMathInputs* in,
                                        const GpuDecomposedTransform* viewKeys,
                                        uint32_t viewKeyCount, P52DeviceMathOutputs* out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    FixedAnimatedTransform fixed(in->animStart, in->animStartTime, in->animEnd, in->animEndTime);
    FixedAnimatedTransform staticFixed(in->animStart, 0.0f, in->animStart, 1.0f);
    out->fixedHasMotion = fixed.HasMotion() ? 1u : 0u;
    out->fixedStaticHasMotion = staticFixed.HasMotion() ? 1u : 0u;

    float tf = in->animEvalTime;
    out->fixedAnimPt = fixed(tf, in->testPoint);
    out->fixedAnimVec = fixed(tf, in->testVec);
    out->fixedAnimNorm = fixed(tf, in->testNormal);
    out->fixedAnimRay = fixed(tf, static_cast<const Ray&>(in->testRayDiff));
    out->fixedMotionBounds = fixed.MotionBounds(in->testBounds, in->animStartTime, in->animEndTime);

    AnimatedTransformView view{viewKeys, viewKeyCount};
    out->viewHasMotion = view.HasMotion() ? 1u : 0u;
    float tv = in->viewEvalTime;
    out->viewAnimPt = view(tv, in->testPoint);
    out->viewAnimVec = view(tv, in->testVec);
    out->viewAnimNorm = view(tv, in->testNormal);
    out->viewAnimRay = view(tv, static_cast<const Ray&>(in->testRayDiff));
    out->viewMotionBounds = view.MotionBounds(in->testBounds, in->viewT0, in->viewT1);
}

__global__ void P52DeviceIntervalMathKernel(const P52DeviceMathInputs* in,
                                            P52DeviceMathOutputs* out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    float af = 4096.0f + 0.125f;
    float bf = 4096.0f + 0.125f;
    float cf = 4096.0f;
    float df = 4096.0f + 0.25f;
    out->dopF32 = DifferenceOfProducts(af, bf, cf, df);
    out->sopF32 = SumOfProducts(af, bf, -cf, df);

    double ad = 1e8 + 0.125;                            // gpu-lint: allow-fp64
    double bd = 1e8 + 0.125;                            // gpu-lint: allow-fp64
    double cd = 1e8;                                    // gpu-lint: allow-fp64
    double dd = 1e8 + 0.25;                             // gpu-lint: allow-fp64
    out->dopF64 = DifferenceOfProducts(ad, bd, cd, dd); // gpu-lint: allow-fp64
    out->sopF64 = SumOfProducts(ad, bd, -cd, dd);       // gpu-lint: allow-fp64

    Interval ivA = Interval::FromValueAndError(3.0f, 1e-4f);
    Interval ivB = Interval::FromValueAndError(-2.0f, 2e-4f);
    out->ivChain = FMA(ivA, ivB, Interval(10.0f)) / Interval(3.0f);

    Interval it0, it1;
    bool ivOk = Quadratic(Interval(1.0f), Interval(-1e4f), Interval(1.0f), &it0, &it1);
    out->ivQuadOk = ivOk ? 1u : 0u;
    out->ivRoot0 = it0;
    out->ivRoot1 = it1;

    EFloat et0, et1;
    bool efOk = Quadratic(EFloat(1.0f), EFloat(-1e4f), EFloat(1.0f), &et0, &et1);
    out->efQuadOk = efOk ? 1u : 0u;
    out->efRoot0 = et0;
    out->efRoot1 = et1;

    GpuRayDiff packed = in->testRayDiff.ToGpuRayDiff();
    RayDifferential rt = RayDifferential::FromRayAndGpuDiff(in->testRayDiff, packed);
    rt.ScaleDifferentials(0.5f);
    out->scaledRayDiffOut = rt;
}

void LaunchP52DeviceMathVerification(const P52DeviceMathInputs* dInputs,
                                     const GpuDecomposedTransform* dViewKeys, uint32_t viewKeyCount,
                                     P52DeviceMathOutputs* dOutputs) {
    P52DeviceInverseKernel<<<1, 1>>>(dInputs, dOutputs);
    CUDA_CHECK_LAST();
    P52DeviceTransformKernel<<<1, 1>>>(dInputs, dOutputs);
    CUDA_CHECK_LAST();
    P52DeviceAnimatedKernel<<<1, 1>>>(dInputs, dViewKeys, viewKeyCount, dOutputs);
    CUDA_CHECK_LAST();
    P52DeviceIntervalMathKernel<<<1, 1>>>(dInputs, dOutputs);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

PBRT_HD uint32_t PackClosureSampleFlags(const ClosureSample& s, bool terminateSecondary = false) {
    uint32_t flags = 0u;
    if (s.valid) flags |= 1u << 0u;
    if (s.isDelta) flags |= 1u << 1u;
    if (s.isTransmission) flags |= 1u << 2u;
    if (s.isDiffuse) flags |= 1u << 3u;
    if (terminateSecondary) flags |= 1u << 4u;
    return flags;
}

__global__ __launch_bounds__(128,
                             2) void TestClosureStage2StandardRgbKernel(DeviceSceneView scene,
                                                                        ClosureQueue::View q,
                                                                        ClosureStage2Params params,
                                                                        ClosureStage2Result* out) {
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = Normalize(params.wiLocal);

        uint32_t topMedMatId =
            LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
        ClosureEvalContext ctx = ToClosureEvalContext(
            MakeClosureSpectralContext(scene, topMedMatId, 0xFFFFFFFFu, params.layerSeed));

        ClosureEvalResult ev = EvalClosureStandard(c, woLocal, wiLocal, ctx, params.lobeMask);
        out[i].rgbEvalF = ev.f;
        out[i].rgbEvalPdfFwd = ev.pdfFwd;
        out[i].rgbEvalPdfRev = ev.pdfRev;

        ClosureSample sp =
            SampleClosureStandard(c, woLocal, params.uSample, params.uChoice, ctx, params.lobeMask);
        out[i].rgbSampleWi = sp.wiLocal;
        out[i].rgbSampleF = sp.f;
        out[i].rgbSamplePdfFwd = sp.pdfFwd;
        out[i].rgbSamplePdfRev = sp.pdfRev;
        out[i].rgbSampleFlags = PackClosureSampleFlags(sp, false);
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2StandardSpectralKernel(
    DeviceSceneView scene, ClosureQueue::View q, ClosureStage2Params params,
    ClosureStage2Result* out) {
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = Normalize(params.wiLocal);

        uint32_t topMedMatId =
            LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
        ClosureSpectralContext sctx =
            MakeClosureSpectralContext(scene, topMedMatId, 0xFFFFFFFFu, params.layerSeed);
        float heroLam = (q.heroLambda != nullptr && q.heroLambda[i] != 0.0f)
                            ? q.heroLambda[i]
                            : params.defaultHeroLambda;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLam, &sw);

        ClosureSpectralEvalResult sev =
            EvalClosureStandardSpectral4(c, woLocal, wiLocal, sw, sctx, params.lobeMask);
        out[i].specEvalF4 = sev.f4;
        out[i].specEvalPdfFwd = sev.pdfFwd;
        out[i].specEvalPdfRev = sev.pdfRev;

        ClosureSpectralSample ssp = SampleClosureStandardSpectral4(
            c, woLocal, params.uSample, params.uChoice, sw, sctx, params.lobeMask);
        out[i].specSampleWi = ssp.sample.wiLocal;
        out[i].specSampleW4 = ssp.w4;
        out[i].specSamplePdfFwd = ssp.sample.pdfFwd;
        out[i].specSamplePdfRev = ssp.sample.pdfRev;
        out[i].specSampleFlags = PackClosureSampleFlags(ssp.sample, ssp.terminateSecondary);
    }
}

PBRT_D ClosureSpectralContext MakeSpecialStage2ContextFromFlagsDev(
    const DeviceSceneView& scene, const ClosureQueues::View& queues, uint32_t i, uint32_t cFlags,
    uint32_t layerSeed) {
    const ClosureQueue::View& q = queues.special;
    uint32_t topMedMatId =
        LoadTopDielectricMatId(q.medStackIds, q.medStackMeta, q.capacity, i, scene.materials);
    ClosureSpectralContext sctx =
        MakeClosureSpectralContext(scene, topMedMatId, 0xFFFFFFFFu, layerSeed);
    if ((cFlags & kClosureFlagLayered) != 0u && queues.layeredBotMat != nullptr) {
        sctx.layeredBotMat = &queues.layeredBotMat[i];
        if ((q.hitFlags[i] & kClosureHitFlagHasLayeredBotExt) != 0u &&
            queues.layeredBotExt != nullptr) {
            sctx.layeredBotExt = &queues.layeredBotExt[i];
        }
    }
    return sctx;
}

PBRT_D ClosureSpectralContext MakeSpecialStage2ContextDev(const DeviceSceneView& scene,
                                                          const ClosureQueues::View& queues,
                                                          uint32_t i, const SurfaceClosure& c,
                                                          uint32_t layerSeed) {
    return MakeSpecialStage2ContextFromFlagsDev(scene, queues, i, c.flags, layerSeed);
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialEvalRgbKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = Normalize(params.wiLocal);
        ClosureEvalContext ctx = ToClosureEvalContext(
            MakeSpecialStage2ContextDev(scene, queues, i, c, params.layerSeed));

        ClosureEvalResult ev = EvalClosure(c, woLocal, wiLocal, ctx, params.lobeMask);
        out[i].rgbEvalF = ev.f;
        out[i].rgbEvalPdfFwd = ev.pdfFwd;
        out[i].rgbEvalPdfRev = ev.pdfRev;
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialSampleRgbKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        ClosureEvalContext ctx = ToClosureEvalContext(
            MakeSpecialStage2ContextDev(scene, queues, i, c, params.layerSeed));

        ClosureSample sp =
            SampleClosure(c, woLocal, params.uSample, params.uChoice, ctx, params.lobeMask);
        out[i].rgbSampleWi = sp.wiLocal;
        out[i].rgbSampleF = sp.f;
        out[i].rgbSamplePdfFwd = sp.pdfFwd;
        out[i].rgbSamplePdfRev = sp.pdfRev;
        out[i].rgbSampleFlags = PackClosureSampleFlags(sp, false);
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialEvalSpectralKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        Vec3f wiLocal = Normalize(params.wiLocal);
        ClosureSpectralContext sctx =
            MakeSpecialStage2ContextDev(scene, queues, i, c, params.layerSeed);
        float heroLam = (q.heroLambda != nullptr && q.heroLambda[i] != 0.0f)
                            ? q.heroLambda[i]
                            : params.defaultHeroLambda;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLam, &sw);

        ClosureSpectralEvalResult sev =
            EvalClosureSpectral4(c, woLocal, wiLocal, sw, sctx, params.lobeMask);
        out[i].specEvalF4 = sev.f4;
        out[i].specEvalPdfFwd = sev.pdfFwd;
        out[i].specEvalPdfRev = sev.pdfRev;
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialSampleSpectralNonLayeredKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if ((LoadClosureHeader0(q, i).x & kClosureFlagLayered) != 0u) continue;
        SurfaceClosure c{};
        LoadClosureSoADev(q, i, &c);
        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        ClosureSpectralContext sctx =
            MakeSpecialStage2ContextDev(scene, queues, i, c, params.layerSeed);
        float heroLam = (q.heroLambda != nullptr && q.heroLambda[i] != 0.0f)
                            ? q.heroLambda[i]
                            : params.defaultHeroLambda;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLam, &sw);

        ClosureSpectralSample ssp{};
        if (c.lobeCount == 1u &&
            static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kHair) {
            ssp = SampleClosureHairSpectral4T<true>(c, woLocal, params.uSample, params.uChoice, sw,
                                                    sctx, params.lobeMask);
        } else if (c.lobeCount == 1u &&
                   static_cast<ClosureLobeKind>(c.lobes[0].kind) == ClosureLobeKind::kSubsurface) {
            const ClosureLobe& lobe = c.lobes[0];
            if (params.lobeMask != 0u &&
                closure_detail::LobeMatchesMask(lobe.flags, params.lobeMask) && woLocal.z > 1e-6f) {
                Vec3f wi = SampleCosineHemisphere(params.uSample);
                if (wi.z > 1e-6f &&
                    closure_detail::DirectionMatchesMask(woLocal, wi, params.lobeMask)) {
                    GpuMaterialSpectral ms =
                        closure_detail::LookupSpectralEntry(sctx, c.sourceMatId);
                    float4 alb4 =
                        closure_detail::EvalRgbOrSpd4Ctx(sctx, lobe.colorA, ms.albedoSpdId, sw);
                    float4 f4 = EvalEonDiffuseT<float4>(alb4, lobe.roughnessU, woLocal, wi);
                    f4 = closure_detail::ScaleF4(
                        sw.secondaryTerminated ? closure_detail::TermSec4(f4) : f4, lobe.weight);
                    float pdfFwd = CosineHemispherePdf(wi.z);
                    float pdfRev = CosineHemispherePdf(woLocal.z);
                    if (pdfFwd > 1e-6f) {
                        float fac = fabsf(wi.z) / fmaxf(1e-7f, pdfFwd);
                        float4 w4 = closure_detail::ScaleF4(f4, fac);
                        if (sw.secondaryTerminated) w4 = closure_detail::TermSec4(w4);
                        ssp.w4 = w4;
                        ssp.sample.wiLocal = wi;
                        ssp.sample.f = Vec3f(f4.x, f4.y, f4.z);
                        ssp.sample.pdfFwd = pdfFwd;
                        ssp.sample.pdfRev = pdfRev;
                        ssp.sample.sampledRoughness = closure_detail::LobeEffectiveRoughness(lobe);
                        ssp.sample.lobeFlags = lobe.flags;
                        ssp.sample.lobeKind = ClosureLobeKind::kSubsurface;
                        ssp.sample.lobeIdx = 0u;
                        ssp.sample.isDelta = false;
                        ssp.sample.isTransmission = false;
                        ssp.sample.isDiffuse = (lobe.flags & kLobeFlagDiffuse) != 0u;
                        ssp.sample.valid = closure_detail::IsFiniteF4(ssp.w4);
                    }
                }
            }
        } else {
            ssp = SampleClosureStandardSpectral4(c, woLocal, params.uSample, params.uChoice, sw,
                                                 sctx, params.lobeMask);
        }
        out[i].specSampleWi = ssp.sample.wiLocal;
        out[i].specSampleW4 = ssp.w4;
        out[i].specSamplePdfFwd = ssp.sample.pdfFwd;
        out[i].specSamplePdfRev = ssp.sample.pdfRev;
        out[i].specSampleFlags = PackClosureSampleFlags(ssp.sample, ssp.terminateSecondary);
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialSampleSpectralLayeredKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    const ClosureQueue::View& q = queues.special;
    if (q.count == nullptr || q.closureVecs == nullptr || out == nullptr) return;
    uint32_t rawCount = *q.count;
    uint32_t count = (rawCount < q.capacity) ? rawCount : q.capacity;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        uint4 h0 = LoadClosureHeader0(q, i);
        if ((h0.x & kClosureFlagLayered) == 0u) continue;
        uint8_t cLobeCount = UnpackClosureLobeCount(LoadClosureHeader7(q, i));
        if (cLobeCount == 0u) continue;

        uint4 h1 = LoadClosureHeader1(q, i);
        uint4 h2 = LoadClosureHeader2(q, i);
        uint4 l0v0 = LoadClosureLobeVec(q, i, 0u, 0u);
        uint4 l0v1 = LoadClosureLobeVec(q, i, 0u, 1u);
        uint4 l0v2 = LoadClosureLobeVec(q, i, 0u, 2u);
        uint4 l0v3 = LoadClosureLobeVec(q, i, 0u, 3u);
        GpuMaterial topMat = MakeBaseMaterial(MaterialType::kLayered);
        topMat.albedo = UnpackVec3FromUint4(l0v0);
        topMat.eta = __uint_as_float(l0v2.z);
        topMat.roughness = __uint_as_float(l0v2.x);
        topMat.roughnessV = __uint_as_float(l0v2.y);
        topMat.layerBottomMatId = h0.w;
        topMat.layerThickness = __uint_as_float(l0v2.w);
        topMat.attenuationSigma = UnpackVec3FromUint4(l0v1);
        topMat.iridescence = __uint_as_float(h2.x);
        topMat.iridescenceIor = __uint_as_float(h2.y);
        topMat.iridescenceThicknessNm = __uint_as_float(h2.z);
        uint16_t lobeFlags = static_cast<uint16_t>(l0v3.w & 0xFFFFu);
        float lobeEffRough = Clamp(0.5f * (topMat.roughness + topMat.roughnessV), 0.0f, 1.0f);
        float etaIOver = __uint_as_float(h1.x);
        float medEta1 = __uint_as_float(h1.z);
        float fallbackEta1 = (etaIOver > 0.0f) ? fmaxf(1.0f, etaIOver) : fmaxf(1.0f, medEta1);

        Normal3f ns = DecodeOctNormal(q.nsOct[i]);
        Vec3f wo = DecodeOctUnit(q.woOct[i]);
        bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
        Frame frame =
            hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
        Vec3f woLocal = frame.ToLocal(wo);
        ClosureSpectralContext sctx = MakeSpecialStage2ContextFromFlagsDev(
            scene, queues, i, kClosureFlagLayered, params.layerSeed);
        uint32_t botId = (h0.w != closure_detail::kAirMatSentinel) ? h0.w : h0.y;
        GpuMaterial botFallback{};
        const GpuMaterialExt* botExt = nullptr;
        const GpuMaterial* botMat = sctx.layeredBotMat;
        if (botMat != nullptr) {
            botExt = sctx.layeredBotExt;
            if (botExt == nullptr && h0.w != closure_detail::kAirMatSentinel) {
                botExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, h0.w);
            }
        } else {
            botMat = closure_detail::LookupMaterialSafe(sctx.materials, sctx.materialCount, h0.w);
            if (botMat != nullptr) {
                botExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                               sctx.materialCount, h0.w);
            } else {
                botFallback = MakeMatteMaterial(topMat.albedo);
                botMat = &botFallback;
            }
        }
        if (static_cast<MaterialType>(botMat->type) == MaterialType::kLayered) {
            if (botMat->layerBottomMatId != closure_detail::kAirMatSentinel &&
                closure_detail::LookupMaterialSafe(sctx.materials, sctx.materialCount,
                                                   botMat->layerBottomMatId) != nullptr) {
                botId = botMat->layerBottomMatId;
            }
            botMat = ResolveLayeredInnerBottomPtr(*botMat, sctx.materials, &botFallback);
            botExt = closure_detail::LookupMaterialExtSafe(sctx.materials, sctx.materialExt,
                                                           sctx.materialCount, botId);
        }
        float heroLam = (q.heroLambda != nullptr && q.heroLambda[i] != 0.0f)
                            ? q.heroLambda[i]
                            : params.defaultHeroLambda;
        SampledWavelengths sw{};
        ReconstructHeroWavelengths(heroLam, &sw);

        ClosureSpectralSample ssp = SampleLayeredMaterialSpectral4T<true>(
            topMat, botMat, botExt, botId, lobeFlags, lobeEffRough, fallbackEta1, woLocal,
            params.uSample, params.uChoice, sw, sctx, params.lobeMask);
        out[i].specSampleWi = ssp.sample.wiLocal;
        out[i].specSampleW4 = ssp.w4;
        out[i].specSamplePdfFwd = ssp.sample.pdfFwd;
        out[i].specSamplePdfRev = ssp.sample.pdfRev;
        out[i].specSampleFlags = PackClosureSampleFlags(ssp.sample, ssp.terminateSecondary);
    }
}

void LaunchTestClosureStage2Standard(DeviceSceneView scene, ClosureQueue::View q,
                                     const ClosureStage2Params& params, ClosureStage2Result* dOut) {
    uint32_t grid = (q.capacity + 127u) / 128u;
    if (grid == 0u) grid = 1u;
    TestClosureStage2StandardRgbKernel<<<grid, 128>>>(scene, q, params, dOut);
    CUDA_CHECK_LAST();
    TestClosureStage2StandardSpectralKernel<<<grid, 128>>>(scene, q, params, dOut);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void LaunchTestClosureStage2Special(DeviceSceneView scene, ClosureQueues::View queues,
                                    const ClosureStage2Params& params, ClosureStage2Result* dOut) {
    uint32_t grid = (queues.special.capacity + 127u) / 128u;
    if (grid == 0u) grid = 1u;
    TestClosureStage2SpecialEvalRgbKernel<<<grid, 128>>>(scene, queues, params, dOut);
    CUDA_CHECK_LAST();
    TestClosureStage2SpecialSampleRgbKernel<<<grid, 128>>>(scene, queues, params, dOut);
    CUDA_CHECK_LAST();
    TestClosureStage2SpecialEvalSpectralKernel<<<grid, 128>>>(scene, queues, params, dOut);
    CUDA_CHECK_LAST();
    TestClosureStage2SpecialSampleSpectralNonLayeredKernel<<<grid, 128>>>(scene, queues, params,
                                                                          dOut);
    CUDA_CHECK_LAST();
    TestClosureStage2SpecialSampleSpectralLayeredKernel<<<grid, 128>>>(scene, queues, params, dOut);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace pbrt_test_kernels
