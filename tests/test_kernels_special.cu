#include "test_kernels.hpp"

#include "core/cuda_check.cuh"

namespace pbrt_test_kernels {

using namespace pbrt;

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

PBRT_D uint32_t LoadClosureQueueActiveCount(const ClosureQueue::View& q) {
    if (q.count == nullptr || q.closureVecs == nullptr) return 0u;
    uint32_t rawCount = *q.count;
    return (rawCount < q.capacity) ? rawCount : q.capacity;
}

PBRT_D Vec3f LoadClosureWoLocalDev(const ClosureQueue::View& q, uint32_t i) {
    Normal3f ns = DecodeOctNormal(q.nsOct[i]);
    Vec3f wo = DecodeOctUnit(q.woOct[i]);
    bool hasTan = (q.hitFlags[i] & kClosureHitFlagHasTangent) != 0u;
    Frame frame =
        hasTan ? Frame::FromZAndTangent(ns, DecodeOctUnit(q.dpduOct[i])) : Frame::FromZ(ns);
    return frame.ToLocal(wo);
}

PBRT_D ClosureSpectralContext LoadSpecialStage2ClosureDev(const DeviceSceneView& scene,
                                                          const ClosureQueues::View& queues,
                                                          uint32_t i, uint32_t layerSeed,
                                                          SurfaceClosure* outClosure,
                                                          Vec3f* outWoLocal) {
    const ClosureQueue::View& q = queues.special;
    LoadClosureSoADev(q, i, outClosure);
    *outWoLocal = LoadClosureWoLocalDev(q, i);
    return MakeSpecialStage2ContextDev(scene, queues, i, *outClosure, layerSeed);
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialEvalRgbKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    uint32_t count = (out != nullptr) ? LoadClosureQueueActiveCount(queues.special) : 0u;
    if (count == 0u) return;

    Vec3f wiLocal = Normalize(params.wiLocal);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        Vec3f woLocal(0.0f);
        ClosureEvalContext ctx = ToClosureEvalContext(
            LoadSpecialStage2ClosureDev(scene, queues, i, params.layerSeed, &c, &woLocal));

        ClosureEvalResult ev = EvalClosure(c, woLocal, wiLocal, ctx, params.lobeMask);
        out[i].rgbEvalF = ev.f;
        out[i].rgbEvalPdfFwd = ev.pdfFwd;
        out[i].rgbEvalPdfRev = ev.pdfRev;
    }
}

__global__ __launch_bounds__(128, 2) void TestClosureStage2SpecialSampleRgbKernel(
    DeviceSceneView scene, ClosureQueues::View queues, ClosureStage2Params params,
    ClosureStage2Result* out) {
    uint32_t count = (out != nullptr) ? LoadClosureQueueActiveCount(queues.special) : 0u;
    if (count == 0u) return;

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        Vec3f woLocal(0.0f);
        ClosureEvalContext ctx = ToClosureEvalContext(
            LoadSpecialStage2ClosureDev(scene, queues, i, params.layerSeed, &c, &woLocal));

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
    uint32_t count = (out != nullptr) ? LoadClosureQueueActiveCount(q) : 0u;
    if (count == 0u) return;

    Vec3f wiLocal = Normalize(params.wiLocal);
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        SurfaceClosure c{};
        Vec3f woLocal(0.0f);
        ClosureSpectralContext sctx =
            LoadSpecialStage2ClosureDev(scene, queues, i, params.layerSeed, &c, &woLocal);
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
