#include "accel/optix_backend.hpp"

#include "accel/embree_bvh_builder.hpp"
#include "accel/extra_primitives.cuh"
#include "accel/optix_launch_params.cuh"
#include "core/cuda_check.cuh"
#include "optix_programs_embedded.hpp"

#include <cuda.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace pbrt {

namespace {

static_assert(offsetof(TriGeom, v0) == 0 && offsetof(TriGeom, v1) == 16 &&
                  offsetof(TriGeom, v2) == 32 && sizeof(TriGeom) == 48,
              "TriGeom vertex layout must stay 16-byte strided for zero-copy OptiX GAS build");
static_assert(offsetof(GpuSpherePrim, center) == 0 && offsetof(GpuSpherePrim, radius) == 12 &&
                  sizeof(GpuSpherePrim) == 32,
              "GpuSpherePrim layout must match OptiX sphere build input");
static_assert(sizeof(OptixMatrixMotionTransform) % OPTIX_TRANSFORM_BYTE_ALIGNMENT == 0,
              "OptixMatrixMotionTransform size must preserve alignment in device arrays");

constexpr uint32_t kParamRingSize = 512u;

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptyRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

void OptixLogCallback(unsigned int level, const char* tag, const char* message, void*) {
    if (level <= 2u) {
        std::fprintf(stderr, "[OptiX][%u][%s] %s\n", level, tag ? tag : "", message ? message : "");
    }
}

bool CheckOptix(OptixResult res, const char* expr) {
    if (res != OPTIX_SUCCESS) {
        std::fprintf(stderr, "OptiX error (%s): %s (%s)\n", expr, optixGetErrorName(res),
                     optixGetErrorString(res));
        return false;
    }
    return true;
}

#define OPTIX_OK(call) CheckOptix((call), #call)

static std::mutex gSharedOptixCtxMtx;
static OptixDeviceContext gSharedOptixCtx = nullptr;
static CUcontext gSharedOptixCudaCtx = nullptr;

} // namespace

void* OptixBackend::AcquireSharedOptixContext() {
    CUDA_CHECK(cudaFree(nullptr));
    if (!IsAvailable()) return nullptr;
    CUcontext cuCtx = nullptr;
    if (cuCtxGetCurrent(&cuCtx) != CUDA_SUCCESS || cuCtx == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(gSharedOptixCtxMtx);
    if (gSharedOptixCtx != nullptr && gSharedOptixCudaCtx == cuCtx) {
        return reinterpret_cast<void*>(gSharedOptixCtx);
    }
    if (gSharedOptixCtx != nullptr) {
        optixDeviceContextDestroy(gSharedOptixCtx);
        gSharedOptixCtx = nullptr;
        gSharedOptixCudaCtx = nullptr;
    }
    OptixDeviceContextOptions ctxOpts{};
    ctxOpts.logCallbackFunction = &OptixLogCallback;
    ctxOpts.logCallbackLevel = 2;
    if (!OPTIX_OK(optixDeviceContextCreate(cuCtx, &ctxOpts, &gSharedOptixCtx))) {
        gSharedOptixCtx = nullptr;
        return nullptr;
    }
    gSharedOptixCudaCtx = cuCtx;
    return reinterpret_cast<void*>(gSharedOptixCtx);
}

struct OptixBackend::Impl {
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixModule curveIsModule = nullptr;
    OptixPipeline pipeline = nullptr;

    OptixProgramGroup raygenClosestPg = nullptr;
    OptixProgramGroup raygenShadowPg = nullptr;
    OptixProgramGroup raygenSssPg = nullptr;
    OptixProgramGroup missClosestPg = nullptr;
    OptixProgramGroup missShadowPg = nullptr;
    OptixProgramGroup hitOpaqueClosestPg = nullptr;
    OptixProgramGroup hitOpaqueShadowPg = nullptr;
    OptixProgramGroup hitOpaqueSssPg = nullptr;
    OptixProgramGroup hitAlphaClosestPg = nullptr;
    OptixProgramGroup hitAlphaShadowPg = nullptr;
    OptixProgramGroup hitAlphaSssPg = nullptr;
    OptixProgramGroup hitSphereClosestPg = nullptr;
    OptixProgramGroup hitSphereShadowPg = nullptr;
    OptixProgramGroup hitSphereSssPg = nullptr;
    OptixProgramGroup hitCurveClosestPg = nullptr;
    OptixProgramGroup hitCurveShadowPg = nullptr;
    OptixProgramGroup hitCurveSssPg = nullptr;

    DeviceBuffer<uint8_t> raygenClosestSbt;
    DeviceBuffer<uint8_t> raygenShadowSbt;
    DeviceBuffer<uint8_t> raygenSssSbt;
    DeviceBuffer<uint8_t> missSbt;
    DeviceBuffer<uint8_t> hitgroupSbt;

    OptixShaderBindingTable sbtClosest{};
    OptixShaderBindingTable sbtShadow{};
    OptixShaderBindingTable sbtSss{};

    DeviceBuffer<OptixLaunchParams> dParamsRing;
    OptixLaunchParams* hParamsRing = nullptr;
    cudaEvent_t ringEvents[kParamRingSize]{};
    bool ringEventRecorded[kParamRingSize]{};

    std::vector<DeviceBuffer<uint8_t>> gasBuffers;
    std::vector<OptixTraversableHandle> blasHandles;
    std::vector<Bounds3f> blasLocalBounds;
    std::vector<uint32_t> blasTriOffsets;
    std::vector<uint32_t> blasTriCounts;
    bool hasStaticMesh = false;
    uint32_t userBlasCount = 0u;
    bool hasMotionInstances = false;
    uint32_t iasInstanceCount = 0u;
    DeviceBuffer<uint8_t> dFlatSbtOffsets;
    DeviceBuffer<TriGeom> dTriGeomEnd;
    OptixTraversableHandle flatTriGasHandle = 0ull;
    bool flatTriAllowUpdate = false;
    bool flatHasWrapperIas = false;
    bool flatHasMotion = false;

    DeviceBuffer<uint8_t> sphereGasBuf;
    OptixTraversableHandle sphereGasHandle = 0ull;
    DeviceBuffer<uint8_t> curveGasBuf;
    OptixTraversableHandle curveGasHandle = 0ull;
    Bounds3f extraPrimBounds;

    DeviceBuffer<OptixInstance> dOptixInsts;
    DeviceBuffer<OptixMatrixMotionTransform> dMotionTransforms;
    DeviceBuffer<uint8_t> iasBuffer;
    DeviceBuffer<uint8_t> tempBuffer;
};

bool OptixBackend::IsAvailable() {
    static std::once_flag once;
    static bool available = false;
    std::call_once(once, []() {
        CUDA_CHECK(cudaFree(nullptr));
        OptixResult res = optixInit();
        available = (res == OPTIX_SUCCESS);
        if (!available) {
            std::fprintf(stderr, "[OptiX] optixInit() unavailable (%s); using CWBVH8 fallback.\n",
                         optixGetErrorName(res));
        }
    });
    return available;
}

OptixBackend::~OptixBackend() {
    Shutdown();
}

void OptixBackend::ClearSceneAccel() {
    traversable_ = 0ull;
    isTwoLevel_ = false;
    hasHwExtraPrims_ = false;
    instanceCount_ = 0u;
    uniqueTriCount_ = 0u;
    worldBounds_ = Bounds3f();
    stats_ = BVHStats{};
    if (impl_ != nullptr) {
        impl_->gasBuffers.clear();
        impl_->blasHandles.clear();
        impl_->blasLocalBounds.clear();
        impl_->blasTriOffsets.clear();
        impl_->blasTriCounts.clear();
        impl_->hasStaticMesh = false;
        impl_->userBlasCount = 0u;
        impl_->hasMotionInstances = false;
        impl_->iasInstanceCount = 0u;
        impl_->dFlatSbtOffsets.Free();
        impl_->dTriGeomEnd.Free();
        impl_->flatTriGasHandle = 0ull;
        impl_->flatTriAllowUpdate = false;
        impl_->flatHasWrapperIas = false;
        impl_->flatHasMotion = false;
        impl_->sphereGasBuf.Free();
        impl_->sphereGasHandle = 0ull;
        impl_->curveGasBuf.Free();
        impl_->curveGasHandle = 0ull;
        impl_->extraPrimBounds = Bounds3f();
        impl_->dOptixInsts.Free();
        impl_->dMotionTransforms.Free();
        impl_->iasBuffer.Free();
    }
    dInstances_.Free();
    dTriGeom_.Free();
    dTriShading_.Free();
    dTriVertexExtra_.Free();
    dTriMotion_.Free();
    dInstanceMotion_.Free();
}

void OptixBackend::Shutdown() {
    ClearSceneAccel();
    if (impl_ != nullptr) {
        for (uint32_t i = 0u; i < kParamRingSize; ++i) {
            if (impl_->ringEvents[i] != nullptr) {
                CUDA_CHECK(cudaEventDestroy(impl_->ringEvents[i]));
                impl_->ringEvents[i] = nullptr;
            }
            impl_->ringEventRecorded[i] = false;
        }
        if (impl_->hParamsRing != nullptr) {
            CUDA_CHECK(cudaFreeHost(impl_->hParamsRing));
            impl_->hParamsRing = nullptr;
        }
        impl_->dParamsRing.Free();
        impl_->tempBuffer.Free();
        impl_->raygenClosestSbt.Free();
        impl_->raygenShadowSbt.Free();
        impl_->raygenSssSbt.Free();
        impl_->missSbt.Free();
        impl_->hitgroupSbt.Free();

        if (impl_->pipeline != nullptr) optixPipelineDestroy(impl_->pipeline);
        if (impl_->raygenClosestPg != nullptr) optixProgramGroupDestroy(impl_->raygenClosestPg);
        if (impl_->raygenShadowPg != nullptr) optixProgramGroupDestroy(impl_->raygenShadowPg);
        if (impl_->raygenSssPg != nullptr) optixProgramGroupDestroy(impl_->raygenSssPg);
        if (impl_->missClosestPg != nullptr) optixProgramGroupDestroy(impl_->missClosestPg);
        if (impl_->missShadowPg != nullptr) optixProgramGroupDestroy(impl_->missShadowPg);
        if (impl_->hitOpaqueClosestPg != nullptr)
            optixProgramGroupDestroy(impl_->hitOpaqueClosestPg);
        if (impl_->hitOpaqueShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitOpaqueShadowPg);
        if (impl_->hitOpaqueSssPg != nullptr) optixProgramGroupDestroy(impl_->hitOpaqueSssPg);
        if (impl_->hitAlphaClosestPg != nullptr) optixProgramGroupDestroy(impl_->hitAlphaClosestPg);
        if (impl_->hitAlphaShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitAlphaShadowPg);
        if (impl_->hitAlphaSssPg != nullptr) optixProgramGroupDestroy(impl_->hitAlphaSssPg);
        if (impl_->hitSphereClosestPg != nullptr)
            optixProgramGroupDestroy(impl_->hitSphereClosestPg);
        if (impl_->hitSphereShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitSphereShadowPg);
        if (impl_->hitSphereSssPg != nullptr) optixProgramGroupDestroy(impl_->hitSphereSssPg);
        if (impl_->hitCurveClosestPg != nullptr) optixProgramGroupDestroy(impl_->hitCurveClosestPg);
        if (impl_->hitCurveShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitCurveShadowPg);
        if (impl_->hitCurveSssPg != nullptr) optixProgramGroupDestroy(impl_->hitCurveSssPg);
        if (impl_->curveIsModule != nullptr) optixModuleDestroy(impl_->curveIsModule);
        if (impl_->module != nullptr) optixModuleDestroy(impl_->module);
        impl_->context = nullptr; // Owned by shared OptixBackend cache

        delete impl_;
        impl_ = nullptr;
    }
    initialized_ = false;
}

bool OptixBackend::Initialize() {
    if (initialized_) return true;
    if (!IsAvailable()) return false;

    CUDA_CHECK(cudaFree(nullptr));
    OptixDeviceContext sharedCtx =
        reinterpret_cast<OptixDeviceContext>(AcquireSharedOptixContext());
    if (sharedCtx == nullptr) {
        std::fprintf(stderr, "[OptiX] Failed to acquire shared OptiX device context.\n");
        return false;
    }

    impl_ = new Impl();
    impl_->context = sharedCtx;

    OptixPipelineCompileOptions pipeCompileOpts{};
    pipeCompileOpts.usesMotionBlur = 1;
    pipeCompileOpts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipeCompileOpts.numPayloadValues = 6;
    pipeCompileOpts.numAttributeValues = 2;
    pipeCompileOpts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipeCompileOpts.pipelineLaunchParamsVariableName = "params";
    pipeCompileOpts.usesPrimitiveTypeFlags = static_cast<unsigned int>(
        OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM |
        OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER);

    OptixModuleCompileOptions modOpts{};
    modOpts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    modOpts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    modOpts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    char logBuf[4096]{};
    size_t logSize = sizeof(logBuf);
    if (!OPTIX_OK(optixModuleCreate(impl_->context, &modOpts, &pipeCompileOpts,
                                    reinterpret_cast<const char*>(kOptixProgramsIR),
                                    kOptixProgramsIRSize, logBuf, &logSize, &impl_->module))) {
        if (logSize > 1) std::fprintf(stderr, "[OptiX] Module log: %s\n", logBuf);
        Shutdown();
        return false;
    }

    OptixBuiltinISOptions curveIsOpts{};
    curveIsOpts.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER;
    curveIsOpts.usesMotionBlur = 0;
    curveIsOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    curveIsOpts.curveEndcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;
    if (!OPTIX_OK(optixBuiltinISModuleGet(impl_->context, &modOpts, &pipeCompileOpts, &curveIsOpts,
                                          &impl_->curveIsModule))) {
        Shutdown();
        return false;
    }

    OptixProgramGroupOptions pgOpts{};
    auto makePg = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* outPg) -> bool {
        size_t sz = sizeof(logBuf);
        if (!OPTIX_OK(
                optixProgramGroupCreate(impl_->context, &desc, 1, &pgOpts, logBuf, &sz, outPg))) {
            if (sz > 1) std::fprintf(stderr, "[OptiX] PG log: %s\n", logBuf);
            return false;
        }
        return true;
    };

    OptixProgramGroupDesc rgClosestDesc{};
    rgClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rgClosestDesc.raygen.module = impl_->module;
    rgClosestDesc.raygen.entryFunctionName = "__raygen__closest_hit";

    OptixProgramGroupDesc rgShadowDesc{};
    rgShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rgShadowDesc.raygen.module = impl_->module;
    rgShadowDesc.raygen.entryFunctionName = "__raygen__shadow";

    OptixProgramGroupDesc rgSssDesc{};
    rgSssDesc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rgSssDesc.raygen.module = impl_->module;
    rgSssDesc.raygen.entryFunctionName = "__raygen__sss";

    OptixProgramGroupDesc missClosestDesc{};
    missClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    missClosestDesc.miss.module = impl_->module;
    missClosestDesc.miss.entryFunctionName = "__miss__closest";

    OptixProgramGroupDesc missShadowDesc{};
    missShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    missShadowDesc.miss.module = impl_->module;
    missShadowDesc.miss.entryFunctionName = "__miss__shadow";

    OptixProgramGroupDesc hgOpaqueClosestDesc{};
    hgOpaqueClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgOpaqueClosestDesc.hitgroup.moduleCH = impl_->module;
    hgOpaqueClosestDesc.hitgroup.entryFunctionNameCH = "__closesthit__closest";

    OptixProgramGroupDesc hgOpaqueShadowDesc{};
    hgOpaqueShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;

    OptixProgramGroupDesc hgOpaqueSssDesc{};
    hgOpaqueSssDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgOpaqueSssDesc.hitgroup.moduleCH = impl_->module;
    hgOpaqueSssDesc.hitgroup.entryFunctionNameCH = "__closesthit__closest";
    hgOpaqueSssDesc.hitgroup.moduleAH = impl_->module;
    hgOpaqueSssDesc.hitgroup.entryFunctionNameAH = "__anyhit__sss_local";

    OptixProgramGroupDesc hgAlphaClosestDesc{};
    hgAlphaClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgAlphaClosestDesc.hitgroup.moduleCH = impl_->module;
    hgAlphaClosestDesc.hitgroup.entryFunctionNameCH = "__closesthit__closest";
    hgAlphaClosestDesc.hitgroup.moduleAH = impl_->module;
    hgAlphaClosestDesc.hitgroup.entryFunctionNameAH = "__anyhit__alpha_closest";

    OptixProgramGroupDesc hgAlphaShadowDesc{};
    hgAlphaShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgAlphaShadowDesc.hitgroup.moduleAH = impl_->module;
    hgAlphaShadowDesc.hitgroup.entryFunctionNameAH = "__anyhit__alpha_shadow";

    OptixProgramGroupDesc hgAlphaSssDesc{};
    hgAlphaSssDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgAlphaSssDesc.hitgroup.moduleCH = impl_->module;
    hgAlphaSssDesc.hitgroup.entryFunctionNameCH = "__closesthit__closest";
    hgAlphaSssDesc.hitgroup.moduleAH = impl_->module;
    hgAlphaSssDesc.hitgroup.entryFunctionNameAH = "__anyhit__sss_local";

    OptixProgramGroupDesc hgSphereClosestDesc{};
    hgSphereClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgSphereClosestDesc.hitgroup.moduleCH = impl_->module;
    hgSphereClosestDesc.hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    hgSphereClosestDesc.hitgroup.moduleIS = impl_->module;
    hgSphereClosestDesc.hitgroup.entryFunctionNameIS = "__intersection__sphere";

    OptixProgramGroupDesc hgSphereShadowDesc{};
    hgSphereShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgSphereShadowDesc.hitgroup.moduleIS = impl_->module;
    hgSphereShadowDesc.hitgroup.entryFunctionNameIS = "__intersection__sphere";

    OptixProgramGroupDesc hgSphereSssDesc{};
    hgSphereSssDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgSphereSssDesc.hitgroup.moduleCH = impl_->module;
    hgSphereSssDesc.hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    hgSphereSssDesc.hitgroup.moduleAH = impl_->module;
    hgSphereSssDesc.hitgroup.entryFunctionNameAH = "__anyhit__sss_sphere";
    hgSphereSssDesc.hitgroup.moduleIS = impl_->module;
    hgSphereSssDesc.hitgroup.entryFunctionNameIS = "__intersection__sphere";

    OptixProgramGroupDesc hgCurveClosestDesc{};
    hgCurveClosestDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgCurveClosestDesc.hitgroup.moduleCH = impl_->module;
    hgCurveClosestDesc.hitgroup.entryFunctionNameCH = "__closesthit__curve";
    hgCurveClosestDesc.hitgroup.moduleAH = impl_->module;
    hgCurveClosestDesc.hitgroup.entryFunctionNameAH = "__anyhit__curve_closest";
    hgCurveClosestDesc.hitgroup.moduleIS = impl_->curveIsModule;

    OptixProgramGroupDesc hgCurveShadowDesc{};
    hgCurveShadowDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgCurveShadowDesc.hitgroup.moduleAH = impl_->module;
    hgCurveShadowDesc.hitgroup.entryFunctionNameAH = "__anyhit__curve_shadow";
    hgCurveShadowDesc.hitgroup.moduleIS = impl_->curveIsModule;

    OptixProgramGroupDesc hgCurveSssDesc{};
    hgCurveSssDesc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hgCurveSssDesc.hitgroup.moduleAH = impl_->module;
    hgCurveSssDesc.hitgroup.entryFunctionNameAH = "__anyhit__sss_ignore";
    hgCurveSssDesc.hitgroup.moduleIS = impl_->curveIsModule;

    if (!makePg(rgClosestDesc, &impl_->raygenClosestPg) ||
        !makePg(rgShadowDesc, &impl_->raygenShadowPg) || !makePg(rgSssDesc, &impl_->raygenSssPg) ||
        !makePg(missClosestDesc, &impl_->missClosestPg) ||
        !makePg(missShadowDesc, &impl_->missShadowPg) ||
        !makePg(hgOpaqueClosestDesc, &impl_->hitOpaqueClosestPg) ||
        !makePg(hgOpaqueShadowDesc, &impl_->hitOpaqueShadowPg) ||
        !makePg(hgOpaqueSssDesc, &impl_->hitOpaqueSssPg) ||
        !makePg(hgAlphaClosestDesc, &impl_->hitAlphaClosestPg) ||
        !makePg(hgAlphaShadowDesc, &impl_->hitAlphaShadowPg) ||
        !makePg(hgAlphaSssDesc, &impl_->hitAlphaSssPg) ||
        !makePg(hgSphereClosestDesc, &impl_->hitSphereClosestPg) ||
        !makePg(hgSphereShadowDesc, &impl_->hitSphereShadowPg) ||
        !makePg(hgSphereSssDesc, &impl_->hitSphereSssPg) ||
        !makePg(hgCurveClosestDesc, &impl_->hitCurveClosestPg) ||
        !makePg(hgCurveShadowDesc, &impl_->hitCurveShadowPg) ||
        !makePg(hgCurveSssDesc, &impl_->hitCurveSssPg)) {
        Shutdown();
        return false;
    }

    OptixProgramGroup allPgs[] = {
        impl_->raygenClosestPg,   impl_->raygenShadowPg, impl_->raygenSssPg,
        impl_->missClosestPg,     impl_->missShadowPg,   impl_->hitOpaqueClosestPg,
        impl_->hitOpaqueShadowPg, impl_->hitOpaqueSssPg, impl_->hitAlphaClosestPg,
        impl_->hitAlphaShadowPg,  impl_->hitAlphaSssPg,  impl_->hitSphereClosestPg,
        impl_->hitSphereShadowPg, impl_->hitSphereSssPg, impl_->hitCurveClosestPg,
        impl_->hitCurveShadowPg,  impl_->hitCurveSssPg,
    };

    OptixPipelineLinkOptions linkOpts{};
    linkOpts.maxTraceDepth = 1;
    logSize = sizeof(logBuf);
    if (!OPTIX_OK(optixPipelineCreate(impl_->context, &pipeCompileOpts, &linkOpts, allPgs,
                                      sizeof(allPgs) / sizeof(allPgs[0]), logBuf, &logSize,
                                      &impl_->pipeline))) {
        if (logSize > 1) std::fprintf(stderr, "[OptiX] Pipeline log: %s\n", logBuf);
        Shutdown();
        return false;
    }

    OptixStackSizes stackSizes{};
    for (OptixProgramGroup pg : allPgs) {
        OptixStackSizes ss{};
        if (!OPTIX_OK(optixProgramGroupGetStackSize(pg, &ss, impl_->pipeline))) {
            Shutdown();
            return false;
        }
        stackSizes.cssRG = std::max(stackSizes.cssRG, ss.cssRG);
        stackSizes.cssMS = std::max(stackSizes.cssMS, ss.cssMS);
        stackSizes.cssCH = std::max(stackSizes.cssCH, ss.cssCH);
        stackSizes.cssAH = std::max(stackSizes.cssAH, ss.cssAH);
        stackSizes.cssIS = std::max(stackSizes.cssIS, ss.cssIS);
        stackSizes.cssCC = std::max(stackSizes.cssCC, ss.cssCC);
        stackSizes.dssDC = std::max(stackSizes.dssDC, ss.dssDC);
    }

    unsigned int dcStackTrav = 0;
    unsigned int dcStackState = 0;
    unsigned int contStack = 0;
    if (!OPTIX_OK(optixUtilComputeStackSizes(&stackSizes, 1u, 0u, 0u, &dcStackTrav, &dcStackState,
                                             &contStack))) {
        Shutdown();
        return false;
    }
    if (!OPTIX_OK(
            optixPipelineSetStackSize(impl_->pipeline, dcStackTrav, dcStackState, contStack, 3u))) {
        Shutdown();
        return false;
    }

    // Build compact SBT records (3 ray types: 0=closest, 1=shadow, 2=sss)
    EmptyRecord rgClosestRec{};
    EmptyRecord rgShadowRec{};
    EmptyRecord rgSssRec{};
    EmptyRecord missRecs[2]{};
    EmptyRecord hgRecs[12]{};
    if (!OPTIX_OK(optixSbtRecordPackHeader(impl_->raygenClosestPg, &rgClosestRec)) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->raygenShadowPg, &rgShadowRec)) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->raygenSssPg, &rgSssRec)) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->missClosestPg, &missRecs[0])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->missShadowPg, &missRecs[1])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitOpaqueClosestPg, &hgRecs[0])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitOpaqueShadowPg, &hgRecs[1])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitOpaqueSssPg, &hgRecs[2])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitAlphaClosestPg, &hgRecs[3])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitAlphaShadowPg, &hgRecs[4])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitAlphaSssPg, &hgRecs[5])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitSphereClosestPg, &hgRecs[6])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitSphereShadowPg, &hgRecs[7])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitSphereSssPg, &hgRecs[8])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitCurveClosestPg, &hgRecs[9])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitCurveShadowPg, &hgRecs[10])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitCurveSssPg, &hgRecs[11]))) {
        Shutdown();
        return false;
    }

    impl_->raygenClosestSbt.Upload(reinterpret_cast<const uint8_t*>(&rgClosestRec),
                                   sizeof(rgClosestRec));
    impl_->raygenShadowSbt.Upload(reinterpret_cast<const uint8_t*>(&rgShadowRec),
                                  sizeof(rgShadowRec));
    impl_->raygenSssSbt.Upload(reinterpret_cast<const uint8_t*>(&rgSssRec), sizeof(rgSssRec));
    impl_->missSbt.Upload(reinterpret_cast<const uint8_t*>(missRecs), sizeof(missRecs));
    impl_->hitgroupSbt.Upload(reinterpret_cast<const uint8_t*>(hgRecs), sizeof(hgRecs));

    impl_->sbtClosest.raygenRecord = reinterpret_cast<CUdeviceptr>(impl_->raygenClosestSbt.Data());
    impl_->sbtClosest.missRecordBase = reinterpret_cast<CUdeviceptr>(impl_->missSbt.Data());
    impl_->sbtClosest.missRecordStrideInBytes = sizeof(EmptyRecord);
    impl_->sbtClosest.missRecordCount = 2u;
    impl_->sbtClosest.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(impl_->hitgroupSbt.Data());
    impl_->sbtClosest.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    impl_->sbtClosest.hitgroupRecordCount = 12u;

    impl_->sbtShadow = impl_->sbtClosest;
    impl_->sbtShadow.raygenRecord = reinterpret_cast<CUdeviceptr>(impl_->raygenShadowSbt.Data());

    impl_->sbtSss = impl_->sbtClosest;
    impl_->sbtSss.raygenRecord = reinterpret_cast<CUdeviceptr>(impl_->raygenSssSbt.Data());

    impl_->dParamsRing.Resize(kParamRingSize);
    CUDA_CHECK(cudaHostAlloc(&impl_->hParamsRing, kParamRingSize * sizeof(OptixLaunchParams),
                             cudaHostAllocDefault));
    std::memset(impl_->hParamsRing, 0, kParamRingSize * sizeof(OptixLaunchParams));
    for (uint32_t i = 0u; i < kParamRingSize; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ringEvents[i], cudaEventDisableTiming));
        impl_->ringEventRecorded[i] = false;
    }

    initialized_ = true;
    return true;
}

static bool BuildTriangleGAS(OptixDeviceContext ctx, cudaStream_t stream,
                             DeviceBuffer<uint8_t>& scratchTemp, const TriGeom* dVertBase,
                             const TriGeom* dVertEnd, uint32_t triCount, const uint8_t* dSbtOffsets,
                             bool allowUpdate, DeviceBuffer<uint8_t>& outGasBuf,
                             OptixTraversableHandle* outHandle) {
    CUdeviceptr vertPtrs[2] = {
        reinterpret_cast<CUdeviceptr>(dVertBase),
        reinterpret_cast<CUdeviceptr>(dVertEnd),
    };
    const uint32_t triInputFlags[2] = {
        OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
        OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL,
    };

    OptixBuildInput triInput{};
    triInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triInput.triangleArray.vertexBuffers = vertPtrs;
    triInput.triangleArray.numVertices = triCount * 3u;
    triInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triInput.triangleArray.vertexStrideInBytes = 16u;
    triInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
    triInput.triangleArray.flags = triInputFlags;
    triInput.triangleArray.numSbtRecords = 2u;
    triInput.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(dSbtOffsets);
    triInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint8_t);
    triInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint8_t);

    const bool hasMotion = (dVertEnd != nullptr);
    const bool doCompact = !allowUpdate;
    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags =
        OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
        (allowUpdate ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : OPTIX_BUILD_FLAG_ALLOW_COMPACTION);
    accelOpts.operation = OPTIX_BUILD_OPERATION_BUILD;
    if (hasMotion) {
        accelOpts.motionOptions.numKeys = 2;
        accelOpts.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        accelOpts.motionOptions.timeBegin = 0.0f;
        accelOpts.motionOptions.timeEnd = 1.0f;
    }

    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(ctx, &accelOpts, &triInput, 1u, &sizes))) {
        return false;
    }

    if (scratchTemp.Size() < sizes.tempSizeInBytes) {
        scratchTemp.Resize(sizes.tempSizeInBytes);
    }

    if (!doCompact) {
        outGasBuf.Resize(sizes.outputSizeInBytes);
        OptixTraversableHandle handle = 0ull;
        if (!OPTIX_OK(optixAccelBuild(ctx, stream, &accelOpts, &triInput, 1u,
                                      reinterpret_cast<CUdeviceptr>(scratchTemp.Data()),
                                      sizes.tempSizeInBytes,
                                      reinterpret_cast<CUdeviceptr>(outGasBuf.Data()),
                                      sizes.outputSizeInBytes, &handle, nullptr, 0u))) {
            return false;
        }
        *outHandle = handle;
        return true;
    }

    DeviceBuffer<uint8_t> uncompactedGas(sizes.outputSizeInBytes);
    DeviceBuffer<uint64_t> dCompactedSize(1);

    OptixAccelEmitDesc emitDesc{};
    emitDesc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emitDesc.result = reinterpret_cast<CUdeviceptr>(dCompactedSize.Data());

    OptixTraversableHandle tmpHandle = 0ull;
    if (!OPTIX_OK(optixAccelBuild(ctx, stream, &accelOpts, &triInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(scratchTemp.Data()),
                                  sizes.tempSizeInBytes,
                                  reinterpret_cast<CUdeviceptr>(uncompactedGas.Data()),
                                  sizes.outputSizeInBytes, &tmpHandle, &emitDesc, 1u))) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    uint64_t compactedBytes = 0ull;
    dCompactedSize.Download(&compactedBytes, 1u);
    if (compactedBytes > 0ull && compactedBytes < sizes.outputSizeInBytes) {
        outGasBuf.Resize(compactedBytes);
        if (!OPTIX_OK(optixAccelCompact(ctx, stream, tmpHandle,
                                        reinterpret_cast<CUdeviceptr>(outGasBuf.Data()),
                                        compactedBytes, outHandle))) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        outGasBuf = std::move(uncompactedGas);
        *outHandle = tmpHandle;
    }
    return true;
}

static bool BuildCompactedGASFromInput(OptixDeviceContext ctx, cudaStream_t stream,
                                       DeviceBuffer<uint8_t>& scratchTemp,
                                       const OptixBuildInput& buildInput,
                                       DeviceBuffer<uint8_t>& outGasBuf,
                                       OptixTraversableHandle* outHandle) {
    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accelOpts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(ctx, &accelOpts, &buildInput, 1u, &sizes))) {
        return false;
    }
    if (scratchTemp.Size() < sizes.tempSizeInBytes) {
        scratchTemp.Resize(sizes.tempSizeInBytes);
    }

    DeviceBuffer<uint8_t> uncompactedGas(sizes.outputSizeInBytes);
    DeviceBuffer<uint64_t> dCompactedSize(1);
    OptixAccelEmitDesc emitDesc{};
    emitDesc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emitDesc.result = reinterpret_cast<CUdeviceptr>(dCompactedSize.Data());

    OptixTraversableHandle tmpHandle = 0ull;
    if (!OPTIX_OK(optixAccelBuild(ctx, stream, &accelOpts, &buildInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(scratchTemp.Data()),
                                  sizes.tempSizeInBytes,
                                  reinterpret_cast<CUdeviceptr>(uncompactedGas.Data()),
                                  sizes.outputSizeInBytes, &tmpHandle, &emitDesc, 1u))) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    uint64_t compactedBytes = 0ull;
    dCompactedSize.Download(&compactedBytes, 1u);
    if (compactedBytes > 0ull && compactedBytes < sizes.outputSizeInBytes) {
        outGasBuf.Resize(compactedBytes);
        if (!OPTIX_OK(optixAccelCompact(ctx, stream, tmpHandle,
                                        reinterpret_cast<CUdeviceptr>(outGasBuf.Data()),
                                        compactedBytes, outHandle))) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        outGasBuf = std::move(uncompactedGas);
        *outHandle = tmpHandle;
    }
    return true;
}

static bool BuildSphereGAS(OptixDeviceContext ctx, cudaStream_t stream,
                           DeviceBuffer<uint8_t>& scratchTemp,
                           const std::vector<GpuSpherePrim>& spheres,
                           DeviceBuffer<uint8_t>& outGasBuf, OptixTraversableHandle* outHandle,
                           Bounds3f* outBounds) {
    *outHandle = 0ull;
    if (spheres.empty()) return true;

    std::vector<OptixAabb> aabbs(spheres.size());
    for (size_t i = 0; i < spheres.size(); ++i) {
        const GpuSpherePrim& sp = spheres[i];
        float r = std::max(1e-6f, sp.radius);
        Point3f bMin = sp.center - Vec3f(r);
        Point3f bMax = sp.center + Vec3f(r);
        outBounds->Expand(bMin);
        outBounds->Expand(bMax);
        aabbs[i] = OptixAabb{bMin.x, bMin.y, bMin.z, bMax.x, bMax.y, bMax.z};
    }

    DeviceBuffer<OptixAabb> dAabbs;
    dAabbs.Upload(aabbs);
    CUdeviceptr aabbPtr = reinterpret_cast<CUdeviceptr>(dAabbs.Data());
    const uint32_t sphereFlag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    OptixBuildInput sphereInput{};
    sphereInput.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    sphereInput.customPrimitiveArray.aabbBuffers = &aabbPtr;
    sphereInput.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(spheres.size());
    sphereInput.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    sphereInput.customPrimitiveArray.flags = &sphereFlag;
    sphereInput.customPrimitiveArray.numSbtRecords = 1u;

    return BuildCompactedGASFromInput(ctx, stream, scratchTemp, sphereInput, outGasBuf, outHandle);
}

static bool BuildCurveGAS(OptixDeviceContext ctx, cudaStream_t stream,
                          DeviceBuffer<uint8_t>& scratchTemp, const std::vector<GpuCurve>& curves,
                          DeviceBuffer<uint8_t>& outGasBuf, OptixTraversableHandle* outHandle,
                          Bounds3f* outBounds) {
    *outHandle = 0ull;
    if (curves.empty()) return true;

    const size_t n = curves.size();
    std::vector<float3> verts(n * 4u);
    std::vector<float> radii(n * 4u);
    std::vector<uint32_t> indices(n);

    for (size_t i = 0; i < n; ++i) {
        const GpuCurve& c = curves[i];
        float r0 = 0.5f * std::max(1e-5f, c.w0);
        float r1 = 0.5f * std::max(1e-5f, c.w1);
        float maxR = std::max(r0, r1);
        outBounds->Expand(Min(Min(c.p0, c.p1), Min(c.p2, c.p3)) - Vec3f(maxR));
        outBounds->Expand(Max(Max(c.p0, c.p1), Max(c.p2, c.p3)) + Vec3f(maxR));

        size_t base = i * 4u;
        verts[base + 0] = make_float3(c.p0.x, c.p0.y, c.p0.z);
        verts[base + 1] = make_float3(c.p1.x, c.p1.y, c.p1.z);
        verts[base + 2] = make_float3(c.p2.x, c.p2.y, c.p2.z);
        verts[base + 3] = make_float3(c.p3.x, c.p3.y, c.p3.z);

        // Degree-elevate linear radius w0->w1 into cubic Bernstein weights
        radii[base + 0] = r0;
        radii[base + 1] = (2.0f * r0 + r1) * (1.0f / 3.0f);
        radii[base + 2] = (r0 + 2.0f * r1) * (1.0f / 3.0f);
        radii[base + 3] = r1;

        indices[i] = static_cast<uint32_t>(base);
    }

    DeviceBuffer<float3> dVerts;
    DeviceBuffer<float> dRadii;
    DeviceBuffer<uint32_t> dIndices;
    dVerts.Upload(verts);
    dRadii.Upload(radii);
    dIndices.Upload(indices);

    CUdeviceptr vertPtr = reinterpret_cast<CUdeviceptr>(dVerts.Data());
    CUdeviceptr radPtr = reinterpret_cast<CUdeviceptr>(dRadii.Data());

    // Keep hardware-accelerated OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER (default open endcaps).
    // Its built-in phantom intersector has a ~1e-4 radius-scaled tolerance compared to CWBVH8's
    // exact open-ended swept-sphere solver (IntersectCubicBezierCurve in extra_primitives.cuh),
    // which can yield a faint sub-percent bounce/shadow stipple (RMSE ~0.004, SSIM ~0.998) where
    // thick curves are tightly packed (< 1 mm gap). By contrast, spheres use custom
    // __intersection__sphere because OptiX 9.1 built-in spheres omit interior back-face exits.
    OptixBuildInput curveInput{};
    curveInput.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
    curveInput.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER;
    curveInput.curveArray.numPrimitives = static_cast<unsigned int>(n);
    curveInput.curveArray.vertexBuffers = &vertPtr;
    curveInput.curveArray.numVertices = static_cast<unsigned int>(verts.size());
    curveInput.curveArray.vertexStrideInBytes = sizeof(float3);
    curveInput.curveArray.widthBuffers = &radPtr;
    curveInput.curveArray.widthStrideInBytes = sizeof(float);
    curveInput.curveArray.indexBuffer = reinterpret_cast<CUdeviceptr>(dIndices.Data());
    curveInput.curveArray.indexStrideInBytes = sizeof(uint32_t);
    curveInput.curveArray.flag = OPTIX_GEOMETRY_FLAG_NONE;
    curveInput.curveArray.primitiveIndexOffset = 0u;
    curveInput.curveArray.endcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;

    return BuildCompactedGASFromInput(ctx, stream, scratchTemp, curveInput, outGasBuf, outHandle);
}

static void SetIdentityOptixTransform(float dst[12]) {
    const Mat4f id = Mat4f::Identity();
    std::memcpy(dst, id.m.data(), 12u * sizeof(float));
}

static void AppendExtraPrimOptixInstances(OptixTraversableHandle sphereGasHandle,
                                          OptixTraversableHandle curveGasHandle,
                                          std::vector<OptixInstance>& optixInsts) {
    if (sphereGasHandle != 0ull) {
        OptixInstance si{};
        SetIdentityOptixTransform(si.transform);
        si.instanceId = 0u;
        si.sbtOffset = 6u;
        si.visibilityMask = 255u;
        si.flags = OPTIX_INSTANCE_FLAG_NONE;
        si.traversableHandle = sphereGasHandle;
        optixInsts.push_back(si);
    }
    if (curveGasHandle != 0ull) {
        OptixInstance ci{};
        SetIdentityOptixTransform(ci.transform);
        ci.instanceId = 0u;
        ci.sbtOffset = 9u;
        ci.visibilityMask = 255u;
        ci.flags = OPTIX_INSTANCE_FLAG_NONE;
        ci.traversableHandle = curveGasHandle;
        optixInsts.push_back(ci);
    }
}

static bool BuildOrUpdateIAS(OptixDeviceContext ctx, cudaStream_t stream,
                             DeviceBuffer<uint8_t>& scratchTemp, DeviceBuffer<uint8_t>& iasBuffer,
                             const DeviceBuffer<OptixInstance>& dOptixInsts, uint32_t instCount,
                             bool hasMotion, bool doUpdate, OptixTraversableHandle* ioHandle) {
    OptixBuildInput iasInput{};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = reinterpret_cast<CUdeviceptr>(dOptixInsts.Data());
    iasInput.instanceArray.numInstances = instCount;

    OptixAccelBuildOptions iasOpts{};
    iasOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    iasOpts.operation = doUpdate ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    if (hasMotion) {
        iasOpts.motionOptions.numKeys = 2;
        iasOpts.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        iasOpts.motionOptions.timeBegin = 0.0f;
        iasOpts.motionOptions.timeEnd = 1.0f;
    }

    OptixAccelBufferSizes iasSizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(ctx, &iasOpts, &iasInput, 1u, &iasSizes))) {
        return false;
    }
    size_t reqTemp = doUpdate ? iasSizes.tempUpdateSizeInBytes : iasSizes.tempSizeInBytes;
    if (scratchTemp.Size() < reqTemp) {
        scratchTemp.Resize(reqTemp);
    }
    if (!doUpdate) {
        iasBuffer.Resize(iasSizes.outputSizeInBytes);
    }

    if (!OPTIX_OK(optixAccelBuild(
            ctx, stream, &iasOpts, &iasInput, 1u, reinterpret_cast<CUdeviceptr>(scratchTemp.Data()),
            scratchTemp.Size(), reinterpret_cast<CUdeviceptr>(iasBuffer.Data()), iasBuffer.Size(),
            ioHandle, nullptr, 0u))) {
        return false;
    }
    return true;
}

bool OptixBackend::BuildFlat(const HostTriangleMesh& mesh,
                             const std::vector<TriGeomMotion>* triMotion,
                             const std::vector<GpuCurve>* curves,
                             const std::vector<GpuSpherePrim>* spheres, cudaStream_t stream) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    const bool hasTris = !mesh.geom.empty();
    const bool hasSpheres = (spheres != nullptr && !spheres->empty());
    const bool hasCurves = (curves != nullptr && !curves->empty());
    if (!hasTris && !hasSpheres && !hasCurves) return true;

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t triCount = static_cast<uint32_t>(mesh.geom.size());
    const bool hasTriMotion =
        hasTris && (triMotion != nullptr && triMotion->size() == mesh.geom.size());

    Bounds3f wb;
    OptixTraversableHandle triHandle = 0ull;
    if (hasTris) {
        std::vector<uint8_t> sbtOffsets(triCount, 0u);
        for (uint32_t i = 0; i < triCount; ++i) {
            const TriGeom& tg = mesh.geom[i];
            wb.Expand(tg.v0);
            wb.Expand(tg.v1);
            wb.Expand(tg.v2);
            if ((tg.flags & kTriFlagAlphaMask) != 0u) {
                sbtOffsets[i] = 1u;
            }
        }

        dTriGeom_.Upload(mesh.geom);
        dTriShading_.Upload(mesh.shading);
        if (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty()) {
            dTriVertexExtra_.Upload(mesh.vertexExtra);
        } else {
            dTriVertexExtra_.Free();
        }
        impl_->dFlatSbtOffsets.Upload(sbtOffsets);

        const TriGeom* endVertPtr = nullptr;
        if (hasTriMotion) {
            dTriMotion_.Upload(*triMotion);
            std::vector<TriGeom> endGeom = mesh.geom;
            for (uint32_t i = 0; i < triCount; ++i) {
                const TriGeomMotion& tm = (*triMotion)[i];
                endGeom[i].v0 += tm.dv0;
                endGeom[i].v1 += tm.dv1;
                endGeom[i].v2 += tm.dv2;
                wb.Expand(endGeom[i].v0);
                wb.Expand(endGeom[i].v1);
                wb.Expand(endGeom[i].v2);
            }
            impl_->dTriGeomEnd.Upload(endGeom);
            endVertPtr = impl_->dTriGeomEnd.Data();
        }

        impl_->gasBuffers.resize(1);
        const bool allowUpdate = !hasTriMotion;
        if (!BuildTriangleGAS(impl_->context, stream, impl_->tempBuffer, dTriGeom_.Data(),
                              endVertPtr, triCount, impl_->dFlatSbtOffsets.Data(), allowUpdate,
                              impl_->gasBuffers[0], &triHandle)) {
            ClearSceneAccel();
            return false;
        }
        impl_->flatTriGasHandle = triHandle;
        impl_->flatTriAllowUpdate = allowUpdate;
        impl_->flatHasMotion = hasTriMotion;
    }

    Bounds3f extraBounds;
    if (hasSpheres && !BuildSphereGAS(impl_->context, stream, impl_->tempBuffer, *spheres,
                                      impl_->sphereGasBuf, &impl_->sphereGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    if (hasCurves && !BuildCurveGAS(impl_->context, stream, impl_->tempBuffer, *curves,
                                    impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    impl_->extraPrimBounds = extraBounds;
    hasHwExtraPrims_ = (impl_->sphereGasHandle != 0ull || impl_->curveGasHandle != 0ull);
    if (hasHwExtraPrims_) {
        wb.Expand(extraBounds);
    }

    OptixTraversableHandle rootHandle = triHandle;
    if (hasHwExtraPrims_) {
        std::vector<OptixInstance> optixInsts;
        if (triHandle != 0ull) {
            OptixInstance ti{};
            SetIdentityOptixTransform(ti.transform);
            ti.instanceId = 0u;
            ti.sbtOffset = 0u;
            ti.visibilityMask = 255u;
            ti.flags = OPTIX_INSTANCE_FLAG_NONE;
            ti.traversableHandle = triHandle;
            optixInsts.push_back(ti);
        }
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle, optixInsts);

        impl_->dOptixInsts.Upload(optixInsts);
        impl_->iasInstanceCount = static_cast<uint32_t>(optixInsts.size());
        impl_->flatHasWrapperIas = true;
        if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                              impl_->dOptixInsts, impl_->iasInstanceCount, hasTriMotion, false,
                              &rootHandle)) {
            ClearSceneAccel();
            return false;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    traversable_ = static_cast<uint64_t>(rootHandle);
    isTwoLevel_ = false;
    instanceCount_ = 0u;
    uniqueTriCount_ = triCount;
    worldBounds_ = wb;
    stats_.nodeCount = 1u + (hasHwExtraPrims_ ? 1u : 0u);
    stats_.triCount = triCount;
    stats_.leafCount = triCount;
    stats_.maxDepth = 0u;
    stats_.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool OptixBackend::RefitFlat(const HostTriangleMesh& mesh, cudaStream_t stream) {
    if (!IsReady() || isTwoLevel_ || impl_ == nullptr || impl_->flatTriGasHandle == 0ull ||
        !impl_->flatTriAllowUpdate || mesh.geom.size() != uniqueTriCount_) {
        return false;
    }

    const uint32_t triCount = static_cast<uint32_t>(mesh.geom.size());
    std::vector<uint8_t> sbtOffsets(triCount, 0u);
    Bounds3f wb;
    for (uint32_t i = 0; i < triCount; ++i) {
        const TriGeom& tg = mesh.geom[i];
        wb.Expand(tg.v0);
        wb.Expand(tg.v1);
        wb.Expand(tg.v2);
        if ((tg.flags & kTriFlagAlphaMask) != 0u) {
            sbtOffsets[i] = 1u;
        }
    }

    dTriGeom_.Upload(mesh.geom);
    dTriShading_.Upload(mesh.shading);
    if (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty()) {
        dTriVertexExtra_.Upload(mesh.vertexExtra);
    }
    impl_->dFlatSbtOffsets.Upload(sbtOffsets);

    CUdeviceptr vertPtr = reinterpret_cast<CUdeviceptr>(dTriGeom_.Data());
    const uint32_t triInputFlags[2] = {
        OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
        OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL,
    };

    OptixBuildInput triInput{};
    triInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triInput.triangleArray.vertexBuffers = &vertPtr;
    triInput.triangleArray.numVertices = triCount * 3u;
    triInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triInput.triangleArray.vertexStrideInBytes = 16u;
    triInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
    triInput.triangleArray.flags = triInputFlags;
    triInput.triangleArray.numSbtRecords = 2u;
    triInput.triangleArray.sbtIndexOffsetBuffer =
        reinterpret_cast<CUdeviceptr>(impl_->dFlatSbtOffsets.Data());
    triInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint8_t);
    triInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint8_t);

    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    accelOpts.operation = OPTIX_BUILD_OPERATION_UPDATE;

    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(
            optixAccelComputeMemoryUsage(impl_->context, &accelOpts, &triInput, 1u, &sizes))) {
        return false;
    }
    if (impl_->tempBuffer.Size() < sizes.tempUpdateSizeInBytes) {
        impl_->tempBuffer.Resize(sizes.tempUpdateSizeInBytes);
    }

    OptixTraversableHandle gasHandle = impl_->flatTriGasHandle;
    if (!OPTIX_OK(optixAccelBuild(impl_->context, stream, &accelOpts, &triInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(impl_->tempBuffer.Data()),
                                  impl_->tempBuffer.Size(),
                                  reinterpret_cast<CUdeviceptr>(impl_->gasBuffers[0].Data()),
                                  impl_->gasBuffers[0].Size(), &gasHandle, nullptr, 0u))) {
        return false;
    }
    impl_->flatTriGasHandle = gasHandle;

    if (impl_->flatHasWrapperIas) {
        OptixTraversableHandle iasHandle = static_cast<OptixTraversableHandle>(traversable_);
        if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                              impl_->dOptixInsts, impl_->iasInstanceCount, false, true,
                              &iasHandle)) {
            return false;
        }
        traversable_ = static_cast<uint64_t>(iasHandle);
        wb.Expand(impl_->extraPrimBounds);
    } else {
        traversable_ = static_cast<uint64_t>(gasHandle);
    }

    worldBounds_ = wb;
    return true;
}

bool OptixBackend::BuildTwoLevel(const HostTriangleMesh& staticMesh,
                                 const std::vector<HostTriangleMesh>& blasMeshes,
                                 const std::vector<HostInstanceDesc>& instances,
                                 const std::vector<Mat4f>* instanceEndTransforms,
                                 const std::vector<GpuCurve>* curves,
                                 const std::vector<GpuSpherePrim>* spheres, cudaStream_t stream) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    const bool hasStatic = !staticMesh.geom.empty();
    const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);
    const bool hasSpheres = (spheres != nullptr && !spheres->empty());
    const bool hasCurves = (curves != nullptr && !curves->empty());
    if (totalBlasSlots == 0u && !hasSpheres && !hasCurves) return true;

    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriCounts(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);

    std::vector<TriGeom> packedGeom;
    std::vector<TriShading> packedShading;
    std::vector<TriVertexExtra> packedVertexExtra;
    std::vector<uint8_t> packedSbtOffsets;

    bool anyExtra = !staticMesh.vertexExtra.empty();
    size_t totalUnique = hasStatic ? staticMesh.geom.size() : 0u;
    for (const auto& bm : blasMeshes) {
        totalUnique += bm.geom.size();
        if (!bm.vertexExtra.empty()) anyExtra = true;
    }
    packedGeom.reserve(totalUnique);
    packedShading.reserve(totalUnique);
    if (anyExtra) packedVertexExtra.reserve(totalUnique);
    packedSbtOffsets.reserve(totalUnique);

    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        blasTriOffsets[bi] = static_cast<uint32_t>(packedGeom.size());
        blasTriCounts[bi] = static_cast<uint32_t>(mesh.geom.size());
        Bounds3f lb;
        for (const TriGeom& tg : mesh.geom) {
            lb.Expand(tg.v0);
            lb.Expand(tg.v1);
            lb.Expand(tg.v2);
            packedSbtOffsets.push_back(((tg.flags & kTriFlagAlphaMask) != 0u) ? 1u : 0u);
        }
        blasLocalBounds[bi] = lb;
        packedGeom.insert(packedGeom.end(), mesh.geom.begin(), mesh.geom.end());
        packedShading.insert(packedShading.end(), mesh.shading.begin(), mesh.shading.end());
        if (anyExtra) {
            if (mesh.vertexExtra.size() == mesh.geom.size()) {
                packedVertexExtra.insert(packedVertexExtra.end(), mesh.vertexExtra.begin(),
                                         mesh.vertexExtra.end());
            } else {
                TriVertexExtra def{};
                def.vcol0 = 0xFFFFFFFFu;
                def.vcol1 = 0xFFFFFFFFu;
                def.vcol2 = 0xFFFFFFFFu;
                packedVertexExtra.insert(packedVertexExtra.end(), mesh.geom.size(), def);
            }
        }
    }

    if (packedGeom.empty() && !hasSpheres && !hasCurves) return true;

    std::vector<OptixTraversableHandle> blasHandles(totalBlasSlots, 0ull);
    if (!packedGeom.empty()) {
        dTriGeom_.Upload(packedGeom);
        dTriShading_.Upload(packedShading);
        if (!packedVertexExtra.empty()) {
            dTriVertexExtra_.Upload(packedVertexExtra);
        } else {
            dTriVertexExtra_.Free();
        }
        DeviceBuffer<uint8_t> dSbtOffsets;
        dSbtOffsets.Upload(packedSbtOffsets);

        impl_->gasBuffers.resize(totalBlasSlots);
        for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
            if (blasTriCounts[bi] == 0u) continue;
            uint32_t off = blasTriOffsets[bi];
            if (!BuildTriangleGAS(impl_->context, stream, impl_->tempBuffer, dTriGeom_.Data() + off,
                                  nullptr, blasTriCounts[bi], dSbtOffsets.Data() + off, false,
                                  impl_->gasBuffers[bi], &blasHandles[bi])) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    Bounds3f extraBounds;
    if (hasSpheres && !BuildSphereGAS(impl_->context, stream, impl_->tempBuffer, *spheres,
                                      impl_->sphereGasBuf, &impl_->sphereGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    if (hasCurves && !BuildCurveGAS(impl_->context, stream, impl_->tempBuffer, *curves,
                                    impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    impl_->extraPrimBounds = extraBounds;
    hasHwExtraPrims_ = (impl_->sphereGasHandle != 0ull || impl_->curveGasHandle != 0ull);

    std::vector<HostInstanceDesc> allInstances = instances;
    const bool hasInstMotion =
        (instanceEndTransforms != nullptr && instanceEndTransforms->size() == instances.size() &&
         !instances.empty());
    std::vector<Mat4f> allEndTransforms;
    if (hasInstMotion) {
        allEndTransforms = *instanceEndTransforms;
    }
    if (hasStatic) {
        allInstances.push_back(HostInstanceDesc{userBlasCount, Mat4f::Identity()});
        if (hasInstMotion) allEndTransforms.push_back(Mat4f::Identity());
    }

    std::vector<GpuInstance> gpuInsts;
    std::vector<GpuInstanceMotion> gpuInstMotion;
    std::vector<OptixInstance> optixInsts;
    std::vector<OptixMatrixMotionTransform> motionTransforms;
    std::vector<size_t> motionInstSlots;
    gpuInsts.reserve(allInstances.size());
    if (hasInstMotion) gpuInstMotion.reserve(allInstances.size());
    optixInsts.reserve(allInstances.size() + 2u);

    Bounds3f wb;
    uint64_t effectiveTris = 0ull;
    for (size_t ii = 0; ii < allInstances.size(); ++ii) {
        const HostInstanceDesc& desc = allInstances[ii];
        if (desc.blasIdx >= totalBlasSlots || blasTriCounts[desc.blasIdx] == 0u) {
            continue;
        }
        const uint32_t instId = static_cast<uint32_t>(gpuInsts.size());
        GpuInstance gi{};
        Mat4f inv = desc.objToWorld.Inverse();
        for (int i = 0; i < 12; ++i) {
            gi.worldToObj[i] = inv.m[i];
            gi.objToWorld[i] = desc.objToWorld.m[i];
        }
        gi.blasNodeOffset = 0u;
        gi.blasTriOffset = blasTriOffsets[desc.blasIdx];
        gi.flags = (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        gi.instanceId = instId;
        gpuInsts.push_back(gi);

        const Bounds3f& lb = blasLocalBounds[desc.blasIdx];
        for (int mask = 0; mask < 8; ++mask) {
            Point3f c((mask & 1) ? lb.pMax.x : lb.pMin.x, (mask & 2) ? lb.pMax.y : lb.pMin.y,
                      (mask & 4) ? lb.pMax.z : lb.pMin.z);
            wb.Expand(desc.objToWorld.TransformPoint(c));
        }

        OptixInstance oi{};
        oi.instanceId = instId;
        oi.sbtOffset = 0u;
        oi.visibilityMask = 255u;
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;

        if (hasInstMotion) {
            const Mat4f& endM = allEndTransforms[ii];
            GpuInstanceMotion gm{};
            Mat4f endInv = endM.Inverse();
            for (int i = 0; i < 12; ++i) {
                gm.worldToObjEnd[i] = endInv.m[i];
                gm.objToWorldEnd[i] = endM.m[i];
            }
            gpuInstMotion.push_back(gm);
            for (int mask = 0; mask < 8; ++mask) {
                Point3f c((mask & 1) ? lb.pMax.x : lb.pMin.x, (mask & 2) ? lb.pMax.y : lb.pMin.y,
                          (mask & 4) ? lb.pMax.z : lb.pMin.z);
                wb.Expand(endM.TransformPoint(c));
            }

            if (std::memcmp(desc.objToWorld.m.data(), endM.m.data(), 12u * sizeof(float)) != 0) {
                SetIdentityOptixTransform(oi.transform);
                oi.traversableHandle = 0ull;

                OptixMatrixMotionTransform mt{};
                mt.child = blasHandles[desc.blasIdx];
                mt.motionOptions.numKeys = 2;
                mt.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
                mt.motionOptions.timeBegin = 0.0f;
                mt.motionOptions.timeEnd = 1.0f;
                std::memcpy(mt.transform[0], desc.objToWorld.m.data(), 12u * sizeof(float));
                std::memcpy(mt.transform[1], endM.m.data(), 12u * sizeof(float));
                motionInstSlots.push_back(optixInsts.size());
                motionTransforms.push_back(mt);
            } else {
                std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
                oi.traversableHandle = blasHandles[desc.blasIdx];
            }
        } else {
            std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
            oi.traversableHandle = blasHandles[desc.blasIdx];
        }

        optixInsts.push_back(oi);
        effectiveTris += blasTriCounts[desc.blasIdx];
    }

    if (!motionTransforms.empty()) {
        impl_->dMotionTransforms.Upload(motionTransforms);
        for (size_t k = 0; k < motionTransforms.size(); ++k) {
            CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(impl_->dMotionTransforms.Data() + k);
            if (!OPTIX_OK(optixConvertPointerToTraversableHandle(
                    impl_->context, ptr, OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM,
                    &optixInsts[motionInstSlots[k]].traversableHandle))) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    if (hasHwExtraPrims_) {
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle, optixInsts);
        wb.Expand(extraBounds);
    }

    if (optixInsts.empty()) {
        ClearSceneAccel();
        return true;
    }

    dInstances_.Upload(gpuInsts);
    if (!gpuInstMotion.empty()) {
        dInstanceMotion_.Upload(gpuInstMotion);
    }
    impl_->dOptixInsts.Upload(optixInsts);

    impl_->blasHandles = blasHandles;
    impl_->blasLocalBounds = blasLocalBounds;
    impl_->blasTriOffsets = blasTriOffsets;
    impl_->blasTriCounts = blasTriCounts;
    impl_->hasStaticMesh = hasStatic;
    impl_->userBlasCount = userBlasCount;
    impl_->hasMotionInstances = !motionTransforms.empty();
    impl_->iasInstanceCount = static_cast<uint32_t>(optixInsts.size());

    OptixTraversableHandle iasHandle = 0ull;
    if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                          impl_->dOptixInsts, impl_->iasInstanceCount, impl_->hasMotionInstances,
                          false, &iasHandle)) {
        ClearSceneAccel();
        return false;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    traversable_ = static_cast<uint64_t>(iasHandle);
    isTwoLevel_ = true;
    instanceCount_ = static_cast<uint32_t>(gpuInsts.size());
    uniqueTriCount_ = static_cast<uint32_t>(packedGeom.size());
    worldBounds_ = wb;
    stats_.nodeCount = totalBlasSlots + 1u;
    stats_.triCount = static_cast<uint32_t>(std::min<uint64_t>(effectiveTris, 0xFFFFFFFFull));
    stats_.leafCount = instanceCount_;
    stats_.maxDepth = 2u;
    stats_.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool OptixBackend::RefitTLAS(const std::vector<HostInstanceDesc>& instances, cudaStream_t stream) {
    if (!IsReady() || !isTwoLevel_ || impl_ == nullptr || impl_->blasHandles.empty()) {
        return false;
    }
    std::vector<HostInstanceDesc> allInstances = instances;
    if (impl_->hasStaticMesh) {
        allInstances.push_back(HostInstanceDesc{impl_->userBlasCount, Mat4f::Identity()});
    }
    const size_t totalSlots = impl_->blasHandles.size();
    std::vector<GpuInstance> gpuInsts;
    std::vector<OptixInstance> optixInsts;
    gpuInsts.reserve(allInstances.size());
    optixInsts.reserve(allInstances.size() + 2u);

    Bounds3f wb;
    uint64_t effectiveTris = 0ull;
    for (const HostInstanceDesc& desc : allInstances) {
        if (desc.blasIdx >= totalSlots || impl_->blasTriCounts[desc.blasIdx] == 0u) continue;
        const uint32_t instId = static_cast<uint32_t>(gpuInsts.size());
        GpuInstance gi{};
        Mat4f inv = desc.objToWorld.Inverse();
        for (int i = 0; i < 12; ++i) {
            gi.worldToObj[i] = inv.m[i];
            gi.objToWorld[i] = desc.objToWorld.m[i];
        }
        gi.blasNodeOffset = 0u;
        gi.blasTriOffset = impl_->blasTriOffsets[desc.blasIdx];
        gi.flags = (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        gi.instanceId = instId;
        gpuInsts.push_back(gi);

        OptixInstance oi{};
        std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
        oi.instanceId = instId;
        oi.sbtOffset = 0u;
        oi.visibilityMask = 255u;
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = impl_->blasHandles[desc.blasIdx];
        optixInsts.push_back(oi);

        const Bounds3f& lb = impl_->blasLocalBounds[desc.blasIdx];
        for (int mask = 0; mask < 8; ++mask) {
            Point3f c((mask & 1) ? lb.pMax.x : lb.pMin.x, (mask & 2) ? lb.pMax.y : lb.pMin.y,
                      (mask & 4) ? lb.pMax.z : lb.pMin.z);
            wb.Expand(desc.objToWorld.TransformPoint(c));
        }
        effectiveTris += impl_->blasTriCounts[desc.blasIdx];
    }
    if (hasHwExtraPrims_) {
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle, optixInsts);
        wb.Expand(impl_->extraPrimBounds);
    }
    if (optixInsts.empty()) {
        return false;
    }

    const uint32_t newIasCount = static_cast<uint32_t>(optixInsts.size());
    const bool canUpdateInPlace =
        (newIasCount == impl_->iasInstanceCount) && !impl_->hasMotionInstances;

    dInstances_.Upload(gpuInsts);
    dInstanceMotion_.Free();
    impl_->dMotionTransforms.Free();
    impl_->hasMotionInstances = false;
    impl_->dOptixInsts.Upload(optixInsts);

    OptixTraversableHandle iasHandle =
        canUpdateInPlace ? static_cast<OptixTraversableHandle>(traversable_) : 0ull;
    if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                          impl_->dOptixInsts, newIasCount, false, canUpdateInPlace, &iasHandle)) {
        return false;
    }

    traversable_ = static_cast<uint64_t>(iasHandle);
    impl_->iasInstanceCount = newIasCount;
    instanceCount_ = static_cast<uint32_t>(gpuInsts.size());
    stats_.triCount = static_cast<uint32_t>(std::min<uint64_t>(effectiveTris, 0xFFFFFFFFull));
    stats_.leafCount = instanceCount_;
    worldBounds_ = wb;
    return true;
}

static void LaunchOptixPipeline(OptixPipeline pipeline, OptixLaunchParams* hRing,
                                OptixLaunchParams* dRing, cudaEvent_t* ringEvents,
                                bool* ringEventRecorded, uint32_t& ringIdx,
                                const OptixShaderBindingTable& sbt, const OptixLaunchParams& params,
                                uint32_t launchWidth, cudaStream_t stream, const char* label) {
    uint32_t slot = ringIdx;
    ringIdx = (ringIdx + 1u) % kParamRingSize;
    if (ringEventRecorded[slot]) {
        CUDA_CHECK(cudaEventSynchronize(ringEvents[slot]));
    }
    hRing[slot] = params;
    OptixLaunchParams* dSlot = dRing + slot;
    OptixLaunchParams* hSlot = hRing + slot;
    const size_t bytes = sizeof(OptixLaunchParams);
    CUDA_CHECK(cudaMemcpyAsync(dSlot, hSlot, bytes, cudaMemcpyHostToDevice, stream));
    if (!OPTIX_OK(optixLaunch(pipeline, stream, reinterpret_cast<CUdeviceptr>(dSlot),
                              sizeof(OptixLaunchParams), &sbt, launchWidth, 1u, 1u))) {
        std::fprintf(stderr, "[OptiX] %s launch failed.\n", label);
    }
    CUDA_CHECK(cudaEventRecord(ringEvents[slot], stream));
    ringEventRecorded[slot] = true;
}

void OptixBackend::LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing, impl_->dParamsRing.Data(),
                        impl_->ringEvents, impl_->ringEventRecorded, ringIdx_, impl_->sbtClosest,
                        params, launchWidth, stream, "Closest-hit");
}

void OptixBackend::LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing, impl_->dParamsRing.Data(),
                        impl_->ringEvents, impl_->ringEventRecorded, ringIdx_, impl_->sbtShadow,
                        params, launchWidth, stream, "Shadow-ray");
}

void OptixBackend::LaunchSssRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                 cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing, impl_->dParamsRing.Data(),
                        impl_->ringEvents, impl_->ringEventRecorded, ringIdx_, impl_->sbtSss,
                        params, launchWidth, stream, "SSS-ray");
}

} // namespace pbrt
