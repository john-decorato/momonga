#include "accel/optix_backend.hpp"

#include "accel/embree_bvh_builder.hpp"
#include "accel/extra_prim_bvh.hpp"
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
#include <memory>
#include <mutex>

namespace pbrt {

namespace {

static_assert(offsetof(TriGeom, v0) == 0 && offsetof(TriGeom, v1) == 16 &&
                  offsetof(TriGeom, v2) == 32 && sizeof(TriGeom) == 48,
              "TriGeom vertex layout must stay 16-byte strided for zero-copy OptiX GAS build");
static_assert(offsetof(GpuSpherePrim, center) == 0 && offsetof(GpuSpherePrim, radius) == 12 &&
                  sizeof(GpuSpherePrim) == 32,
              "GpuSpherePrim layout must match OptiX sphere build input");
static_assert(sizeof(OptixSRTData) == 64, "OptixSRTData must be 64 bytes");
static_assert(OPTIX_TRANSFORM_BYTE_ALIGNMENT == 64,
              "OPTIX_TRANSFORM_BYTE_ALIGNMENT expected to be 64 bytes");

constexpr uint32_t kParamRingSize = 512u;

enum OptixPgIndex : uint8_t {
    kPgRaygenClosest = 0u,
    kPgRaygenShadow = 1u,
    kPgRaygenSss = 2u,
    kPgMissClosest = 3u,
    kPgMissShadow = 4u,
    kPgTriOpaqueClosest = 5u,
    kPgTriOpaqueShadow = 6u,
    kPgTriOpaqueSss = 7u,
    kPgTriAlphaClosest = 8u,
    kPgTriAlphaShadow = 9u,
    kPgTriAlphaSss = 10u,
    kPgSphereClosest = 11u,
    kPgSphereShadow = 12u,
    kPgSphereSss = 13u,
    kPgCurveBuiltinClosest = 14u,
    kPgCurveBuiltinShadow = 15u,
    kPgCurveBuiltinSss = 16u,
    kPgCurveCustomClosest = 17u,
    kPgCurveCustomShadow = 18u,
    kPgCurveCustomSss = 19u,
    kPgAnalyticClosest = 20u,
    kPgAnalyticShadow = 21u,
    kPgAnalyticSss = 22u,
    kOptixPgCount = 23u,
};

constexpr uint32_t kOptixMissCount = 2u;
constexpr uint32_t kOptixRayTypeCount = 3u;

enum OptixHitgroupSbtOffset : uint8_t {
    kSbtTriOpaque = 0u,
    kSbtTriAlpha = 3u,
    kSbtTriAlphaForced = 6u,
    kSbtSphere = 9u,
    kSbtCurveBuiltin = 12u,
    kSbtCurveCustom = 15u,
    kSbtAnalytic = 18u,
    kSbtHitgroupCount = 21u,
};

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

struct SharedOptixPipeline {
    CUcontext cudaCtx = nullptr;
    OptixDeviceContext context = nullptr;
    OptixModule module = nullptr;
    OptixModule curveIsModule = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixProgramGroup pgs[kOptixPgCount]{};
    void* dRaygenClosestSbt = nullptr;
    void* dRaygenShadowSbt = nullptr;
    void* dRaygenSssSbt = nullptr;
    void* dMissSbt = nullptr;
    void* dHitgroupSbt = nullptr;
    OptixShaderBindingTable sbtClosest{};
    OptixShaderBindingTable sbtShadow{};
    OptixShaderBindingTable sbtSss{};
    bool valid = false;

    SharedOptixPipeline() = default;
    ~SharedOptixPipeline() { Destroy(); }
    SharedOptixPipeline(const SharedOptixPipeline&) = delete;
    SharedOptixPipeline& operator=(const SharedOptixPipeline&) = delete;

    void Destroy() noexcept {
        bool pushed = false;
        CUcontext curCtx = nullptr;
        if (cudaCtx != nullptr && cuCtxGetCurrent(&curCtx) == CUDA_SUCCESS && curCtx != cudaCtx) {
            if (cuCtxPushCurrent(cudaCtx) == CUDA_SUCCESS) {
                pushed = true;
            }
        }
        auto freeSbt = [](void*& ptr) noexcept {
            if (ptr != nullptr) {
                cudaError_t err = cudaFree(ptr); // gpu-lint: allow-unchecked-cuda (no-exit dtor)
                if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                    std::fprintf(stderr, "[OptiX] SBT cudaFree warning: %s\n",
                                 cudaGetErrorString(err));
                }
                ptr = nullptr;
            }
        };
        freeSbt(dRaygenClosestSbt);
        freeSbt(dRaygenShadowSbt);
        freeSbt(dRaygenSssSbt);
        freeSbt(dMissSbt);
        freeSbt(dHitgroupSbt);
        if (pipeline != nullptr) {
            optixPipelineDestroy(pipeline);
            pipeline = nullptr;
        }
        for (OptixProgramGroup& pg : pgs) {
            if (pg != nullptr) {
                optixProgramGroupDestroy(pg);
                pg = nullptr;
            }
        }
        if (curveIsModule != nullptr) {
            optixModuleDestroy(curveIsModule);
            curveIsModule = nullptr;
        }
        if (module != nullptr) {
            optixModuleDestroy(module);
            module = nullptr;
        }
        if (pushed) {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
        cudaCtx = nullptr;
        context = nullptr;
        sbtClosest = {};
        sbtShadow = {};
        sbtSss = {};
        valid = false;
    }
};

static std::mutex gSharedOptixCtxMtx;
static OptixDeviceContext gSharedOptixCtx = nullptr;
static CUcontext gSharedOptixCudaCtx = nullptr;
static std::shared_ptr<SharedOptixPipeline> gSharedPipeline;

OptixDeviceContext AcquireSharedOptixContextLocked(CUcontext cuCtx) {
    if (gSharedOptixCtx != nullptr && gSharedOptixCudaCtx == cuCtx) {
        return gSharedOptixCtx;
    }
    gSharedPipeline.reset();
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
    return gSharedOptixCtx;
}

std::shared_ptr<SharedOptixPipeline> EnsureSharedOptixPipelineLocked(OptixDeviceContext ctx,
                                                                     CUcontext cuCtx) {
    if (gSharedPipeline && gSharedPipeline->valid && gSharedPipeline->context == ctx &&
        gSharedPipeline->cudaCtx == cuCtx) {
        return gSharedPipeline;
    }
    auto next = std::make_shared<SharedOptixPipeline>();
    next->cudaCtx = cuCtx;
    next->context = ctx;

    OptixPipelineCompileOptions pipeCompileOpts{};
    pipeCompileOpts.usesMotionBlur = 1;
    pipeCompileOpts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipeCompileOpts.numPayloadValues = 7;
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
    if (!OPTIX_OK(optixModuleCreate(ctx, &modOpts, &pipeCompileOpts,
                                    reinterpret_cast<const char*>(kOptixProgramsIR),
                                    kOptixProgramsIRSize, logBuf, &logSize, &next->module))) {
        if (logSize > 1) std::fprintf(stderr, "[OptiX] Module log: %s\n", logBuf);
        return nullptr;
    }

    OptixBuiltinISOptions curveIsOpts{};
    curveIsOpts.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER;
    curveIsOpts.usesMotionBlur = 0;
    curveIsOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    curveIsOpts.curveEndcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;
    if (!OPTIX_OK(optixBuiltinISModuleGet(ctx, &modOpts, &pipeCompileOpts, &curveIsOpts,
                                          &next->curveIsModule))) {
        return nullptr;
    }

    OptixProgramGroupOptions pgOpts{};
    auto makePg = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* outPg) -> bool {
        size_t sz = sizeof(logBuf);
        if (!OPTIX_OK(optixProgramGroupCreate(ctx, &desc, 1, &pgOpts, logBuf, &sz, outPg))) {
            if (sz > 1) std::fprintf(stderr, "[OptiX] PG log: %s\n", logBuf);
            return false;
        }
        return true;
    };

    OptixModule mod = next->module;
    OptixModule curveMod = next->curveIsModule;

    OptixProgramGroupDesc descs[kOptixPgCount]{};
    descs[kPgRaygenClosest].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[kPgRaygenClosest].raygen.module = mod;
    descs[kPgRaygenClosest].raygen.entryFunctionName = "__raygen__closest_hit";

    descs[kPgRaygenShadow].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[kPgRaygenShadow].raygen.module = mod;
    descs[kPgRaygenShadow].raygen.entryFunctionName = "__raygen__shadow";

    descs[kPgRaygenSss].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[kPgRaygenSss].raygen.module = mod;
    descs[kPgRaygenSss].raygen.entryFunctionName = "__raygen__sss";

    descs[kPgMissClosest].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[kPgMissClosest].miss.module = mod;
    descs[kPgMissClosest].miss.entryFunctionName = "__miss__closest";

    descs[kPgMissShadow].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[kPgMissShadow].miss.module = mod;
    descs[kPgMissShadow].miss.entryFunctionName = "__miss__shadow";

    descs[kPgTriOpaqueClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgTriOpaqueClosest].hitgroup.moduleCH = mod;
    descs[kPgTriOpaqueClosest].hitgroup.entryFunctionNameCH = "__closesthit__closest";

    descs[kPgTriOpaqueShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;

    descs[kPgTriOpaqueSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgTriOpaqueSss].hitgroup.moduleCH = mod;
    descs[kPgTriOpaqueSss].hitgroup.entryFunctionNameCH = "__closesthit__closest";
    descs[kPgTriOpaqueSss].hitgroup.moduleAH = mod;
    descs[kPgTriOpaqueSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_local";

    descs[kPgTriAlphaClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgTriAlphaClosest].hitgroup.moduleCH = mod;
    descs[kPgTriAlphaClosest].hitgroup.entryFunctionNameCH = "__closesthit__closest";
    descs[kPgTriAlphaClosest].hitgroup.moduleAH = mod;
    descs[kPgTriAlphaClosest].hitgroup.entryFunctionNameAH = "__anyhit__alpha_closest";

    descs[kPgTriAlphaShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgTriAlphaShadow].hitgroup.moduleAH = mod;
    descs[kPgTriAlphaShadow].hitgroup.entryFunctionNameAH = "__anyhit__alpha_shadow";

    descs[kPgTriAlphaSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgTriAlphaSss].hitgroup.moduleCH = mod;
    descs[kPgTriAlphaSss].hitgroup.entryFunctionNameCH = "__closesthit__closest";
    descs[kPgTriAlphaSss].hitgroup.moduleAH = mod;
    descs[kPgTriAlphaSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_local";

    descs[kPgSphereClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgSphereClosest].hitgroup.moduleCH = mod;
    descs[kPgSphereClosest].hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    descs[kPgSphereClosest].hitgroup.moduleIS = mod;
    descs[kPgSphereClosest].hitgroup.entryFunctionNameIS = "__intersection__sphere";

    descs[kPgSphereShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgSphereShadow].hitgroup.moduleIS = mod;
    descs[kPgSphereShadow].hitgroup.entryFunctionNameIS = "__intersection__sphere";

    descs[kPgSphereSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgSphereSss].hitgroup.moduleCH = mod;
    descs[kPgSphereSss].hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    descs[kPgSphereSss].hitgroup.moduleAH = mod;
    descs[kPgSphereSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_sphere";
    descs[kPgSphereSss].hitgroup.moduleIS = mod;
    descs[kPgSphereSss].hitgroup.entryFunctionNameIS = "__intersection__sphere";

    descs[kPgCurveBuiltinClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveBuiltinClosest].hitgroup.moduleCH = mod;
    descs[kPgCurveBuiltinClosest].hitgroup.entryFunctionNameCH = "__closesthit__curve";
    descs[kPgCurveBuiltinClosest].hitgroup.moduleAH = mod;
    descs[kPgCurveBuiltinClosest].hitgroup.entryFunctionNameAH = "__anyhit__curve_closest";
    descs[kPgCurveBuiltinClosest].hitgroup.moduleIS = curveMod;

    descs[kPgCurveBuiltinShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveBuiltinShadow].hitgroup.moduleAH = mod;
    descs[kPgCurveBuiltinShadow].hitgroup.entryFunctionNameAH = "__anyhit__curve_shadow";
    descs[kPgCurveBuiltinShadow].hitgroup.moduleIS = curveMod;

    descs[kPgCurveBuiltinSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveBuiltinSss].hitgroup.moduleAH = mod;
    descs[kPgCurveBuiltinSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_ignore";
    descs[kPgCurveBuiltinSss].hitgroup.moduleIS = curveMod;

    descs[kPgCurveCustomClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveCustomClosest].hitgroup.moduleCH = mod;
    descs[kPgCurveCustomClosest].hitgroup.entryFunctionNameCH = "__closesthit__curve_custom";
    descs[kPgCurveCustomClosest].hitgroup.moduleIS = mod;
    descs[kPgCurveCustomClosest].hitgroup.entryFunctionNameIS = "__intersection__curve_custom";

    descs[kPgCurveCustomShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveCustomShadow].hitgroup.moduleIS = mod;
    descs[kPgCurveCustomShadow].hitgroup.entryFunctionNameIS = "__intersection__curve_custom";

    descs[kPgCurveCustomSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgCurveCustomSss].hitgroup.moduleAH = mod;
    descs[kPgCurveCustomSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_ignore";
    descs[kPgCurveCustomSss].hitgroup.moduleIS = mod;
    descs[kPgCurveCustomSss].hitgroup.entryFunctionNameIS = "__intersection__curve_custom";

    descs[kPgAnalyticClosest].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgAnalyticClosest].hitgroup.moduleCH = mod;
    descs[kPgAnalyticClosest].hitgroup.entryFunctionNameCH = "__closesthit__analytic";
    descs[kPgAnalyticClosest].hitgroup.moduleIS = mod;
    descs[kPgAnalyticClosest].hitgroup.entryFunctionNameIS = "__intersection__analytic";

    descs[kPgAnalyticShadow].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgAnalyticShadow].hitgroup.moduleIS = mod;
    descs[kPgAnalyticShadow].hitgroup.entryFunctionNameIS = "__intersection__analytic";

    descs[kPgAnalyticSss].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[kPgAnalyticSss].hitgroup.moduleCH = mod;
    descs[kPgAnalyticSss].hitgroup.entryFunctionNameCH = "__closesthit__analytic";
    descs[kPgAnalyticSss].hitgroup.moduleAH = mod;
    descs[kPgAnalyticSss].hitgroup.entryFunctionNameAH = "__anyhit__sss_analytic";
    descs[kPgAnalyticSss].hitgroup.moduleIS = mod;
    descs[kPgAnalyticSss].hitgroup.entryFunctionNameIS = "__intersection__analytic";

    for (size_t i = 0; i < kOptixPgCount; ++i) {
        if (!makePg(descs[i], &next->pgs[i])) {
            return nullptr;
        }
    }

    OptixPipelineLinkOptions linkOpts{};
    linkOpts.maxTraceDepth = 1;
    logSize = sizeof(logBuf);
    if (!OPTIX_OK(optixPipelineCreate(ctx, &pipeCompileOpts, &linkOpts, next->pgs, kOptixPgCount,
                                      logBuf, &logSize, &next->pipeline))) {
        if (logSize > 1) std::fprintf(stderr, "[OptiX] Pipeline log: %s\n", logBuf);
        return nullptr;
    }

    OptixStackSizes stackSizes{};
    for (OptixProgramGroup pg : next->pgs) {
        OptixStackSizes ss{};
        if (!OPTIX_OK(optixProgramGroupGetStackSize(pg, &ss, next->pipeline))) {
            return nullptr;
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
                                             &contStack)) ||
        !OPTIX_OK(
            optixPipelineSetStackSize(next->pipeline, dcStackTrav, dcStackState, contStack, 3u))) {
        return nullptr;
    }

    EmptyRecord recs[kOptixPgCount]{};
    for (size_t i = 0; i < kOptixPgCount; ++i) {
        if (!OPTIX_OK(optixSbtRecordPackHeader(next->pgs[i], &recs[i]))) {
            return nullptr;
        }
    }

    EmptyRecord hitgroupRecs[kSbtHitgroupCount]{};
    for (size_t i = 0; i < kOptixRayTypeCount; ++i) {
        hitgroupRecs[kSbtTriOpaque + i] = recs[kPgTriOpaqueClosest + i];
        hitgroupRecs[kSbtTriAlpha + i] = recs[kPgTriAlphaClosest + i];
        hitgroupRecs[kSbtTriAlphaForced + i] = recs[kPgTriAlphaClosest + i];
        hitgroupRecs[kSbtSphere + i] = recs[kPgSphereClosest + i];
        hitgroupRecs[kSbtCurveBuiltin + i] = recs[kPgCurveBuiltinClosest + i];
        hitgroupRecs[kSbtCurveCustom + i] = recs[kPgCurveCustomClosest + i];
        hitgroupRecs[kSbtAnalytic + i] = recs[kPgAnalyticClosest + i];
    }

    auto allocUpload = [](void** dst, const void* src, size_t bytes) {
        CUDA_CHECK(cudaMalloc(dst, bytes));
        CUDA_CHECK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
    };
    allocUpload(&next->dRaygenClosestSbt, &recs[kPgRaygenClosest], sizeof(EmptyRecord));
    allocUpload(&next->dRaygenShadowSbt, &recs[kPgRaygenShadow], sizeof(EmptyRecord));
    allocUpload(&next->dRaygenSssSbt, &recs[kPgRaygenSss], sizeof(EmptyRecord));
    allocUpload(&next->dMissSbt, &recs[kPgMissClosest], kOptixMissCount * sizeof(EmptyRecord));
    allocUpload(&next->dHitgroupSbt, hitgroupRecs, kSbtHitgroupCount * sizeof(EmptyRecord));

    next->sbtClosest.raygenRecord = reinterpret_cast<CUdeviceptr>(next->dRaygenClosestSbt);
    next->sbtClosest.missRecordBase = reinterpret_cast<CUdeviceptr>(next->dMissSbt);
    next->sbtClosest.missRecordStrideInBytes = sizeof(EmptyRecord);
    next->sbtClosest.missRecordCount = kOptixMissCount;
    next->sbtClosest.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(next->dHitgroupSbt);
    next->sbtClosest.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    next->sbtClosest.hitgroupRecordCount = kSbtHitgroupCount;

    next->sbtShadow = next->sbtClosest;
    next->sbtShadow.raygenRecord = reinterpret_cast<CUdeviceptr>(next->dRaygenShadowSbt);

    next->sbtSss = next->sbtClosest;
    next->sbtSss.raygenRecord = reinterpret_cast<CUdeviceptr>(next->dRaygenSssSbt);

    next->valid = true;
    gSharedPipeline = next;
    return gSharedPipeline;
}

} // namespace

void* OptixBackend::AcquireSharedOptixContext() {
    CUDA_CHECK(cudaFree(nullptr));
    if (!IsAvailable()) return nullptr;
    CUcontext cuCtx = nullptr;
    if (cuCtxGetCurrent(&cuCtx) != CUDA_SUCCESS || cuCtx == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(gSharedOptixCtxMtx);
    return reinterpret_cast<void*>(AcquireSharedOptixContextLocked(cuCtx));
}

struct OptixBackend::Impl {
    std::shared_ptr<SharedOptixPipeline> sharedPipeline;
    OptixDeviceContext context = nullptr;
    OptixPipeline pipeline = nullptr;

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
    DeviceBuffer<Vec3f> dFlatVertKeys;
    std::vector<DeviceBuffer<TriGeom>> blasEndGeomBuffers;
    OptixTraversableHandle flatTriGasHandle = 0ull;
    bool flatTriAllowUpdate = false;
    bool flatHasWrapperIas = false;
    bool flatHasMotion = false;

    DeviceBuffer<uint8_t> sphereGasBuf;
    OptixTraversableHandle sphereGasHandle = 0ull;
    DeviceBuffer<uint8_t> curveGasBuf;
    OptixTraversableHandle curveGasHandle = 0ull;
    bool curveIsCustom = false;
    DeviceBuffer<uint8_t> analyticGasBuf;
    OptixTraversableHandle analyticGasHandle = 0ull;
    Bounds3f extraPrimBounds;

    DeviceBuffer<OptixInstance> dOptixInsts;
    DeviceBuffer<uint8_t> dSrtMotionBuf;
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
    hasBlasTriMotion_ = false;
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
        impl_->dFlatVertKeys.Free();
        impl_->blasEndGeomBuffers.clear();
        impl_->flatTriGasHandle = 0ull;
        impl_->flatTriAllowUpdate = false;
        impl_->flatHasWrapperIas = false;
        impl_->flatHasMotion = false;
        impl_->sphereGasBuf.Free();
        impl_->sphereGasHandle = 0ull;
        impl_->curveGasBuf.Free();
        impl_->curveGasHandle = 0ull;
        impl_->curveIsCustom = false;
        impl_->analyticGasBuf.Free();
        impl_->analyticGasHandle = 0ull;
        impl_->extraPrimBounds = Bounds3f();
        impl_->dOptixInsts.Free();
        impl_->dSrtMotionBuf.Free();
        impl_->iasBuffer.Free();
    }
    dInstances_.Free();
    dTriGeom_.Free();
    dTriShading_.Free();
    dTriVertexExtra_.Free();
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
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
        impl_->pipeline = nullptr; // Owned by shared OptixBackend pipeline cache
        impl_->context = nullptr;  // Owned by shared OptixBackend context cache

        delete impl_;
        impl_ = nullptr;
    }
    initialized_ = false;
}

bool OptixBackend::Initialize() {
    if (initialized_) return true;
    if (!IsAvailable()) return false;

    CUDA_CHECK(cudaFree(nullptr));
    CUcontext cuCtx = nullptr;
    if (cuCtxGetCurrent(&cuCtx) != CUDA_SUCCESS || cuCtx == nullptr) {
        std::fprintf(stderr, "[OptiX] Failed to query current CUDA context.\n");
        return false;
    }

    OptixDeviceContext sharedCtx = nullptr;
    std::shared_ptr<SharedOptixPipeline> pinnedPipeline;
    {
        std::lock_guard<std::mutex> lock(gSharedOptixCtxMtx);
        sharedCtx = AcquireSharedOptixContextLocked(cuCtx);
        if (sharedCtx == nullptr) {
            std::fprintf(stderr, "[OptiX] Failed to acquire shared OptiX device context.\n");
            return false;
        }
        pinnedPipeline = EnsureSharedOptixPipelineLocked(sharedCtx, cuCtx);
        if (!pinnedPipeline) {
            return false;
        }
    }

    impl_ = new Impl();
    impl_->sharedPipeline = pinnedPipeline;
    impl_->context = sharedCtx;
    impl_->pipeline = pinnedPipeline->pipeline;
    impl_->sbtClosest = pinnedPipeline->sbtClosest;
    impl_->sbtShadow = pinnedPipeline->sbtShadow;
    impl_->sbtSss = pinnedPipeline->sbtSss;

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

static bool BuildTriangleGASKeys(OptixDeviceContext ctx, cudaStream_t stream,
                                 DeviceBuffer<uint8_t>& scratchTemp,
                                 const std::vector<CUdeviceptr>& vertPtrs, uint32_t vertexStride,
                                 uint32_t triCount, const uint8_t* dSbtOffsets, bool allowUpdate,
                                 float timeStart, float timeEnd, DeviceBuffer<uint8_t>& outGasBuf,
                                 OptixTraversableHandle* outHandle) {
    if (vertPtrs.empty()) return false;
    const uint32_t triInputFlags[2] = {
        OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
        OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL,
    };

    OptixBuildInput triInput{};
    triInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triInput.triangleArray.vertexBuffers = vertPtrs.data();
    triInput.triangleArray.numVertices = triCount * 3u;
    triInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triInput.triangleArray.vertexStrideInBytes = vertexStride;
    triInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
    triInput.triangleArray.flags = triInputFlags;
    triInput.triangleArray.numSbtRecords = 2u;
    triInput.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(dSbtOffsets);
    triInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint8_t);
    triInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint8_t);

    const bool hasMotion = (vertPtrs.size() >= 2u);
    const bool doCompact = !allowUpdate;
    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags =
        OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
        (allowUpdate ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : OPTIX_BUILD_FLAG_ALLOW_COMPACTION);
    accelOpts.operation = OPTIX_BUILD_OPERATION_BUILD;
    if (hasMotion) {
        accelOpts.motionOptions.numKeys = static_cast<unsigned short>(vertPtrs.size());
        accelOpts.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        accelOpts.motionOptions.timeBegin = timeStart;
        accelOpts.motionOptions.timeEnd = timeEnd;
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

static bool BuildCustomCurveGAS(OptixDeviceContext ctx, cudaStream_t stream,
                                DeviceBuffer<uint8_t>& scratchTemp,
                                const std::vector<GpuCurve>& curves,
                                const std::vector<GpuCurveExt>& curveExts,
                                const std::vector<GpuCurveMotion>& curveMotion,
                                const std::vector<GpuExtraPrimTransform>& xforms,
                                const std::vector<GpuExtraPrimMotion>& motions,
                                DeviceBuffer<uint8_t>& outGasBuf, OptixTraversableHandle* outHandle,
                                Bounds3f* outBounds) {
    *outHandle = 0ull;
    if (curves.empty()) return true;

    std::vector<OptixAabb> aabbs(curves.size());
    for (size_t i = 0; i < curves.size(); ++i) {
        const GpuCurveExt* ext = (i < curveExts.size()) ? &curveExts[i] : nullptr;
        const GpuCurveMotion* mot = (i < curveMotion.size()) ? &curveMotion[i] : nullptr;
        Bounds3f b = ComputeCurveWorldBounds(curves[i], ext, mot, xforms, motions);
        outBounds->Expand(b);
        aabbs[i] = OptixAabb{b.pMin.x, b.pMin.y, b.pMin.z, b.pMax.x, b.pMax.y, b.pMax.z};
    }

    DeviceBuffer<OptixAabb> dAabbs;
    dAabbs.Upload(aabbs);
    CUdeviceptr aabbPtr = reinterpret_cast<CUdeviceptr>(dAabbs.Data());
    const uint32_t flag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = &aabbPtr;
    input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(curves.size());
    input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    input.customPrimitiveArray.flags = &flag;
    input.customPrimitiveArray.numSbtRecords = 1u;

    return BuildCompactedGASFromInput(ctx, stream, scratchTemp, input, outGasBuf, outHandle);
}

static bool BuildAnalyticGAS(OptixDeviceContext ctx, cudaStream_t stream,
                             DeviceBuffer<uint8_t>& scratchTemp,
                             const std::vector<GpuAnalyticPrim>& analyticPrims,
                             const std::vector<GpuExtraPrimTransform>& xforms,
                             const std::vector<GpuExtraPrimMotion>& motions,
                             DeviceBuffer<uint8_t>& outGasBuf, OptixTraversableHandle* outHandle,
                             Bounds3f* outBounds) {
    *outHandle = 0ull;
    if (analyticPrims.empty()) return true;

    std::vector<OptixAabb> aabbs(analyticPrims.size());
    for (size_t i = 0; i < analyticPrims.size(); ++i) {
        Bounds3f b = ComputeAnalyticPrimWorldBounds(analyticPrims[i], xforms, motions);
        outBounds->Expand(b);
        aabbs[i] = OptixAabb{b.pMin.x, b.pMin.y, b.pMin.z, b.pMax.x, b.pMax.y, b.pMax.z};
    }

    DeviceBuffer<OptixAabb> dAabbs;
    dAabbs.Upload(aabbs);
    CUdeviceptr aabbPtr = reinterpret_cast<CUdeviceptr>(dAabbs.Data());
    const uint32_t flag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = &aabbPtr;
    input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(analyticPrims.size());
    input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    input.customPrimitiveArray.flags = &flag;
    input.customPrimitiveArray.numSbtRecords = 1u;

    return BuildCompactedGASFromInput(ctx, stream, scratchTemp, input, outGasBuf, outHandle);
}

static void SetIdentityOptixTransform(float dst[12]) {
    const Mat4f id = Mat4f::Identity();
    std::memcpy(dst, id.m.data(), 12u * sizeof(float));
}

static void AppendExtraPrimOptixInstances(OptixTraversableHandle sphereGasHandle,
                                          OptixTraversableHandle curveGasHandle, bool curveIsCustom,
                                          OptixTraversableHandle analyticGasHandle,
                                          std::vector<OptixInstance>& optixInsts) {
    if (sphereGasHandle != 0ull) {
        OptixInstance si{};
        SetIdentityOptixTransform(si.transform);
        si.instanceId = 0u;
        si.sbtOffset = kSbtSphere;
        si.visibilityMask = 255u;
        si.flags = OPTIX_INSTANCE_FLAG_NONE;
        si.traversableHandle = sphereGasHandle;
        optixInsts.push_back(si);
    }
    if (curveGasHandle != 0ull) {
        OptixInstance ci{};
        SetIdentityOptixTransform(ci.transform);
        ci.instanceId = 0u;
        ci.sbtOffset = curveIsCustom ? kSbtCurveCustom : kSbtCurveBuiltin;
        ci.visibilityMask = 255u;
        ci.flags = OPTIX_INSTANCE_FLAG_NONE;
        ci.traversableHandle = curveGasHandle;
        optixInsts.push_back(ci);
    }
    if (analyticGasHandle != 0ull) {
        OptixInstance ai{};
        SetIdentityOptixTransform(ai.transform);
        ai.instanceId = 0u;
        ai.sbtOffset = kSbtAnalytic;
        ai.visibilityMask = 255u;
        ai.flags = OPTIX_INSTANCE_FLAG_NONE;
        ai.traversableHandle = analyticGasHandle;
        optixInsts.push_back(ai);
    }
}

static GpuDecomposedTransform EvaluateAnimDecomposedAtTime(const AnimatedTransform& anim, float t) {
    if (anim.keys.empty()) {
        float id[12] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        return DecomposeAffine3x4ToSRT(id, t);
    }
    if (anim.keys.size() == 1u || t <= anim.keys.front().time) {
        return anim.keys.front();
    }
    if (t >= anim.keys.back().time) {
        return anim.keys.back();
    }
    size_t lo = 0u;
    size_t hi = anim.keys.size() - 1u;
    while (lo + 1u < hi) {
        size_t mid = lo + ((hi - lo) >> 1u);
        if (anim.keys[mid].time <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float dt = std::max(1e-8f, anim.keys[lo + 1u].time - anim.keys[lo].time);
    float u = Clamp((t - anim.keys[lo].time) / dt, 0.0f, 1.0f);
    return InterpolateSRTDecomposed(anim.keys[lo], anim.keys[lo + 1u], u);
}

static bool BuildOrUpdateIAS(OptixDeviceContext ctx, cudaStream_t stream,
                             DeviceBuffer<uint8_t>& scratchTemp, DeviceBuffer<uint8_t>& iasBuffer,
                             const DeviceBuffer<OptixInstance>& dOptixInsts, uint32_t instCount,
                             bool hasMotion, uint32_t motionNumKeys, float timeStart, float timeEnd,
                             bool doUpdate, OptixTraversableHandle* ioHandle) {
    OptixBuildInput iasInput{};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = reinterpret_cast<CUdeviceptr>(dOptixInsts.Data());
    iasInput.instanceArray.numInstances = instCount;

    OptixAccelBuildOptions iasOpts{};
    iasOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    iasOpts.operation = doUpdate ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    if (hasMotion) {
        iasOpts.motionOptions.numKeys = static_cast<unsigned short>(
            std::max<uint32_t>(2u, std::min<uint32_t>(motionNumKeys, 16u)));
        iasOpts.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        iasOpts.motionOptions.timeBegin = timeStart;
        iasOpts.motionOptions.timeEnd = timeEnd;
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
    FlatMotionBuildDesc desc{};
    desc.triMotion = triMotion;
    return BuildFlatMotion(mesh, desc, curves, spheres, stream);
}

bool OptixBackend::BuildFlatMotion(const HostTriangleMesh& mesh,
                                   const FlatMotionBuildDesc& motionDesc,
                                   const std::vector<GpuCurve>* curves,
                                   const std::vector<GpuSpherePrim>* spheres, cudaStream_t stream,
                                   const OptixExtraPrimBuildDesc* extraDesc) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    const std::vector<GpuCurve>* useCurves =
        (extraDesc != nullptr && extraDesc->curves != nullptr) ? extraDesc->curves : curves;
    const std::vector<GpuSpherePrim>* useSpheres =
        (extraDesc != nullptr && extraDesc->spheres != nullptr) ? extraDesc->spheres : spheres;
    const std::vector<GpuAnalyticPrim>* useAnalytics =
        (extraDesc != nullptr) ? extraDesc->analyticPrims : nullptr;
    static const std::vector<GpuCurveExt> kEmptyCurveExts;
    static const std::vector<GpuCurveMotion> kEmptyCurveMotion;
    static const std::vector<GpuExtraPrimTransform> kEmptyXforms;
    static const std::vector<GpuExtraPrimMotion> kEmptyMotions;
    const auto& curveExts = (extraDesc != nullptr && extraDesc->curveExts != nullptr)
                                ? *extraDesc->curveExts
                                : kEmptyCurveExts;
    const auto& curveMotion = (extraDesc != nullptr && extraDesc->curveMotion != nullptr)
                                  ? *extraDesc->curveMotion
                                  : kEmptyCurveMotion;
    const auto& extraXforms = (extraDesc != nullptr && extraDesc->transforms != nullptr)
                                  ? *extraDesc->transforms
                                  : kEmptyXforms;
    const auto& extraMotions = (extraDesc != nullptr && extraDesc->motionTransforms != nullptr)
                                   ? *extraDesc->motionTransforms
                                   : kEmptyMotions;

    const bool hasTris = !mesh.geom.empty();
    const bool hasSpheres = (useSpheres != nullptr && !useSpheres->empty());
    const bool hasCurves = (useCurves != nullptr && !useCurves->empty());
    const bool hasAnalytics = (useAnalytics != nullptr && !useAnalytics->empty());
    if (!hasTris && !hasSpheres && !hasCurves && !hasAnalytics) return true;

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t triCount = static_cast<uint32_t>(mesh.geom.size());
    const bool hasKeyVerts =
        hasTris && (motionDesc.triKeyVerts != nullptr && motionDesc.triKeyVerts->size() >= 2u &&
                    (*motionDesc.triKeyVerts)[0].size() == static_cast<size_t>(triCount) * 3u);
    const bool hasTriMotion2 = hasTris && (motionDesc.triMotion != nullptr &&
                                           motionDesc.triMotion->size() == mesh.geom.size());
    const bool hasTriNormalMotion =
        hasTris && (motionDesc.triNormalMotion != nullptr &&
                    motionDesc.triNormalMotion->size() == mesh.geom.size());
    const bool hasTriMotion = hasKeyVerts || hasTriMotion2;

    float tStart = motionDesc.timeStart;
    float tEnd = motionDesc.timeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }

    Bounds3f wb;
    OptixTraversableHandle triHandle = 0ull;
    uint32_t gasMotionKeys = 1u;
    if (hasTris) {
        std::vector<TriGeom> geomWithOrig = mesh.geom;
        std::vector<uint8_t> sbtOffsets(triCount, 0u);
        for (uint32_t i = 0; i < triCount; ++i) {
            geomWithOrig[i].origTriIdx = i;
            const TriGeom& tg = geomWithOrig[i];
            wb.Expand(tg.v0);
            wb.Expand(tg.v1);
            wb.Expand(tg.v2);
            if ((tg.flags & kTriFlagAlphaMask) != 0u) {
                sbtOffsets[i] = 1u;
            }
        }

        dTriGeom_.Upload(geomWithOrig);
        dTriShading_.Upload(mesh.shading);
        if (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty()) {
            dTriVertexExtra_.Upload(mesh.vertexExtra);
        } else {
            dTriVertexExtra_.Free();
        }
        impl_->dFlatSbtOffsets.Upload(sbtOffsets);
        if (hasTriMotion2) {
            dTriMotion_.Upload(*motionDesc.triMotion);
        }
        if (hasTriNormalMotion) {
            dTriNormalMotion_.Upload(*motionDesc.triNormalMotion);
        }

        std::vector<CUdeviceptr> vertPtrs;
        uint32_t vertexStride = 16u;
        if (hasKeyVerts) {
            const auto& keys = *motionDesc.triKeyVerts;
            const uint32_t numKeys = static_cast<uint32_t>(keys.size());
            gasMotionKeys = numKeys;
            const size_t vertsPerKey = static_cast<size_t>(triCount) * 3u;
            std::vector<Vec3f> packedVerts(static_cast<size_t>(numKeys) * vertsPerKey);
            for (uint32_t k = 0u; k < numKeys; ++k) {
                for (size_t v = 0u; v < vertsPerKey; ++v) {
                    const Vec3f& p = keys[k][v];
                    packedVerts[static_cast<size_t>(k) * vertsPerKey + v] = p;
                    wb.Expand(p);
                }
            }
            impl_->dFlatVertKeys.Upload(packedVerts);
            vertPtrs.resize(numKeys);
            for (uint32_t k = 0u; k < numKeys; ++k) {
                vertPtrs[k] = reinterpret_cast<CUdeviceptr>(impl_->dFlatVertKeys.Data() +
                                                            static_cast<size_t>(k) * vertsPerKey);
            }
            vertexStride = sizeof(Vec3f);
        } else if (hasTriMotion2) {
            gasMotionKeys = 2u;
            std::vector<TriGeom> endGeom = geomWithOrig;
            for (uint32_t i = 0; i < triCount; ++i) {
                const TriGeomMotion& tm = (*motionDesc.triMotion)[i];
                endGeom[i].v0 += tm.dv0;
                endGeom[i].v1 += tm.dv1;
                endGeom[i].v2 += tm.dv2;
                wb.Expand(endGeom[i].v0);
                wb.Expand(endGeom[i].v1);
                wb.Expand(endGeom[i].v2);
            }
            impl_->dTriGeomEnd.Upload(endGeom);
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(dTriGeom_.Data()));
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(impl_->dTriGeomEnd.Data()));
        } else {
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(dTriGeom_.Data()));
        }

        impl_->gasBuffers.resize(1);
        const bool allowUpdate = !hasTriMotion;
        if (!BuildTriangleGASKeys(impl_->context, stream, impl_->tempBuffer, vertPtrs, vertexStride,
                                  triCount, impl_->dFlatSbtOffsets.Data(), allowUpdate, tStart,
                                  tEnd, impl_->gasBuffers[0], &triHandle)) {
            ClearSceneAccel();
            return false;
        }
        impl_->flatTriGasHandle = triHandle;
        impl_->flatTriAllowUpdate = allowUpdate;
        impl_->flatHasMotion = hasTriMotion;
    }

    Bounds3f extraBounds;
    if (hasSpheres && !BuildSphereGAS(impl_->context, stream, impl_->tempBuffer, *useSpheres,
                                      impl_->sphereGasBuf, &impl_->sphereGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    if (hasCurves) {
        impl_->curveIsCustom =
            CurvesRequireCustomOptixIntersector(*useCurves, curveExts, curveMotion);
        bool curveOk =
            impl_->curveIsCustom
                ? BuildCustomCurveGAS(impl_->context, stream, impl_->tempBuffer, *useCurves,
                                      curveExts, curveMotion, extraXforms, extraMotions,
                                      impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds)
                : BuildCurveGAS(impl_->context, stream, impl_->tempBuffer, *useCurves,
                                impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds);
        if (!curveOk) {
            ClearSceneAccel();
            return false;
        }
    }
    if (hasAnalytics && !BuildAnalyticGAS(impl_->context, stream, impl_->tempBuffer, *useAnalytics,
                                          extraXforms, extraMotions, impl_->analyticGasBuf,
                                          &impl_->analyticGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    impl_->extraPrimBounds = extraBounds;
    hasHwExtraPrims_ = (impl_->sphereGasHandle != 0ull || impl_->curveGasHandle != 0ull ||
                        impl_->analyticGasHandle != 0ull);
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
            ti.sbtOffset = kSbtTriOpaque;
            ti.visibilityMask = 255u;
            ti.flags = OPTIX_INSTANCE_FLAG_NONE;
            ti.traversableHandle = triHandle;
            optixInsts.push_back(ti);
        }
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle,
                                      impl_->curveIsCustom, impl_->analyticGasHandle, optixInsts);

        impl_->dOptixInsts.Upload(optixInsts);
        impl_->iasInstanceCount = static_cast<uint32_t>(optixInsts.size());
        impl_->flatHasWrapperIas = true;
        if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                              impl_->dOptixInsts, impl_->iasInstanceCount, hasTriMotion,
                              gasMotionKeys, tStart, tEnd, false, &rootHandle)) {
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
    std::vector<TriGeom> geomWithOrig = mesh.geom;
    std::vector<uint8_t> sbtOffsets(triCount, 0u);
    Bounds3f wb;
    for (uint32_t i = 0; i < triCount; ++i) {
        geomWithOrig[i].origTriIdx = i;
        const TriGeom& tg = geomWithOrig[i];
        wb.Expand(tg.v0);
        wb.Expand(tg.v1);
        wb.Expand(tg.v2);
        if ((tg.flags & kTriFlagAlphaMask) != 0u) {
            sbtOffsets[i] = 1u;
        }
    }

    dTriGeom_.Upload(geomWithOrig);
    dTriShading_.Upload(mesh.shading);
    if (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty()) {
        dTriVertexExtra_.Upload(mesh.vertexExtra);
    }
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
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
                              impl_->dOptixInsts, impl_->iasInstanceCount, false, 1u, 0.0f, 1.0f,
                              true, &iasHandle)) {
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

bool OptixBackend::RefitFlatDevice(const TriGeom* dTriGeom, uint32_t triCount,
                                   cudaStream_t stream) {
    if (!IsReady() || isTwoLevel_ || impl_ == nullptr || impl_->flatTriGasHandle == 0ull ||
        !impl_->flatTriAllowUpdate || dTriGeom == nullptr || triCount != uniqueTriCount_ ||
        triCount == 0u) {
        return false;
    }

    dTriMotion_.Free();
    dTriNormalMotion_.Free();

    CUdeviceptr vertPtr = reinterpret_cast<CUdeviceptr>(dTriGeom);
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
                              impl_->dOptixInsts, impl_->iasInstanceCount, false, 1u, 0.0f, 1.0f,
                              true, &iasHandle)) {
            return false;
        }
        traversable_ = static_cast<uint64_t>(iasHandle);
    } else {
        traversable_ = static_cast<uint64_t>(gasHandle);
    }

    return true;
}

bool OptixBackend::BuildTwoLevel(const HostTriangleMesh& staticMesh,
                                 const std::vector<HostTriangleMesh>& blasMeshes,
                                 const std::vector<HostInstanceDesc>& instances,
                                 const std::vector<Mat4f>* instanceEndTransforms,
                                 const std::vector<GpuCurve>* curves,
                                 const std::vector<GpuSpherePrim>* spheres, cudaStream_t stream) {
    TwoLevelMotionBuildDesc desc{};
    desc.instanceEndTransforms = instanceEndTransforms;
    return BuildTwoLevelMotion(staticMesh, blasMeshes, instances, desc, curves, spheres, stream);
}

bool OptixBackend::BuildTwoLevelMotion(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc,
    const std::vector<GpuCurve>* curves, const std::vector<GpuSpherePrim>* spheres,
    cudaStream_t stream, const OptixExtraPrimBuildDesc* extraDesc) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    const std::vector<GpuCurve>* useCurves =
        (extraDesc != nullptr && extraDesc->curves != nullptr) ? extraDesc->curves : curves;
    const std::vector<GpuSpherePrim>* useSpheres =
        (extraDesc != nullptr && extraDesc->spheres != nullptr) ? extraDesc->spheres : spheres;
    const std::vector<GpuAnalyticPrim>* useAnalytics =
        (extraDesc != nullptr) ? extraDesc->analyticPrims : nullptr;
    static const std::vector<GpuCurveExt> kEmptyCurveExts;
    static const std::vector<GpuCurveMotion> kEmptyCurveMotion;
    static const std::vector<GpuExtraPrimTransform> kEmptyXforms;
    static const std::vector<GpuExtraPrimMotion> kEmptyMotions;
    const auto& curveExts = (extraDesc != nullptr && extraDesc->curveExts != nullptr)
                                ? *extraDesc->curveExts
                                : kEmptyCurveExts;
    const auto& curveMotion = (extraDesc != nullptr && extraDesc->curveMotion != nullptr)
                                  ? *extraDesc->curveMotion
                                  : kEmptyCurveMotion;
    const auto& extraXforms = (extraDesc != nullptr && extraDesc->transforms != nullptr)
                                  ? *extraDesc->transforms
                                  : kEmptyXforms;
    const auto& extraMotions = (extraDesc != nullptr && extraDesc->motionTransforms != nullptr)
                                   ? *extraDesc->motionTransforms
                                   : kEmptyMotions;

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    const bool hasStatic = !staticMesh.geom.empty();
    const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);
    const bool hasSpheres = (useSpheres != nullptr && !useSpheres->empty());
    const bool hasCurves = (useCurves != nullptr && !useCurves->empty());
    const bool hasAnalytics = (useAnalytics != nullptr && !useAnalytics->empty());
    if (totalBlasSlots == 0u && !hasSpheres && !hasCurves && !hasAnalytics) return true;

    float tStart = motionDesc.timeStart;
    float tEnd = motionDesc.timeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }

    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriCounts(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);
    std::vector<uint8_t> blasHasTriMotion(totalBlasSlots, 0u);

    std::vector<TriGeom> packedGeom;
    std::vector<TriShading> packedShading;
    std::vector<TriVertexExtra> packedVertexExtra;
    std::vector<TriGeomMotion> packedTriMotion;
    std::vector<TriNormalMotion> packedTriNormalMotion;
    std::vector<uint8_t> packedSbtOffsets;

    bool anyExtra = !staticMesh.vertexExtra.empty();
    bool anyBlasTriMotion = false;
    bool anyBlasNormalMotion = false;
    size_t totalUnique = hasStatic ? staticMesh.geom.size() : 0u;
    for (uint32_t bi = 0u; bi < userBlasCount; ++bi) {
        const auto& bm = blasMeshes[bi];
        totalUnique += bm.geom.size();
        if (!bm.vertexExtra.empty()) anyExtra = true;
        if (motionDesc.blasTriMotion != nullptr && bi < motionDesc.blasTriMotion->size() &&
            (*motionDesc.blasTriMotion)[bi].size() == bm.geom.size() && !bm.geom.empty()) {
            anyBlasTriMotion = true;
            blasHasTriMotion[bi] = 1u;
        }
        if (motionDesc.blasTriNormalMotion != nullptr &&
            bi < motionDesc.blasTriNormalMotion->size() &&
            (*motionDesc.blasTriNormalMotion)[bi].size() == bm.geom.size() && !bm.geom.empty()) {
            anyBlasNormalMotion = true;
        }
    }
    packedGeom.reserve(totalUnique);
    packedShading.reserve(totalUnique);
    if (anyExtra) packedVertexExtra.reserve(totalUnique);
    if (anyBlasTriMotion) packedTriMotion.reserve(totalUnique);
    if (anyBlasNormalMotion) packedTriNormalMotion.reserve(totalUnique);
    packedSbtOffsets.reserve(totalUnique);

    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        blasTriOffsets[bi] = static_cast<uint32_t>(packedGeom.size());
        blasTriCounts[bi] = static_cast<uint32_t>(mesh.geom.size());
        Bounds3f lb;
        for (uint32_t li = 0u; li < static_cast<uint32_t>(mesh.geom.size()); ++li) {
            TriGeom tg = mesh.geom[li];
            tg.origTriIdx = li;
            lb.Expand(tg.v0);
            lb.Expand(tg.v1);
            lb.Expand(tg.v2);
            if (blasHasTriMotion[bi] != 0u) {
                const TriGeomMotion& tm = (*motionDesc.blasTriMotion)[bi][li];
                lb.Expand(tg.v0 + tm.dv0);
                lb.Expand(tg.v1 + tm.dv1);
                lb.Expand(tg.v2 + tm.dv2);
            }
            packedSbtOffsets.push_back(((tg.flags & kTriFlagAlphaMask) != 0u) ? 1u : 0u);
            packedGeom.push_back(tg);
        }
        blasLocalBounds[bi] = lb;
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
        if (anyBlasTriMotion) {
            if (blasHasTriMotion[bi] != 0u) {
                const auto& bm = (*motionDesc.blasTriMotion)[bi];
                packedTriMotion.insert(packedTriMotion.end(), bm.begin(), bm.end());
            } else {
                packedTriMotion.insert(packedTriMotion.end(), mesh.geom.size(), TriGeomMotion{});
            }
        }
        if (anyBlasNormalMotion) {
            if (bi < userBlasCount && motionDesc.blasTriNormalMotion != nullptr &&
                bi < motionDesc.blasTriNormalMotion->size() &&
                (*motionDesc.blasTriNormalMotion)[bi].size() == mesh.geom.size()) {
                const auto& bnm = (*motionDesc.blasTriNormalMotion)[bi];
                packedTriNormalMotion.insert(packedTriNormalMotion.end(), bnm.begin(), bnm.end());
            } else {
                packedTriNormalMotion.insert(packedTriNormalMotion.end(), mesh.geom.size(),
                                             TriNormalMotion{});
            }
        }
    }

    if (packedGeom.empty() && !hasSpheres && !hasCurves && !hasAnalytics) return true;

    std::vector<OptixTraversableHandle> blasHandles(totalBlasSlots, 0ull);
    if (!packedGeom.empty()) {
        dTriGeom_.Upload(packedGeom);
        dTriShading_.Upload(packedShading);
        if (!packedVertexExtra.empty()) {
            dTriVertexExtra_.Upload(packedVertexExtra);
        } else {
            dTriVertexExtra_.Free();
        }
        if (!packedTriMotion.empty()) {
            dTriMotion_.Upload(packedTriMotion);
        }
        if (!packedTriNormalMotion.empty()) {
            dTriNormalMotion_.Upload(packedTriNormalMotion);
        }
        DeviceBuffer<uint8_t> dSbtOffsets;
        dSbtOffsets.Upload(packedSbtOffsets);

        impl_->gasBuffers.resize(totalBlasSlots);
        impl_->blasEndGeomBuffers.resize(totalBlasSlots);
        for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
            if (blasTriCounts[bi] == 0u) continue;
            uint32_t off = blasTriOffsets[bi];
            std::vector<CUdeviceptr> vertPtrs;
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(dTriGeom_.Data() + off));
            if (blasHasTriMotion[bi] != 0u) {
                std::vector<TriGeom> endGeom(blasTriCounts[bi]);
                for (uint32_t li = 0u; li < blasTriCounts[bi]; ++li) {
                    endGeom[li] = packedGeom[off + li];
                    const TriGeomMotion& tm = packedTriMotion[off + li];
                    endGeom[li].v0 += tm.dv0;
                    endGeom[li].v1 += tm.dv1;
                    endGeom[li].v2 += tm.dv2;
                }
                impl_->blasEndGeomBuffers[bi].Upload(endGeom);
                vertPtrs.push_back(
                    reinterpret_cast<CUdeviceptr>(impl_->blasEndGeomBuffers[bi].Data()));
            }
            if (!BuildTriangleGASKeys(impl_->context, stream, impl_->tempBuffer, vertPtrs, 16u,
                                      blasTriCounts[bi], dSbtOffsets.Data() + off, false, tStart,
                                      tEnd, impl_->gasBuffers[bi], &blasHandles[bi])) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    Bounds3f extraBounds;
    if (hasSpheres && !BuildSphereGAS(impl_->context, stream, impl_->tempBuffer, *useSpheres,
                                      impl_->sphereGasBuf, &impl_->sphereGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    if (hasCurves) {
        impl_->curveIsCustom =
            CurvesRequireCustomOptixIntersector(*useCurves, curveExts, curveMotion);
        bool curveOk =
            impl_->curveIsCustom
                ? BuildCustomCurveGAS(impl_->context, stream, impl_->tempBuffer, *useCurves,
                                      curveExts, curveMotion, extraXforms, extraMotions,
                                      impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds)
                : BuildCurveGAS(impl_->context, stream, impl_->tempBuffer, *useCurves,
                                impl_->curveGasBuf, &impl_->curveGasHandle, &extraBounds);
        if (!curveOk) {
            ClearSceneAccel();
            return false;
        }
    }
    if (hasAnalytics && !BuildAnalyticGAS(impl_->context, stream, impl_->tempBuffer, *useAnalytics,
                                          extraXforms, extraMotions, impl_->analyticGasBuf,
                                          &impl_->analyticGasHandle, &extraBounds)) {
        ClearSceneAccel();
        return false;
    }
    impl_->extraPrimBounds = extraBounds;
    hasHwExtraPrims_ = (impl_->sphereGasHandle != 0ull || impl_->curveGasHandle != 0ull ||
                        impl_->analyticGasHandle != 0ull);
    hasBlasTriMotion_ = anyBlasTriMotion || anyBlasNormalMotion;

    std::vector<HostInstanceDesc> allInstances = instances;
    const bool hasKeyInstMotion =
        (motionDesc.instanceKeyTransforms != nullptr &&
         motionDesc.instanceKeyTransforms->size() >= 2u && !instances.empty() &&
         (*motionDesc.instanceKeyTransforms)[0].size() == instances.size());
    const bool hasEndInstMotion =
        (!hasKeyInstMotion && motionDesc.instanceEndTransforms != nullptr &&
         motionDesc.instanceEndTransforms->size() == instances.size() && !instances.empty());
    const bool hasInstMotion = hasKeyInstMotion || hasEndInstMotion;

    if (hasStatic) {
        allInstances.push_back(HostInstanceDesc{userBlasCount, Mat4f::Identity()});
    }

    std::vector<GpuInstance> gpuInsts;
    std::vector<OptixInstance> optixInsts;
    std::vector<uint8_t> srtBuf;
    std::vector<size_t> srtByteOffsets;
    std::vector<size_t> motionInstSlots;
    uint32_t maxMotionKeys = hasBlasTriMotion_ ? 2u : 1u;
    gpuInsts.reserve(allInstances.size());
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
        uint32_t instFlags =
            (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        if (desc.materialOverride != kNoMaterialOverride) instFlags |= kInstFlagHasMatOverride;
        if (desc.forceAlphaTest) instFlags |= kInstFlagForceAlphaTest;
        if (desc.visibilityMask != kVisAll) instFlags |= PackInstanceVisMask(desc.visibilityMask);
        gi.flags = instFlags;
        gi.instanceId = static_cast<uint32_t>(ii);
        gpuInsts.push_back(gi);

        const Bounds3f& lb = blasLocalBounds[desc.blasIdx];

        OptixInstance oi{};
        oi.instanceId = instId;
        oi.sbtOffset = desc.forceAlphaTest ? kSbtTriAlpha : kSbtTriOpaque;
        oi.visibilityMask = desc.visibilityMask;
        oi.flags =
            desc.forceAlphaTest ? OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT : OPTIX_INSTANCE_FLAG_NONE;

        AnimatedTransform anim;
        if (hasKeyInstMotion && ii < instances.size()) {
            const auto& keyList = *motionDesc.instanceKeyTransforms;
            std::vector<Mat4f> mats(keyList.size());
            for (size_t k = 0; k < keyList.size(); ++k) {
                mats[k] = (ii < keyList[k].size()) ? keyList[k][ii] : desc.objToWorld;
            }
            anim = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
        } else if (hasEndInstMotion && ii < instances.size()) {
            std::vector<Mat4f> mats = {desc.objToWorld, (*motionDesc.instanceEndTransforms)[ii]};
            anim = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
        }

        if (hasInstMotion && anim.HasMotion()) {
            wb.Expand(anim.MotionBounds(lb, tStart, tEnd));

            // Subdivide along exact SLERP whenever any adjacent key rotates > 6 deg
            // so OptiX NLERP matches CWBVH8 SLERP to < 1e-5 across full 180 deg arcs.
            float maxAdjAngleRad = 0.0f;
            for (size_t k = 0; k + 1u < anim.keys.size(); ++k) {
                Quaternion q0{anim.keys[k].qx, anim.keys[k].qy, anim.keys[k].qz, anim.keys[k].qw};
                Quaternion q1{anim.keys[k + 1u].qx, anim.keys[k + 1u].qy, anim.keys[k + 1u].qz,
                              anim.keys[k + 1u].qw};
                maxAdjAngleRad = std::max(maxAdjAngleRad, Quaternion::AngleBetween(q0, q1));
            }
            uint32_t subdiv = std::max<uint32_t>(
                1u, static_cast<uint32_t>(std::ceil(maxAdjAngleRad / Radians(6.0f))));
            subdiv = std::min<uint32_t>(subdiv, 32u);
            uint32_t numSrtKeys =
                static_cast<uint32_t>((anim.keys.size() - 1u) * static_cast<size_t>(subdiv) + 1u);
            numSrtKeys = std::max<uint32_t>(2u, numSrtKeys);
            maxMotionKeys = std::max(maxMotionKeys, numSrtKeys);

            std::vector<OptixSRTData> srtKeys(numSrtKeys);
            Quaternion prevQ = Quaternion::Identity();
            for (uint32_t k = 0u; k < numSrtKeys; ++k) {
                float u = static_cast<float>(k) / static_cast<float>(numSrtKeys - 1u);
                float tk = tStart + u * (tEnd - tStart);
                GpuDecomposedTransform d = EvaluateAnimDecomposedAtTime(anim, tk);
                Quaternion curQ{d.qx, d.qy, d.qz, d.qw};
                if (k > 0u && Quaternion::Dot(prevQ, curQ) < 0.0f) {
                    curQ = {-curQ.x, -curQ.y, -curQ.z, -curQ.w};
                }
                prevQ = curQ;
                OptixSRTData srt{};
                srt.sx = d.sx;
                srt.a = d.a;
                srt.b = d.b;
                srt.pvx = 0.0f;
                srt.sy = d.sy;
                srt.c = d.c;
                srt.pvy = 0.0f;
                srt.sz = d.sz;
                srt.pvz = 0.0f;
                srt.qx = curQ.x;
                srt.qy = curQ.y;
                srt.qz = curQ.z;
                srt.qw = curQ.w;
                srt.tx = d.tx;
                srt.ty = d.ty;
                srt.tz = d.tz;
                srtKeys[k] = srt;
            }

            size_t recBytes = sizeof(OptixSRTMotionTransform) +
                              static_cast<size_t>(numSrtKeys - 2u) * sizeof(OptixSRTData);
            constexpr size_t kAlign = OPTIX_TRANSFORM_BYTE_ALIGNMENT;
            size_t alignedBytes = (recBytes + kAlign - 1u) & ~(kAlign - 1u);
            size_t byteOff = srtBuf.size();
            srtBuf.resize(byteOff + alignedBytes, 0u);

            auto* hdr = reinterpret_cast<OptixSRTMotionTransform*>(srtBuf.data() + byteOff);
            hdr->child = blasHandles[desc.blasIdx];
            hdr->motionOptions.numKeys = static_cast<unsigned short>(numSrtKeys);
            hdr->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
            hdr->motionOptions.timeBegin = tStart;
            hdr->motionOptions.timeEnd = tEnd;
            std::memcpy(hdr->srtData, srtKeys.data(), numSrtKeys * sizeof(OptixSRTData));

            SetIdentityOptixTransform(oi.transform);
            oi.traversableHandle = 0ull;
            motionInstSlots.push_back(optixInsts.size());
            srtByteOffsets.push_back(byteOff);
        } else {
            for (int mask = 0; mask < 8; ++mask) {
                Point3f c((mask & 1) ? lb.pMax.x : lb.pMin.x, (mask & 2) ? lb.pMax.y : lb.pMin.y,
                          (mask & 4) ? lb.pMax.z : lb.pMin.z);
                wb.Expand(desc.objToWorld.TransformPoint(c));
            }
            std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
            oi.traversableHandle = blasHandles[desc.blasIdx];
        }

        optixInsts.push_back(oi);
        effectiveTris += blasTriCounts[desc.blasIdx];
    }

    if (!srtByteOffsets.empty()) {
        impl_->dSrtMotionBuf.Upload(srtBuf);
        const auto baseAddr = reinterpret_cast<uintptr_t>(impl_->dSrtMotionBuf.Data());
        for (size_t k = 0; k < srtByteOffsets.size(); ++k) {
            CUdeviceptr ptr = static_cast<CUdeviceptr>(baseAddr + srtByteOffsets[k]);
            if (!OPTIX_OK(optixConvertPointerToTraversableHandle(
                    impl_->context, ptr, OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM,
                    &optixInsts[motionInstSlots[k]].traversableHandle))) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    if (hasHwExtraPrims_) {
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle,
                                      impl_->curveIsCustom, impl_->analyticGasHandle, optixInsts);
        wb.Expand(extraBounds);
    }

    if (optixInsts.empty()) {
        ClearSceneAccel();
        return true;
    }

    dInstances_.Upload(gpuInsts);
    impl_->dOptixInsts.Upload(optixInsts);

    impl_->blasHandles = blasHandles;
    impl_->blasLocalBounds = blasLocalBounds;
    impl_->blasTriOffsets = blasTriOffsets;
    impl_->blasTriCounts = blasTriCounts;
    impl_->hasStaticMesh = hasStatic;
    impl_->userBlasCount = userBlasCount;
    impl_->hasMotionInstances = !srtByteOffsets.empty();
    impl_->iasInstanceCount = static_cast<uint32_t>(optixInsts.size());

    const bool iasHasMotion = impl_->hasMotionInstances || hasBlasTriMotion_;
    OptixTraversableHandle iasHandle = 0ull;
    if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                          impl_->dOptixInsts, impl_->iasInstanceCount, iasHasMotion, maxMotionKeys,
                          tStart, tEnd, false, &iasHandle)) {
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
    if (!IsReady() || !isTwoLevel_ || impl_ == nullptr || impl_->blasHandles.empty() ||
        hasBlasTriMotion_) {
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
    for (size_t ii = 0; ii < allInstances.size(); ++ii) {
        const HostInstanceDesc& desc = allInstances[ii];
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
        uint32_t instFlags =
            (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        if (desc.materialOverride != kNoMaterialOverride) instFlags |= kInstFlagHasMatOverride;
        if (desc.forceAlphaTest) instFlags |= kInstFlagForceAlphaTest;
        if (desc.visibilityMask != kVisAll) instFlags |= PackInstanceVisMask(desc.visibilityMask);
        gi.flags = instFlags;
        gi.instanceId = static_cast<uint32_t>(ii);
        gpuInsts.push_back(gi);

        OptixInstance oi{};
        std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
        oi.instanceId = instId;
        oi.sbtOffset = desc.forceAlphaTest ? kSbtTriAlpha : kSbtTriOpaque;
        oi.visibilityMask = desc.visibilityMask;
        oi.flags =
            desc.forceAlphaTest ? OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT : OPTIX_INSTANCE_FLAG_NONE;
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
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle,
                                      impl_->curveIsCustom, impl_->analyticGasHandle, optixInsts);
        wb.Expand(impl_->extraPrimBounds);
    }
    if (optixInsts.empty()) {
        return false;
    }

    const uint32_t newIasCount = static_cast<uint32_t>(optixInsts.size());
    const bool canUpdateInPlace = (newIasCount == impl_->iasInstanceCount) &&
                                  !impl_->hasMotionInstances && !hasBlasTriMotion_;

    dInstances_.Upload(gpuInsts);
    impl_->dSrtMotionBuf.Free();
    impl_->hasMotionInstances = false;
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
    impl_->dOptixInsts.Upload(optixInsts);

    OptixTraversableHandle iasHandle =
        canUpdateInPlace ? static_cast<OptixTraversableHandle>(traversable_) : 0ull;
    if (!BuildOrUpdateIAS(impl_->context, stream, impl_->tempBuffer, impl_->iasBuffer,
                          impl_->dOptixInsts, newIasCount, false, 1u, 0.0f, 1.0f, canUpdateInPlace,
                          &iasHandle)) {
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
