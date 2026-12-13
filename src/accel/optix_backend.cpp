#include "accel/optix_backend.hpp"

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
#include <array>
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
    kPgRaygenPhoton = 23u,
    kOptixPgCount = 24u,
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

class OptixSbtBuffer {
public:
    OptixSbtBuffer() = default;
    ~OptixSbtBuffer() noexcept { Reset(); }
    OptixSbtBuffer(const OptixSbtBuffer&) = delete;
    OptixSbtBuffer& operator=(const OptixSbtBuffer&) = delete;

    void Upload(const void* src, size_t bytes) {
        Reset();
        if (bytes == 0u) return;
        CUDA_CHECK(cudaMalloc(&ptr_, bytes));
        CUDA_CHECK(cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice));
    }

    void Reset() noexcept {
        if (ptr_ != nullptr) {
            cudaError_t err = cudaFree(ptr_); // gpu-lint: allow-unchecked-cuda (no-exit dtor)
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "[OptiX] SBT cudaFree warning: %s\n", cudaGetErrorString(err));
            }
            ptr_ = nullptr;
        }
    }

    CUdeviceptr DevicePtr() const noexcept { return reinterpret_cast<CUdeviceptr>(ptr_); }

private:
    void* ptr_ = nullptr;
};

class ScopedCudaEvent {
public:
    ScopedCudaEvent() = default;
    ~ScopedCudaEvent() noexcept { Destroy(); }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

    void Create(unsigned int flags = cudaEventDisableTiming) {
        Destroy();
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
        recorded_ = false;
    }

    void Destroy() noexcept {
        if (event_ != nullptr) {
            cudaError_t err =
                cudaEventDestroy(event_); // gpu-lint: allow-unchecked-cuda (no-exit dtor)
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "[OptiX] cudaEventDestroy warning: %s\n",
                             cudaGetErrorString(err));
            }
            event_ = nullptr;
        }
        recorded_ = false;
    }

    void SynchronizeIfRecorded() const {
        if (recorded_ && event_ != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(event_));
        }
    }

    void Record(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(event_, stream));
        recorded_ = true;
    }

private:
    cudaEvent_t event_ = nullptr;
    bool recorded_ = false;
};

template <typename T> class ScopedPinnedBuffer {
public:
    ScopedPinnedBuffer() = default;
    ~ScopedPinnedBuffer() noexcept { Free(); }
    ScopedPinnedBuffer(const ScopedPinnedBuffer&) = delete;
    ScopedPinnedBuffer& operator=(const ScopedPinnedBuffer&) = delete;

    void AllocateZeroed(size_t count) {
        Free();
        if (count == 0u) return;
        CUDA_CHECK(cudaHostAlloc(&ptr_, count * sizeof(T), cudaHostAllocDefault));
        std::memset(ptr_, 0, count * sizeof(T));
    }

    void Free() noexcept {
        if (ptr_ != nullptr) {
            cudaError_t err = cudaFreeHost(ptr_); // gpu-lint: allow-unchecked-cuda (no-exit dtor)
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "[OptiX] cudaFreeHost warning: %s\n", cudaGetErrorString(err));
            }
            ptr_ = nullptr;
        }
    }

    T* Data() noexcept { return ptr_; }

private:
    T* ptr_ = nullptr;
};

struct SharedOptixPipeline {
    CUcontext cudaCtx = nullptr;
    SharedOptixContext context;
    OptixModule module = nullptr;
    OptixModule curveIsModule = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixProgramGroup pgs[kOptixPgCount]{};
    OptixSbtBuffer dRaygenClosestSbt;
    OptixSbtBuffer dRaygenShadowSbt;
    OptixSbtBuffer dRaygenSssSbt;
    OptixSbtBuffer dRaygenPhotonSbt;
    OptixSbtBuffer dMissSbt;
    OptixSbtBuffer dHitgroupSbt;
    OptixShaderBindingTable sbtClosest{};
    OptixShaderBindingTable sbtShadow{};
    OptixShaderBindingTable sbtSss{};
    OptixShaderBindingTable sbtPhoton{};
    bool valid = false;

    SharedOptixPipeline() = default;
    ~SharedOptixPipeline() noexcept { Destroy(); }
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
        dRaygenClosestSbt.Reset();
        dRaygenShadowSbt.Reset();
        dRaygenSssSbt.Reset();
        dRaygenPhotonSbt.Reset();
        dMissSbt.Reset();
        dHitgroupSbt.Reset();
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
        context.reset();
        if (pushed) {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
        cudaCtx = nullptr;
        sbtClosest = {};
        sbtShadow = {};
        sbtSss = {};
        sbtPhoton = {};
        valid = false;
    }
};

static std::mutex gSharedOptixCtxMtx;
static std::weak_ptr<OptixDeviceContext_t> gSharedOptixCtx;
static CUcontext gSharedOptixCudaCtx = nullptr;
static std::shared_ptr<SharedOptixPipeline> gSharedPipeline;

SharedOptixContext AcquireSharedOptixContextLocked(CUcontext cuCtx) {
    if (gSharedOptixCudaCtx == cuCtx) {
        if (SharedOptixContext existing = gSharedOptixCtx.lock()) {
            return existing;
        }
    }
    gSharedPipeline.reset();
    gSharedOptixCtx.reset();
    gSharedOptixCudaCtx = nullptr;

    OptixDeviceContext rawCtx = nullptr;
    OptixDeviceContextOptions ctxOpts{};
    ctxOpts.logCallbackFunction = &OptixLogCallback;
    ctxOpts.logCallbackLevel = 2;
    if (!OPTIX_OK(optixDeviceContextCreate(cuCtx, &ctxOpts, &rawCtx))) {
        return {};
    }
    SharedOptixContext created(rawCtx, [cuCtx](OptixDeviceContext ctx) noexcept {
        if (ctx == nullptr) return;
        bool pushed = false;
        CUcontext curCtx = nullptr;
        if (cuCtx != nullptr && cuCtxGetCurrent(&curCtx) == CUDA_SUCCESS && curCtx != cuCtx) {
            if (cuCtxPushCurrent(cuCtx) == CUDA_SUCCESS) {
                pushed = true;
            }
        }
        optixDeviceContextDestroy(ctx);
        if (pushed) {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    });
    gSharedOptixCtx = created;
    gSharedOptixCudaCtx = cuCtx;
    return created;
}

std::shared_ptr<SharedOptixPipeline> EnsureSharedOptixPipelineLocked(const SharedOptixContext& ctx,
                                                                     CUcontext cuCtx) {
    if (gSharedPipeline && gSharedPipeline->valid && gSharedPipeline->context == ctx &&
        gSharedPipeline->cudaCtx == cuCtx) {
        return gSharedPipeline;
    }
    auto next = std::make_shared<SharedOptixPipeline>();
    next->cudaCtx = cuCtx;
    next->context = ctx;
    OptixDeviceContext rawCtx = ctx.get();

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
    if (!OPTIX_OK(optixModuleCreate(rawCtx, &modOpts, &pipeCompileOpts,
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
    if (!OPTIX_OK(optixBuiltinISModuleGet(rawCtx, &modOpts, &pipeCompileOpts, &curveIsOpts,
                                          &next->curveIsModule))) {
        return nullptr;
    }

    OptixProgramGroupOptions pgOpts{};
    auto makePg = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* outPg) -> bool {
        size_t sz = sizeof(logBuf);
        if (!OPTIX_OK(optixProgramGroupCreate(rawCtx, &desc, 1, &pgOpts, logBuf, &sz, outPg))) {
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

    descs[kPgRaygenPhoton].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[kPgRaygenPhoton].raygen.module = mod;
    descs[kPgRaygenPhoton].raygen.entryFunctionName = "__raygen__photon";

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
    if (!OPTIX_OK(optixPipelineCreate(rawCtx, &pipeCompileOpts, &linkOpts, next->pgs, kOptixPgCount,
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

    next->dRaygenClosestSbt.Upload(&recs[kPgRaygenClosest], sizeof(EmptyRecord));
    next->dRaygenShadowSbt.Upload(&recs[kPgRaygenShadow], sizeof(EmptyRecord));
    next->dRaygenSssSbt.Upload(&recs[kPgRaygenSss], sizeof(EmptyRecord));
    next->dRaygenPhotonSbt.Upload(&recs[kPgRaygenPhoton], sizeof(EmptyRecord));
    next->dMissSbt.Upload(&recs[kPgMissClosest], kOptixMissCount * sizeof(EmptyRecord));
    next->dHitgroupSbt.Upload(hitgroupRecs, kSbtHitgroupCount * sizeof(EmptyRecord));

    next->sbtClosest.raygenRecord = next->dRaygenClosestSbt.DevicePtr();
    next->sbtClosest.missRecordBase = next->dMissSbt.DevicePtr();
    next->sbtClosest.missRecordStrideInBytes = sizeof(EmptyRecord);
    next->sbtClosest.missRecordCount = kOptixMissCount;
    next->sbtClosest.hitgroupRecordBase = next->dHitgroupSbt.DevicePtr();
    next->sbtClosest.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    next->sbtClosest.hitgroupRecordCount = kSbtHitgroupCount;

    next->sbtShadow = next->sbtClosest;
    next->sbtShadow.raygenRecord = next->dRaygenShadowSbt.DevicePtr();

    next->sbtSss = next->sbtClosest;
    next->sbtSss.raygenRecord = next->dRaygenSssSbt.DevicePtr();

    next->sbtPhoton = next->sbtClosest;
    next->sbtPhoton.raygenRecord = next->dRaygenPhotonSbt.DevicePtr();

    next->valid = true;
    gSharedPipeline = next;
    return gSharedPipeline;
}

} // namespace

SharedOptixContext OptixBackend::AcquireSharedOptixContext() {
    CUDA_CHECK(cudaFree(nullptr));
    if (!IsAvailable()) return {};
    CUcontext cuCtx = nullptr;
    if (cuCtxGetCurrent(&cuCtx) != CUDA_SUCCESS || cuCtx == nullptr) {
        return {};
    }
    std::lock_guard<std::mutex> lock(gSharedOptixCtxMtx);
    return AcquireSharedOptixContextLocked(cuCtx);
}

struct OptixBackend::Impl {
    SharedOptixContext context;
    std::shared_ptr<SharedOptixPipeline> sharedPipeline;
    OptixPipeline pipeline = nullptr;

    OptixShaderBindingTable sbtClosest{};
    OptixShaderBindingTable sbtShadow{};
    OptixShaderBindingTable sbtSss{};
    OptixShaderBindingTable sbtPhoton{};

    DeviceBuffer<OptixLaunchParams> dParamsRing;
    ScopedPinnedBuffer<OptixLaunchParams> hParamsRing;
    std::array<ScopedCudaEvent, kParamRingSize> ringEvents;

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

SharedOptixContext OptixBackend::SharedContext() const {
    return (impl_ != nullptr) ? impl_->context : SharedOptixContext{};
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
    geomStore_.Clear();
}

void OptixBackend::Shutdown() {
    ClearSceneAccel();
    delete impl_;
    impl_ = nullptr;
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

    SharedOptixContext sharedCtx;
    std::shared_ptr<SharedOptixPipeline> pinnedPipeline;
    {
        std::lock_guard<std::mutex> lock(gSharedOptixCtxMtx);
        sharedCtx = AcquireSharedOptixContextLocked(cuCtx);
        if (!sharedCtx) {
            std::fprintf(stderr, "[OptiX] Failed to acquire shared OptiX device context.\n");
            return false;
        }
        pinnedPipeline = EnsureSharedOptixPipelineLocked(sharedCtx, cuCtx);
        if (!pinnedPipeline) {
            return false;
        }
    }

    impl_ = new Impl();
    impl_->context = std::move(sharedCtx);
    impl_->sharedPipeline = std::move(pinnedPipeline);
    impl_->pipeline = impl_->sharedPipeline->pipeline;
    impl_->sbtClosest = impl_->sharedPipeline->sbtClosest;
    impl_->sbtShadow = impl_->sharedPipeline->sbtShadow;
    impl_->sbtSss = impl_->sharedPipeline->sbtSss;
    impl_->sbtPhoton = impl_->sharedPipeline->sbtPhoton;

    impl_->dParamsRing.Resize(kParamRingSize);
    impl_->hParamsRing.AllocateZeroed(kParamRingSize);
    for (ScopedCudaEvent& ev : impl_->ringEvents) {
        ev.Create(cudaEventDisableTiming);
    }

    initialized_ = true;
    return true;
}

static OptixBuildInput MakeTriangleBuildInput(const CUdeviceptr* vertPtrs, uint32_t vertexStride,
                                              uint32_t triCount, const uint8_t* dSbtOffsets,
                                              const uint32_t triInputFlags[2]) {
    OptixBuildInput triInput{};
    triInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    triInput.triangleArray.vertexBuffers = vertPtrs;
    triInput.triangleArray.numVertices = triCount * 3u;
    triInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triInput.triangleArray.vertexStrideInBytes = vertexStride;
    triInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
    triInput.triangleArray.flags = triInputFlags;
    triInput.triangleArray.numSbtRecords = 2u;
    triInput.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(dSbtOffsets);
    triInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint8_t);
    triInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint8_t);
    return triInput;
}

static bool BuildOptixGas(OptixDeviceContext ctx, cudaStream_t stream,
                          DeviceBuffer<uint8_t>& scratchTemp, const OptixBuildInput& buildInput,
                          const OptixAccelBuildOptions& accelOpts, bool doCompact,
                          DeviceBuffer<uint8_t>& outGasBuf, OptixTraversableHandle* outHandle) {
    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(ctx, &accelOpts, &buildInput, 1u, &sizes))) {
        return false;
    }
    if (scratchTemp.Size() < sizes.tempSizeInBytes) {
        scratchTemp.Resize(sizes.tempSizeInBytes);
    }

    if (!doCompact) {
        outGasBuf.Resize(sizes.outputSizeInBytes);
        OptixTraversableHandle handle = 0ull;
        if (!OPTIX_OK(optixAccelBuild(ctx, stream, &accelOpts, &buildInput, 1u,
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

static bool BuildCompactedGASFromInput(OptixDeviceContext ctx, cudaStream_t stream,
                                       DeviceBuffer<uint8_t>& scratchTemp,
                                       const OptixBuildInput& buildInput,
                                       DeviceBuffer<uint8_t>& outGasBuf,
                                       OptixTraversableHandle* outHandle) {
    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accelOpts.operation = OPTIX_BUILD_OPERATION_BUILD;
    return BuildOptixGas(ctx, stream, scratchTemp, buildInput, accelOpts, true, outGasBuf,
                         outHandle);
}

static bool BuildCustomAabbGas(OptixDeviceContext ctx, cudaStream_t stream,
                               DeviceBuffer<uint8_t>& scratchTemp,
                               const std::vector<OptixAabb>& aabbs,
                               DeviceBuffer<uint8_t>& outGasBuf,
                               OptixTraversableHandle* outHandle) {
    DeviceBuffer<OptixAabb> dAabbs;
    dAabbs.Upload(aabbs);
    CUdeviceptr aabbPtr = reinterpret_cast<CUdeviceptr>(dAabbs.Data());
    const uint32_t flag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = &aabbPtr;
    input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(aabbs.size());
    input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    input.customPrimitiveArray.flags = &flag;
    input.customPrimitiveArray.numSbtRecords = 1u;

    return BuildCompactedGASFromInput(ctx, stream, scratchTemp, input, outGasBuf, outHandle);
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
    const OptixBuildInput triInput =
        MakeTriangleBuildInput(vertPtrs.data(), vertexStride, triCount, dSbtOffsets, triInputFlags);

    const bool hasMotion = (vertPtrs.size() >= 2u);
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

    return BuildOptixGas(ctx, stream, scratchTemp, triInput, accelOpts, !allowUpdate, outGasBuf,
                         outHandle);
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

    return BuildCustomAabbGas(ctx, stream, scratchTemp, aabbs, outGasBuf, outHandle);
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

    return BuildCustomAabbGas(ctx, stream, scratchTemp, aabbs, outGasBuf, outHandle);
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

    return BuildCustomAabbGas(ctx, stream, scratchTemp, aabbs, outGasBuf, outHandle);
}

static bool HasExtraPrims(const ExtraPrimBuildDesc& extraDesc) {
    return (extraDesc.spheres != nullptr && !extraDesc.spheres->empty()) ||
           (extraDesc.curves != nullptr && !extraDesc.curves->empty()) ||
           (extraDesc.analyticPrims != nullptr && !extraDesc.analyticPrims->empty());
}

static bool
BuildExtraPrimGases(OptixDeviceContext ctx, cudaStream_t stream,
                    const ExtraPrimBuildDesc& extraDesc, DeviceBuffer<uint8_t>& scratchTemp,
                    DeviceBuffer<uint8_t>& sphereGasBuf, OptixTraversableHandle* sphereGasHandle,
                    DeviceBuffer<uint8_t>& curveGasBuf, OptixTraversableHandle* curveGasHandle,
                    bool* curveIsCustom, DeviceBuffer<uint8_t>& analyticGasBuf,
                    OptixTraversableHandle* analyticGasHandle, Bounds3f* extraBounds,
                    bool* outHasHwExtraPrims) {
    static const std::vector<GpuCurveExt> kEmptyCurveExts;
    static const std::vector<GpuCurveMotion> kEmptyCurveMotion;
    static const std::vector<GpuExtraPrimTransform> kEmptyXforms;
    static const std::vector<GpuExtraPrimMotion> kEmptyMotions;
    const auto& curveExts =
        (extraDesc.curveExts != nullptr) ? *extraDesc.curveExts : kEmptyCurveExts;
    const auto& curveMotion =
        (extraDesc.curveMotion != nullptr) ? *extraDesc.curveMotion : kEmptyCurveMotion;
    const auto& extraXforms =
        (extraDesc.transforms != nullptr) ? *extraDesc.transforms : kEmptyXforms;
    const auto& extraMotions =
        (extraDesc.motionTransforms != nullptr) ? *extraDesc.motionTransforms : kEmptyMotions;

    *extraBounds = Bounds3f();
    if (extraDesc.spheres != nullptr && !extraDesc.spheres->empty() &&
        !BuildSphereGAS(ctx, stream, scratchTemp, *extraDesc.spheres, sphereGasBuf, sphereGasHandle,
                        extraBounds)) {
        return false;
    }
    if (extraDesc.curves != nullptr && !extraDesc.curves->empty()) {
        *curveIsCustom =
            CurvesRequireCustomOptixIntersector(*extraDesc.curves, curveExts, curveMotion);
        bool curveOk = *curveIsCustom
                           ? BuildCustomCurveGAS(ctx, stream, scratchTemp, *extraDesc.curves,
                                                 curveExts, curveMotion, extraXforms, extraMotions,
                                                 curveGasBuf, curveGasHandle, extraBounds)
                           : BuildCurveGAS(ctx, stream, scratchTemp, *extraDesc.curves, curveGasBuf,
                                           curveGasHandle, extraBounds);
        if (!curveOk) {
            return false;
        }
    }
    if (extraDesc.analyticPrims != nullptr && !extraDesc.analyticPrims->empty() &&
        !BuildAnalyticGAS(ctx, stream, scratchTemp, *extraDesc.analyticPrims, extraXforms,
                          extraMotions, analyticGasBuf, analyticGasHandle, extraBounds)) {
        return false;
    }
    *outHasHwExtraPrims =
        (*sphereGasHandle != 0ull || *curveGasHandle != 0ull || *analyticGasHandle != 0ull);
    return true;
}

static void SetIdentityOptixTransform(float dst[12]) {
    Affine3x4::Identity().CopyTo(dst);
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

bool OptixBackend::Build(const AccelBuildDesc& desc) {
    return desc.IsTwoLevel() ? BuildTwoLevel(desc) : BuildFlat(desc);
}

bool OptixBackend::BuildFlat(const AccelBuildDesc& desc) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    static const HostTriangleMesh kEmptyMesh{};
    const HostTriangleMesh& mesh = (desc.staticMesh != nullptr) ? *desc.staticMesh : kEmptyMesh;
    const FlatMotionBuildDesc& motionDesc = desc.flatMotion;
    const ExtraPrimBuildDesc& extraDesc = desc.extraPrims;
    cudaStream_t stream = desc.stream;

    const bool hasTris = !mesh.geom.empty();
    if (!hasTris && !HasExtraPrims(extraDesc)) return true;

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

    float tStart = 0.0f;
    float tEnd = 1.0f;
    NormalizeMotionTimeRange(motionDesc.timeStart, motionDesc.timeEnd, &tStart, &tEnd);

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

        geomStore_.UploadTriangles(geomWithOrig, mesh.shading, mesh.vertexExtra);
        impl_->dFlatSbtOffsets.Upload(sbtOffsets);
        static const std::vector<TriGeomMotion> kEmptyTriMotion;
        static const std::vector<TriNormalMotion> kEmptyNormalMotion;
        geomStore_.UploadMotion(hasTriMotion2 ? *motionDesc.triMotion : kEmptyTriMotion,
                                hasTriNormalMotion ? *motionDesc.triNormalMotion
                                                   : kEmptyNormalMotion);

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
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(geomStore_.TriGeomData()));
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(impl_->dTriGeomEnd.Data()));
        } else {
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(geomStore_.TriGeomData()));
        }

        impl_->gasBuffers.resize(1);
        const bool allowUpdate = !hasTriMotion;
        if (!BuildTriangleGASKeys(impl_->context.get(), stream, impl_->tempBuffer, vertPtrs,
                                  vertexStride, triCount, impl_->dFlatSbtOffsets.Data(),
                                  allowUpdate, tStart, tEnd, impl_->gasBuffers[0], &triHandle)) {
            ClearSceneAccel();
            return false;
        }
        impl_->flatTriGasHandle = triHandle;
        impl_->flatTriAllowUpdate = allowUpdate;
        impl_->flatHasMotion = hasTriMotion;
    }

    if (!BuildExtraPrimGases(impl_->context.get(), stream, extraDesc, impl_->tempBuffer,
                             impl_->sphereGasBuf, &impl_->sphereGasHandle, impl_->curveGasBuf,
                             &impl_->curveGasHandle, &impl_->curveIsCustom, impl_->analyticGasBuf,
                             &impl_->analyticGasHandle, &impl_->extraPrimBounds,
                             &hasHwExtraPrims_)) {
        ClearSceneAccel();
        return false;
    }
    if (hasHwExtraPrims_) {
        wb.Expand(impl_->extraPrimBounds);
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
        if (!BuildOrUpdateIAS(impl_->context.get(), stream, impl_->tempBuffer, impl_->iasBuffer,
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

    geomStore_.UploadTriangles(geomWithOrig, mesh.shading, mesh.vertexExtra);
    impl_->dFlatSbtOffsets.Upload(sbtOffsets);

    if (!RefitFlatDevice(geomStore_.TriGeomData(), triCount, stream)) {
        return false;
    }
    if (impl_->flatHasWrapperIas) {
        wb.Expand(impl_->extraPrimBounds);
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

    geomStore_.ClearMotion();

    CUdeviceptr vertPtr = reinterpret_cast<CUdeviceptr>(dTriGeom);
    const uint32_t triInputFlags[2] = {
        OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
        OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL,
    };
    const OptixBuildInput triInput = MakeTriangleBuildInput(
        &vertPtr, 16u, triCount, impl_->dFlatSbtOffsets.Data(), triInputFlags);

    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    accelOpts.operation = OPTIX_BUILD_OPERATION_UPDATE;

    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(impl_->context.get(), &accelOpts, &triInput, 1u,
                                               &sizes))) {
        return false;
    }
    if (impl_->tempBuffer.Size() < sizes.tempUpdateSizeInBytes) {
        impl_->tempBuffer.Resize(sizes.tempUpdateSizeInBytes);
    }

    OptixTraversableHandle gasHandle = impl_->flatTriGasHandle;
    if (!OPTIX_OK(optixAccelBuild(impl_->context.get(), stream, &accelOpts, &triInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(impl_->tempBuffer.Data()),
                                  impl_->tempBuffer.Size(),
                                  reinterpret_cast<CUdeviceptr>(impl_->gasBuffers[0].Data()),
                                  impl_->gasBuffers[0].Size(), &gasHandle, nullptr, 0u))) {
        return false;
    }
    impl_->flatTriGasHandle = gasHandle;

    if (impl_->flatHasWrapperIas) {
        OptixTraversableHandle iasHandle = static_cast<OptixTraversableHandle>(traversable_);
        if (!BuildOrUpdateIAS(impl_->context.get(), stream, impl_->tempBuffer, impl_->iasBuffer,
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

bool OptixBackend::BuildTwoLevel(const AccelBuildDesc& desc) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    if (desc.blasMeshes == nullptr || desc.instances == nullptr) return false;
    static const HostTriangleMesh kEmptyMesh{};
    const HostTriangleMesh& staticMesh =
        (desc.staticMesh != nullptr) ? *desc.staticMesh : kEmptyMesh;
    const std::vector<HostTriangleMesh>& blasMeshes = *desc.blasMeshes;
    const std::vector<HostInstanceDesc>& instances = *desc.instances;
    const TwoLevelMotionBuildDesc& motionDesc = desc.twoLevelMotion;
    const ExtraPrimBuildDesc& extraDesc = desc.extraPrims;
    cudaStream_t stream = desc.stream;

    const bool hasExtra = HasExtraPrims(extraDesc);
    auto t0 = std::chrono::high_resolution_clock::now();
    PackedTwoLevelMesh packed = PackTwoLevelMeshes(staticMesh, blasMeshes, &motionDesc);
    const uint32_t userBlasCount = packed.userBlasCount;
    const bool hasStatic = packed.hasStaticMesh;
    const uint32_t totalBlasSlots = packed.totalBlasSlots;
    if (totalBlasSlots == 0u && !hasExtra) return true;

    float tStart = 0.0f;
    float tEnd = 1.0f;
    NormalizeMotionTimeRange(motionDesc.timeStart, motionDesc.timeEnd, &tStart, &tEnd);

    if (packed.triGeom.empty() && !hasExtra) return true;

    std::vector<OptixTraversableHandle> blasHandles(totalBlasSlots, 0ull);
    if (!packed.triGeom.empty()) {
        geomStore_.UploadTriangles(packed.triGeom, packed.triShading, packed.triVertexExtra);
        geomStore_.UploadMotion(packed.triMotion, packed.triNormalMotion);
        DeviceBuffer<uint8_t> dSbtOffsets;
        dSbtOffsets.Upload(packed.sbtOffsets);

        impl_->gasBuffers.resize(totalBlasSlots);
        impl_->blasEndGeomBuffers.resize(totalBlasSlots);
        for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
            if (packed.blasTriCounts[bi] == 0u) continue;
            uint32_t off = packed.blasTriOffsets[bi];
            std::vector<CUdeviceptr> vertPtrs;
            vertPtrs.push_back(reinterpret_cast<CUdeviceptr>(geomStore_.TriGeomData() + off));
            if (packed.blasHasTriMotion[bi] != 0u) {
                std::vector<TriGeom> endGeom(packed.blasTriCounts[bi]);
                for (uint32_t li = 0u; li < packed.blasTriCounts[bi]; ++li) {
                    endGeom[li] = packed.triGeom[off + li];
                    const TriGeomMotion& tm = packed.triMotion[off + li];
                    endGeom[li].v0 += tm.dv0;
                    endGeom[li].v1 += tm.dv1;
                    endGeom[li].v2 += tm.dv2;
                }
                impl_->blasEndGeomBuffers[bi].Upload(endGeom);
                vertPtrs.push_back(
                    reinterpret_cast<CUdeviceptr>(impl_->blasEndGeomBuffers[bi].Data()));
            }
            if (!BuildTriangleGASKeys(impl_->context.get(), stream, impl_->tempBuffer, vertPtrs,
                                      16u, packed.blasTriCounts[bi], dSbtOffsets.Data() + off,
                                      false, tStart, tEnd, impl_->gasBuffers[bi],
                                      &blasHandles[bi])) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    if (!BuildExtraPrimGases(impl_->context.get(), stream, extraDesc, impl_->tempBuffer,
                             impl_->sphereGasBuf, &impl_->sphereGasHandle, impl_->curveGasBuf,
                             &impl_->curveGasHandle, &impl_->curveIsCustom, impl_->analyticGasBuf,
                             &impl_->analyticGasHandle, &impl_->extraPrimBounds,
                             &hasHwExtraPrims_)) {
        ClearSceneAccel();
        return false;
    }
    hasBlasTriMotion_ = packed.anyBlasTriMotion || packed.anyBlasNormalMotion;

    std::vector<HostInstanceDesc> allInstances =
        CollectAllTwoLevelInstances(instances, hasStatic, userBlasCount);
    const bool hasInstMotion =
        (motionDesc.instanceKeyTransforms != nullptr &&
         motionDesc.instanceKeyTransforms->size() >= 2u && !instances.empty() &&
         (*motionDesc.instanceKeyTransforms)[0].size() == instances.size());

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
        const HostInstanceDesc& instDesc = allInstances[ii];
        if (instDesc.blasIdx >= totalBlasSlots || packed.blasTriCounts[instDesc.blasIdx] == 0u) {
            continue;
        }
        const uint32_t instId = static_cast<uint32_t>(gpuInsts.size());
        gpuInsts.push_back(BuildGpuInstance(instDesc, 0u, packed.blasTriOffsets[instDesc.blasIdx],
                                            static_cast<uint32_t>(ii)));

        const Bounds3f& lb = packed.blasLocalBounds[instDesc.blasIdx];

        OptixInstance oi{};
        oi.instanceId = instId;
        oi.sbtOffset = instDesc.forceAlphaTest ? kSbtTriAlpha : kSbtTriOpaque;
        oi.visibilityMask = instDesc.visibilityMask;
        oi.flags =
            instDesc.forceAlphaTest ? OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT : OPTIX_INSTANCE_FLAG_NONE;

        AnimatedTransform anim = BuildInstanceAnimatedTransform(instDesc, ii, instances.size(),
                                                                motionDesc, tStart, tEnd);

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
                GpuDecomposedTransform d = anim.EvaluateDecomposed(tk);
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
            hdr->child = blasHandles[instDesc.blasIdx];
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
            wb.Expand(TransformBounds(instDesc.objToWorld, lb));
            std::memcpy(oi.transform, instDesc.objToWorld.m.data(), 12u * sizeof(float));
            oi.traversableHandle = blasHandles[instDesc.blasIdx];
        }

        optixInsts.push_back(oi);
        effectiveTris += packed.blasTriCounts[instDesc.blasIdx];
    }

    if (!srtByteOffsets.empty()) {
        impl_->dSrtMotionBuf.Upload(srtBuf);
        const auto baseAddr = reinterpret_cast<uintptr_t>(impl_->dSrtMotionBuf.Data());
        for (size_t k = 0; k < srtByteOffsets.size(); ++k) {
            CUdeviceptr ptr = static_cast<CUdeviceptr>(baseAddr + srtByteOffsets[k]);
            if (!OPTIX_OK(optixConvertPointerToTraversableHandle(
                    impl_->context.get(), ptr, OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM,
                    &optixInsts[motionInstSlots[k]].traversableHandle))) {
                ClearSceneAccel();
                return false;
            }
        }
    }

    if (hasHwExtraPrims_) {
        AppendExtraPrimOptixInstances(impl_->sphereGasHandle, impl_->curveGasHandle,
                                      impl_->curveIsCustom, impl_->analyticGasHandle, optixInsts);
        wb.Expand(impl_->extraPrimBounds);
    }

    if (optixInsts.empty()) {
        ClearSceneAccel();
        return true;
    }

    geomStore_.UploadInstances(gpuInsts);
    impl_->dOptixInsts.Upload(optixInsts);

    impl_->blasHandles = std::move(blasHandles);
    impl_->blasLocalBounds = std::move(packed.blasLocalBounds);
    impl_->blasTriOffsets = std::move(packed.blasTriOffsets);
    impl_->blasTriCounts = std::move(packed.blasTriCounts);
    impl_->hasStaticMesh = hasStatic;
    impl_->userBlasCount = userBlasCount;
    impl_->hasMotionInstances = !srtByteOffsets.empty();
    impl_->iasInstanceCount = static_cast<uint32_t>(optixInsts.size());

    const bool iasHasMotion = impl_->hasMotionInstances || hasBlasTriMotion_;
    OptixTraversableHandle iasHandle = 0ull;
    if (!BuildOrUpdateIAS(impl_->context.get(), stream, impl_->tempBuffer, impl_->iasBuffer,
                          impl_->dOptixInsts, impl_->iasInstanceCount, iasHasMotion, maxMotionKeys,
                          tStart, tEnd, false, &iasHandle)) {
        ClearSceneAccel();
        return false;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    traversable_ = static_cast<uint64_t>(iasHandle);
    isTwoLevel_ = true;
    instanceCount_ = static_cast<uint32_t>(gpuInsts.size());
    uniqueTriCount_ = static_cast<uint32_t>(packed.triGeom.size());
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
    std::vector<HostInstanceDesc> allInstances =
        CollectAllTwoLevelInstances(instances, impl_->hasStaticMesh, impl_->userBlasCount);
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
        gpuInsts.push_back(BuildGpuInstance(desc, 0u, impl_->blasTriOffsets[desc.blasIdx],
                                            static_cast<uint32_t>(ii)));

        OptixInstance oi{};
        std::memcpy(oi.transform, desc.objToWorld.m.data(), 12u * sizeof(float));
        oi.instanceId = instId;
        oi.sbtOffset = desc.forceAlphaTest ? kSbtTriAlpha : kSbtTriOpaque;
        oi.visibilityMask = desc.visibilityMask;
        oi.flags =
            desc.forceAlphaTest ? OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT : OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = impl_->blasHandles[desc.blasIdx];
        optixInsts.push_back(oi);

        wb.Expand(TransformBounds(desc.objToWorld, impl_->blasLocalBounds[desc.blasIdx]));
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

    geomStore_.UploadInstances(gpuInsts);
    impl_->dSrtMotionBuf.Free();
    impl_->hasMotionInstances = false;
    geomStore_.ClearMotion();
    impl_->dOptixInsts.Upload(optixInsts);

    OptixTraversableHandle iasHandle =
        canUpdateInPlace ? static_cast<OptixTraversableHandle>(traversable_) : 0ull;
    if (!BuildOrUpdateIAS(impl_->context.get(), stream, impl_->tempBuffer, impl_->iasBuffer,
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

bool OptixBackend::SyncTriShading(const HostTriangleMesh& staticMesh,
                                  const std::vector<HostTriangleMesh>& blasMeshes) {
    if (!IsReady() || geomStore_.ShadingCount() == 0u) {
        return false;
    }
    if (!isTwoLevel_) {
        return geomStore_.UploadTriShading(staticMesh.shading);
    }
    const std::vector<TriShading> packed = PackTwoLevelTriShading(staticMesh, blasMeshes);
    return geomStore_.UploadTriShading(packed);
}

bool OptixBackend::UploadTriShadingDirect(const std::vector<TriShading>& shading) {
    if (!IsReady()) {
        return false;
    }
    return geomStore_.UploadTriShading(shading);
}

static void LaunchOptixPipeline(OptixPipeline pipeline, OptixLaunchParams* hRing,
                                OptixLaunchParams* dRing,
                                std::array<ScopedCudaEvent, kParamRingSize>& ringEvents,
                                uint32_t& ringIdx, const OptixShaderBindingTable& sbt,
                                const OptixLaunchParams& params, uint32_t launchWidth,
                                cudaStream_t stream, const char* label) {
    uint32_t slot = ringIdx;
    ringIdx = (ringIdx + 1u) % kParamRingSize;
    ringEvents[slot].SynchronizeIfRecorded();
    hRing[slot] = params;
    OptixLaunchParams* dSlot = dRing + slot;
    OptixLaunchParams* hSlot = hRing + slot;
    const size_t bytes = sizeof(OptixLaunchParams);
    CUDA_CHECK(cudaMemcpyAsync(dSlot, hSlot, bytes, cudaMemcpyHostToDevice, stream));
    if (!OPTIX_OK(optixLaunch(pipeline, stream, reinterpret_cast<CUdeviceptr>(dSlot),
                              sizeof(OptixLaunchParams), &sbt, launchWidth, 1u, 1u))) {
        std::fprintf(stderr, "[OptiX] %s launch failed.\n", label);
    }
    ringEvents[slot].Record(stream);
}

void OptixBackend::LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing.Data(), impl_->dParamsRing.Data(),
                        impl_->ringEvents, ringIdx_, impl_->sbtClosest, params, launchWidth, stream,
                        "Closest-hit");
}

void OptixBackend::LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing.Data(), impl_->dParamsRing.Data(),
                        impl_->ringEvents, ringIdx_, impl_->sbtShadow, params, launchWidth, stream,
                        "Shadow-ray");
}

void OptixBackend::LaunchSssRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                 cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing.Data(), impl_->dParamsRing.Data(),
                        impl_->ringEvents, ringIdx_, impl_->sbtSss, params, launchWidth, stream,
                        "SSS-ray");
}

void OptixBackend::LaunchPhotonRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    LaunchOptixPipeline(impl_->pipeline, impl_->hParamsRing.Data(), impl_->dParamsRing.Data(),
                        impl_->ringEvents, ringIdx_, impl_->sbtPhoton, params, launchWidth, stream,
                        "Photon-ray");
}

} // namespace pbrt
