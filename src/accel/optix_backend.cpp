#include "accel/optix_backend.hpp"

#include "accel/embree_bvh_builder.hpp"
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
    OptixPipeline pipeline = nullptr;

    OptixProgramGroup raygenClosestPg = nullptr;
    OptixProgramGroup raygenShadowPg = nullptr;
    OptixProgramGroup missClosestPg = nullptr;
    OptixProgramGroup missShadowPg = nullptr;
    OptixProgramGroup hitOpaqueClosestPg = nullptr;
    OptixProgramGroup hitOpaqueShadowPg = nullptr;
    OptixProgramGroup hitAlphaClosestPg = nullptr;
    OptixProgramGroup hitAlphaShadowPg = nullptr;

    DeviceBuffer<uint8_t> raygenClosestSbt;
    DeviceBuffer<uint8_t> raygenShadowSbt;
    DeviceBuffer<uint8_t> missSbt;
    DeviceBuffer<uint8_t> hitgroupSbt;

    OptixShaderBindingTable sbtClosest{};
    OptixShaderBindingTable sbtShadow{};

    DeviceBuffer<OptixLaunchParams> dParamsRing;
    OptixLaunchParams* hParamsRing = nullptr;

    std::vector<DeviceBuffer<uint8_t>> gasBuffers;
    std::vector<OptixTraversableHandle> blasHandles;
    std::vector<Bounds3f> blasLocalBounds;
    std::vector<uint32_t> blasTriOffsets;
    std::vector<uint32_t> blasTriCounts;
    bool hasStaticMesh = false;
    uint32_t userBlasCount = 0u;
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
        impl_->iasBuffer.Free();
    }
    dInstances_.Free();
    dTriGeom_.Free();
    dTriShading_.Free();
}

void OptixBackend::Shutdown() {
    ClearSceneAccel();
    if (impl_ != nullptr) {
        if (impl_->hParamsRing != nullptr) {
            CUDA_CHECK(cudaFreeHost(impl_->hParamsRing));
            impl_->hParamsRing = nullptr;
        }
        impl_->dParamsRing.Free();
        impl_->tempBuffer.Free();
        impl_->raygenClosestSbt.Free();
        impl_->raygenShadowSbt.Free();
        impl_->missSbt.Free();
        impl_->hitgroupSbt.Free();

        if (impl_->pipeline != nullptr) optixPipelineDestroy(impl_->pipeline);
        if (impl_->raygenClosestPg != nullptr) optixProgramGroupDestroy(impl_->raygenClosestPg);
        if (impl_->raygenShadowPg != nullptr) optixProgramGroupDestroy(impl_->raygenShadowPg);
        if (impl_->missClosestPg != nullptr) optixProgramGroupDestroy(impl_->missClosestPg);
        if (impl_->missShadowPg != nullptr) optixProgramGroupDestroy(impl_->missShadowPg);
        if (impl_->hitOpaqueClosestPg != nullptr)
            optixProgramGroupDestroy(impl_->hitOpaqueClosestPg);
        if (impl_->hitOpaqueShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitOpaqueShadowPg);
        if (impl_->hitAlphaClosestPg != nullptr) optixProgramGroupDestroy(impl_->hitAlphaClosestPg);
        if (impl_->hitAlphaShadowPg != nullptr) optixProgramGroupDestroy(impl_->hitAlphaShadowPg);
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
    pipeCompileOpts.usesMotionBlur = 0;
    pipeCompileOpts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    pipeCompileOpts.numPayloadValues = 6;
    pipeCompileOpts.numAttributeValues = 2;
    pipeCompileOpts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipeCompileOpts.pipelineLaunchParamsVariableName = "params";
    pipeCompileOpts.usesPrimitiveTypeFlags =
        static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);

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

    if (!makePg(rgClosestDesc, &impl_->raygenClosestPg) ||
        !makePg(rgShadowDesc, &impl_->raygenShadowPg) ||
        !makePg(missClosestDesc, &impl_->missClosestPg) ||
        !makePg(missShadowDesc, &impl_->missShadowPg) ||
        !makePg(hgOpaqueClosestDesc, &impl_->hitOpaqueClosestPg) ||
        !makePg(hgOpaqueShadowDesc, &impl_->hitOpaqueShadowPg) ||
        !makePg(hgAlphaClosestDesc, &impl_->hitAlphaClosestPg) ||
        !makePg(hgAlphaShadowDesc, &impl_->hitAlphaShadowPg)) {
        Shutdown();
        return false;
    }

    OptixProgramGroup allPgs[] = {
        impl_->raygenClosestPg,   impl_->raygenShadowPg,     impl_->missClosestPg,
        impl_->missShadowPg,      impl_->hitOpaqueClosestPg, impl_->hitOpaqueShadowPg,
        impl_->hitAlphaClosestPg, impl_->hitAlphaShadowPg,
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
            optixPipelineSetStackSize(impl_->pipeline, dcStackTrav, dcStackState, contStack, 2u))) {
        Shutdown();
        return false;
    }

    // Build compact SBT records
    EmptyRecord rgClosestRec{};
    EmptyRecord rgShadowRec{};
    EmptyRecord missRecs[2]{};
    EmptyRecord hgRecs[4]{};
    if (!OPTIX_OK(optixSbtRecordPackHeader(impl_->raygenClosestPg, &rgClosestRec)) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->raygenShadowPg, &rgShadowRec)) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->missClosestPg, &missRecs[0])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->missShadowPg, &missRecs[1])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitOpaqueClosestPg, &hgRecs[0])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitOpaqueShadowPg, &hgRecs[1])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitAlphaClosestPg, &hgRecs[2])) ||
        !OPTIX_OK(optixSbtRecordPackHeader(impl_->hitAlphaShadowPg, &hgRecs[3]))) {
        Shutdown();
        return false;
    }

    impl_->raygenClosestSbt.Upload(reinterpret_cast<const uint8_t*>(&rgClosestRec),
                                   sizeof(rgClosestRec));
    impl_->raygenShadowSbt.Upload(reinterpret_cast<const uint8_t*>(&rgShadowRec),
                                  sizeof(rgShadowRec));
    impl_->missSbt.Upload(reinterpret_cast<const uint8_t*>(missRecs), sizeof(missRecs));
    impl_->hitgroupSbt.Upload(reinterpret_cast<const uint8_t*>(hgRecs), sizeof(hgRecs));

    impl_->sbtClosest.raygenRecord = reinterpret_cast<CUdeviceptr>(impl_->raygenClosestSbt.Data());
    impl_->sbtClosest.missRecordBase = reinterpret_cast<CUdeviceptr>(impl_->missSbt.Data());
    impl_->sbtClosest.missRecordStrideInBytes = sizeof(EmptyRecord);
    impl_->sbtClosest.missRecordCount = 2u;
    impl_->sbtClosest.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(impl_->hitgroupSbt.Data());
    impl_->sbtClosest.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    impl_->sbtClosest.hitgroupRecordCount = 4u;

    impl_->sbtShadow = impl_->sbtClosest;
    impl_->sbtShadow.raygenRecord = reinterpret_cast<CUdeviceptr>(impl_->raygenShadowSbt.Data());

    impl_->dParamsRing.Resize(kParamRingSize);
    CUDA_CHECK(cudaHostAlloc(&impl_->hParamsRing, kParamRingSize * sizeof(OptixLaunchParams),
                             cudaHostAllocDefault));
    std::memset(impl_->hParamsRing, 0, kParamRingSize * sizeof(OptixLaunchParams));

    initialized_ = true;
    return true;
}

static bool BuildCompactedGAS(OptixDeviceContext ctx, DeviceBuffer<uint8_t>& scratchTemp,
                              const TriGeom* dVertBase, uint32_t triCount,
                              const uint8_t* dSbtOffsets, DeviceBuffer<uint8_t>& outGasBuf,
                              OptixTraversableHandle* outHandle) {
    CUdeviceptr vertPtr = reinterpret_cast<CUdeviceptr>(dVertBase);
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
    triInput.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(dSbtOffsets);
    triInput.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint8_t);
    triInput.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint8_t);

    OptixAccelBuildOptions accelOpts{};
    accelOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accelOpts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!OPTIX_OK(optixAccelComputeMemoryUsage(ctx, &accelOpts, &triInput, 1u, &sizes))) {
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
    if (!OPTIX_OK(optixAccelBuild(ctx, nullptr, &accelOpts, &triInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(scratchTemp.Data()),
                                  sizes.tempSizeInBytes,
                                  reinterpret_cast<CUdeviceptr>(uncompactedGas.Data()),
                                  sizes.outputSizeInBytes, &tmpHandle, &emitDesc, 1u))) {
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    uint64_t compactedBytes = 0ull;
    dCompactedSize.Download(&compactedBytes, 1u);
    if (compactedBytes > 0ull && compactedBytes < sizes.outputSizeInBytes) {
        outGasBuf.Resize(compactedBytes);
        if (!OPTIX_OK(optixAccelCompact(ctx, nullptr, tmpHandle,
                                        reinterpret_cast<CUdeviceptr>(outGasBuf.Data()),
                                        compactedBytes, outHandle))) {
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        outGasBuf = std::move(uncompactedGas);
        *outHandle = tmpHandle;
    }
    return true;
}

bool OptixBackend::BuildFlat(const HostTriangleMesh& mesh) {
    if (!Initialize()) return false;
    ClearSceneAccel();
    if (mesh.geom.empty()) return true;

    auto t0 = std::chrono::high_resolution_clock::now();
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
    DeviceBuffer<uint8_t> dSbtOffsets;
    dSbtOffsets.Upload(sbtOffsets);

    impl_->gasBuffers.resize(1);
    OptixTraversableHandle gasHandle = 0ull;
    if (!BuildCompactedGAS(impl_->context, impl_->tempBuffer, dTriGeom_.Data(), triCount,
                           dSbtOffsets.Data(), impl_->gasBuffers[0], &gasHandle)) {
        ClearSceneAccel();
        return false;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    traversable_ = static_cast<uint64_t>(gasHandle);
    isTwoLevel_ = false;
    instanceCount_ = 0u;
    uniqueTriCount_ = triCount;
    worldBounds_ = wb;
    stats_.nodeCount = 1u;
    stats_.triCount = triCount;
    stats_.leafCount = triCount;
    stats_.maxDepth = 0u;
    stats_.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool OptixBackend::BuildTwoLevel(const HostTriangleMesh& staticMesh,
                                 const std::vector<HostTriangleMesh>& blasMeshes,
                                 const std::vector<HostInstanceDesc>& instances) {
    if (!Initialize()) return false;
    ClearSceneAccel();

    auto t0 = std::chrono::high_resolution_clock::now();
    const uint32_t userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    const bool hasStatic = !staticMesh.geom.empty();
    const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);
    if (totalBlasSlots == 0u) return true;

    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriCounts(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);

    std::vector<TriGeom> packedGeom;
    std::vector<TriShading> packedShading;
    std::vector<uint8_t> packedSbtOffsets;

    size_t totalUnique = hasStatic ? staticMesh.geom.size() : 0u;
    for (const auto& bm : blasMeshes) {
        totalUnique += bm.geom.size();
    }
    packedGeom.reserve(totalUnique);
    packedShading.reserve(totalUnique);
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
    }

    if (packedGeom.empty()) return true;

    dTriGeom_.Upload(packedGeom);
    dTriShading_.Upload(packedShading);
    DeviceBuffer<uint8_t> dSbtOffsets;
    dSbtOffsets.Upload(packedSbtOffsets);

    impl_->gasBuffers.resize(totalBlasSlots);
    std::vector<OptixTraversableHandle> blasHandles(totalBlasSlots, 0ull);
    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        if (blasTriCounts[bi] == 0u) continue;
        uint32_t off = blasTriOffsets[bi];
        if (!BuildCompactedGAS(impl_->context, impl_->tempBuffer, dTriGeom_.Data() + off,
                               blasTriCounts[bi], dSbtOffsets.Data() + off, impl_->gasBuffers[bi],
                               &blasHandles[bi])) {
            ClearSceneAccel();
            return false;
        }
    }

    std::vector<HostInstanceDesc> allInstances = instances;
    if (hasStatic) {
        allInstances.push_back(HostInstanceDesc{userBlasCount, Mat4f::Identity()});
    }

    std::vector<GpuInstance> gpuInsts;
    std::vector<OptixInstance> optixInsts;
    gpuInsts.reserve(allInstances.size());
    optixInsts.reserve(allInstances.size());

    Bounds3f wb;
    uint64_t effectiveTris = 0ull;
    for (const HostInstanceDesc& desc : allInstances) {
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

        OptixInstance oi{};
        for (int i = 0; i < 12; ++i) {
            oi.transform[i] = desc.objToWorld.m[i];
        }
        oi.instanceId = instId;
        oi.sbtOffset = 0u;
        oi.visibilityMask = 255u;
        oi.flags = OPTIX_INSTANCE_FLAG_NONE;
        oi.traversableHandle = blasHandles[desc.blasIdx];
        optixInsts.push_back(oi);

        const Bounds3f& lb = blasLocalBounds[desc.blasIdx];
        for (int mask = 0; mask < 8; ++mask) {
            Point3f c((mask & 1) ? lb.pMax.x : lb.pMin.x, (mask & 2) ? lb.pMax.y : lb.pMin.y,
                      (mask & 4) ? lb.pMax.z : lb.pMin.z);
            wb.Expand(desc.objToWorld.TransformPoint(c));
        }
        effectiveTris += blasTriCounts[desc.blasIdx];
    }

    if (optixInsts.empty()) {
        ClearSceneAccel();
        return true;
    }

    dInstances_.Upload(gpuInsts);
    DeviceBuffer<OptixInstance> dOptixInsts;
    dOptixInsts.Upload(optixInsts);

    impl_->blasHandles = blasHandles;
    impl_->blasLocalBounds = blasLocalBounds;
    impl_->blasTriOffsets = blasTriOffsets;
    impl_->blasTriCounts = blasTriCounts;
    impl_->hasStaticMesh = hasStatic;
    impl_->userBlasCount = userBlasCount;

    OptixBuildInput iasInput{};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = reinterpret_cast<CUdeviceptr>(dOptixInsts.Data());
    iasInput.instanceArray.numInstances = static_cast<unsigned int>(optixInsts.size());

    OptixAccelBuildOptions iasOpts{};
    iasOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    iasOpts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes iasSizes{};
    if (!OPTIX_OK(
            optixAccelComputeMemoryUsage(impl_->context, &iasOpts, &iasInput, 1u, &iasSizes))) {
        ClearSceneAccel();
        return false;
    }
    if (impl_->tempBuffer.Size() < iasSizes.tempSizeInBytes) {
        impl_->tempBuffer.Resize(iasSizes.tempSizeInBytes);
    }
    impl_->iasBuffer.Resize(iasSizes.outputSizeInBytes);

    OptixTraversableHandle iasHandle = 0ull;
    if (!OPTIX_OK(optixAccelBuild(impl_->context, nullptr, &iasOpts, &iasInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(impl_->tempBuffer.Data()),
                                  iasSizes.tempSizeInBytes,
                                  reinterpret_cast<CUdeviceptr>(impl_->iasBuffer.Data()),
                                  iasSizes.outputSizeInBytes, &iasHandle, nullptr, 0u))) {
        ClearSceneAccel();
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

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

bool OptixBackend::RefitTLAS(const std::vector<HostInstanceDesc>& instances) {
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
    optixInsts.reserve(allInstances.size());

    Bounds3f wb;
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
        for (int i = 0; i < 12; ++i) {
            oi.transform[i] = desc.objToWorld.m[i];
        }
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
    }
    if (optixInsts.size() != instanceCount_) {
        return false; // Instance count changed: caller must do full rebuild
    }

    dInstances_.Upload(gpuInsts);
    DeviceBuffer<OptixInstance> dOptixInsts;
    dOptixInsts.Upload(optixInsts);

    OptixBuildInput iasInput{};
    iasInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    iasInput.instanceArray.instances = reinterpret_cast<CUdeviceptr>(dOptixInsts.Data());
    iasInput.instanceArray.numInstances = static_cast<unsigned int>(optixInsts.size());

    OptixAccelBuildOptions iasOpts{};
    iasOpts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    iasOpts.operation = OPTIX_BUILD_OPERATION_UPDATE;

    OptixAccelBufferSizes iasSizes{};
    if (!OPTIX_OK(
            optixAccelComputeMemoryUsage(impl_->context, &iasOpts, &iasInput, 1u, &iasSizes))) {
        return false;
    }
    if (impl_->tempBuffer.Size() < iasSizes.tempUpdateSizeInBytes) {
        impl_->tempBuffer.Resize(iasSizes.tempUpdateSizeInBytes);
    }

    OptixTraversableHandle iasHandle = static_cast<OptixTraversableHandle>(traversable_);
    if (!OPTIX_OK(optixAccelBuild(impl_->context, nullptr, &iasOpts, &iasInput, 1u,
                                  reinterpret_cast<CUdeviceptr>(impl_->tempBuffer.Data()),
                                  impl_->tempBuffer.Size(),
                                  reinterpret_cast<CUdeviceptr>(impl_->iasBuffer.Data()),
                                  impl_->iasBuffer.Size(), &iasHandle, nullptr, 0u))) {
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    traversable_ = static_cast<uint64_t>(iasHandle);
    worldBounds_ = wb;
    return true;
}

void OptixBackend::LaunchClosestHit(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    uint32_t slot = ringIdx_;
    ringIdx_ = (ringIdx_ + 1u) % kParamRingSize;
    impl_->hParamsRing[slot] = params;
    const size_t bytes = sizeof(OptixLaunchParams);
    OptixLaunchParams* dSlot = impl_->dParamsRing.Data() + slot;
    OptixLaunchParams* hSlot = impl_->hParamsRing + slot;
    CUDA_CHECK(cudaMemcpyAsync(dSlot, hSlot, bytes, cudaMemcpyHostToDevice, stream));
    if (!OPTIX_OK(optixLaunch(impl_->pipeline, stream, reinterpret_cast<CUdeviceptr>(dSlot),
                              sizeof(OptixLaunchParams), &impl_->sbtClosest, launchWidth, 1u,
                              1u))) {
        std::fprintf(stderr, "[OptiX] Closest-hit launch failed.\n");
    }
}

void OptixBackend::LaunchShadowRays(const OptixLaunchParams& params, uint32_t launchWidth,
                                    cudaStream_t stream) const {
    if (!IsReady() || launchWidth == 0u) return;
    uint32_t slot = ringIdx_;
    ringIdx_ = (ringIdx_ + 1u) % kParamRingSize;
    impl_->hParamsRing[slot] = params;
    const size_t bytes = sizeof(OptixLaunchParams);
    OptixLaunchParams* dSlot = impl_->dParamsRing.Data() + slot;
    OptixLaunchParams* hSlot = impl_->hParamsRing + slot;
    CUDA_CHECK(cudaMemcpyAsync(dSlot, hSlot, bytes, cudaMemcpyHostToDevice, stream));
    if (!OPTIX_OK(optixLaunch(impl_->pipeline, stream, reinterpret_cast<CUdeviceptr>(dSlot),
                              sizeof(OptixLaunchParams), &impl_->sbtShadow, launchWidth, 1u, 1u))) {
        std::fprintf(stderr, "[OptiX] Shadow-ray launch failed.\n");
    }
}

} // namespace pbrt
