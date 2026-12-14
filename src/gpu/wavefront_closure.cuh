#pragma once

#include "core/device_buffer.cuh"
#include "gpu/wavefront_queues.cuh"
#include "materials/closure.cuh"
#include "materials/material.cuh"
#include "scene/scene.hpp"

#include <cstdint>

namespace pbrt {

enum ClosureHitFlags : uint32_t {
    kClosureHitFlagNone = 0u,
    kClosureHitFlagPrimaryAov = 1u << 0u,
    kClosureHitFlagFromAreaLight = 1u << 1u,
    kClosureHitFlagFromNonSms = 1u << 2u,
    kClosureHitFlagHasTangent = 1u << 3u,
    kClosureHitFlagDeferredAlpha = 1u << 4u,
    kClosureHitFlagHasLayeredBotExt = 1u << 5u,
};

struct LayeredBottomSidecar {
    DeviceBuffer<GpuMaterial> botMat;
    DeviceBuffer<GpuMaterialExt> botExt;

    bool IsAllocated() const { return botMat.Size() > 0u || botExt.Size() > 0u; }

    void Allocate(uint32_t cap) {
        if (cap == 0u) return;
        EnsureBuffersElems(cap, nullptr, true, botMat, botExt);
    }

    void ResizeIfAllocated(uint32_t cap) {
        if (IsAllocated()) Allocate(cap);
    }

    void Free() { FreeBuffers(botMat, botExt); }

    void Reset(cudaStream_t stream = nullptr) { ZeroBuffersAsync(stream, botMat, botExt); }
};

struct ClosureQueue {
    DeviceBuffer<float> px, py, pz;
    DeviceBuffer<float> errDist;
    DeviceBuffer<uint32_t> woOct;
    DeviceBuffer<uint32_t> ngOct;
    DeviceBuffer<uint32_t> nsOct;
    DeviceBuffer<uint32_t> dpduOct;
    DeviceBuffer<float> betaR, betaG, betaB;
    DeviceBuffer<uint32_t> pixelIdx;
    DeviceBuffer<uint32_t> hitFlags;
    DeviceBuffer<uint32_t> rayDepthState;
    DeviceBuffer<float> coneWidth;
    DeviceBuffer<float> coneSpread;
    DeviceBuffer<float> rayTime;
    DeviceBuffer<SurfaceClosure> closures;
    MediumStackSidecar mediumStack;
    SpectralSidecar spectral;
    ObjectIdSidecar objectId;
    RayDiffSidecar rayDiff;
    PathStateSidecar pathState;
    DeviceBuffer<uint32_t> count;
    uint32_t capacity = 0u;

    void Resize(uint32_t cap) {
        if (cap <= capacity) return;
        capacity = cap;
        ResizeBuffers(cap, px, py, pz, errDist, woOct, ngOct, nsOct, dpduOct, betaR, betaG, betaB,
                      pixelIdx, hitFlags, rayDepthState, coneWidth, coneSpread, rayTime, closures);
        closures.ZeroAsync(nullptr);
        ResizeIfAllocatedAll(cap, mediumStack, spectral, objectId, rayDiff, pathState);
        count.Resize(1u);
        count.ZeroAsync(nullptr);
    }

    struct View {
        float* px = nullptr;
        float* py = nullptr;
        float* pz = nullptr;
        float* errDist = nullptr;
        uint32_t* woOct = nullptr;
        uint32_t* ngOct = nullptr;
        uint32_t* nsOct = nullptr;
        uint32_t* dpduOct = nullptr;
        float* betaR = nullptr;
        float* betaG = nullptr;
        float* betaB = nullptr;
        uint32_t* pixelIdx = nullptr;
        uint32_t* hitFlags = nullptr;
        uint32_t* rayDepthState = nullptr;
        float* coneWidth = nullptr;
        float* coneSpread = nullptr;
        float* rayTime = nullptr;
        SurfaceClosure* closures = nullptr;
        uint32_t* medStackIds = nullptr;
        uint64_t* medStackMeta = nullptr;
        float* heroLambda = nullptr;
        float* betaW = nullptr;
        uint32_t* objectId = nullptr;
        GpuRayDiff* rayDiff = nullptr;
        uint32_t* pathState = nullptr;
        uint32_t* count = nullptr;
        uint32_t capacity = 0u;
    };

    View GetView() {
        return {px.Data(),
                py.Data(),
                pz.Data(),
                errDist.Data(),
                woOct.Data(),
                ngOct.Data(),
                nsOct.Data(),
                dpduOct.Data(),
                betaR.Data(),
                betaG.Data(),
                betaB.Data(),
                pixelIdx.Data(),
                hitFlags.Data(),
                rayDepthState.Data(),
                coneWidth.Data(),
                coneSpread.Data(),
                rayTime.Data(),
                closures.Data(),
                mediumStack.ids.Data(),
                mediumStack.meta.Data(),
                spectral.heroLambda.Data(),
                spectral.weightW.Data(),
                objectId.Data(),
                rayDiff.Data(),
                pathState.Data(),
                count.Data(),
                capacity};
    }
};

namespace kernels {

void LaunchResetClosureQueues(uint32_t* standardCount, uint32_t* specialCount, cudaStream_t stream);

}

struct ClosureQueues {
    ClosureQueue standard;
    ClosureQueue special;
    LayeredBottomSidecar layeredBottom;

    void Resize(uint32_t cap, bool allocSpecial = false) {
        standard.Resize(cap);
        if (allocSpecial || special.capacity > 0u) {
            EnsureSpecialAllocated(cap);
        }
        if (layeredBottom.IsAllocated()) {
            layeredBottom.ResizeIfAllocated(special.capacity);
        }
    }

    void EnsureSpecialAllocated(uint32_t cap) {
        if (cap == 0u) return;
        special.Resize(cap);
        if (standard.mediumStack.IsAllocated()) special.mediumStack.Allocate(special.capacity);
        if (standard.spectral.IsAllocated()) special.spectral.Allocate(special.capacity);
        if (standard.objectId.IsAllocated()) special.objectId.Allocate(special.capacity);
        if (standard.rayDiff.IsAllocated()) special.rayDiff.Allocate(special.capacity);
        if (standard.pathState.IsAllocated()) special.pathState.Allocate(special.capacity);
        layeredBottom.ResizeIfAllocated(special.capacity);
    }

    void EnsureLayeredBottomAllocated(uint32_t cap) {
        if (cap == 0u) return;
        EnsureSpecialAllocated(cap);
        layeredBottom.Allocate(special.capacity);
    }

    void EnsureMediumStackAllocated() {
        if (standard.capacity > 0u) standard.mediumStack.Allocate(standard.capacity);
        if (special.capacity > 0u) special.mediumStack.Allocate(special.capacity);
    }

    void EnsureSpectralAllocated() {
        if (standard.capacity > 0u) standard.spectral.Allocate(standard.capacity);
        if (special.capacity > 0u) special.spectral.Allocate(special.capacity);
    }

    void EnsureObjectIdAllocated() {
        if (standard.capacity > 0u) standard.objectId.Allocate(standard.capacity);
        if (special.capacity > 0u) special.objectId.Allocate(special.capacity);
    }

    void EnsureRayDiffAllocated() {
        if (standard.capacity > 0u) standard.rayDiff.Allocate(standard.capacity);
        if (special.capacity > 0u) special.rayDiff.Allocate(special.capacity);
    }

    void EnsurePathStateAllocated() {
        if (standard.capacity > 0u) standard.pathState.Allocate(standard.capacity);
        if (special.capacity > 0u) special.pathState.Allocate(special.capacity);
    }

    void ResetCountsAsync(cudaStream_t stream) {
        kernels::LaunchResetClosureQueues(standard.count.Data(), special.count.Data(), stream);
    }

    struct View {
        ClosureQueue::View standard{};
        ClosureQueue::View special{};
        GpuMaterial* layeredBotMat = nullptr;
        GpuMaterialExt* layeredBotExt = nullptr;
    };

    View GetView() {
        return {standard.GetView(), special.GetView(), layeredBottom.botMat.Data(),
                layeredBottom.botExt.Data()};
    }
};

namespace kernels {

void LaunchEvalSurfaceClosure(bool allowSpecial, uint32_t grid, DeviceSceneView scene,
                              MaterialEvalQueue::View q, ClosureQueues::View out, uint32_t depth,
                              uint32_t sampleIdx, uint32_t activeWidth, uint32_t samplerCfg,
                              uint32_t bounceCtrl, cudaStream_t stream);

}
} // namespace pbrt
