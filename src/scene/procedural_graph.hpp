#pragma once

#include "scene/procedural_shader.cuh"
#include "scene/texture.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pbrt {

struct SceneData;

struct CompiledProceduralGraphs {
    std::vector<GpuProceduralOp> ops;
    std::vector<GpuColorRampStop> rampStops;
    std::vector<GpuProceduralGraphDesc> graphs;
    std::vector<int32_t> matToGraph;
    uint32_t maxLiveRegs = 0u;
    bool hasAnyProcedural = false;
    bool hasAo = false;
    bool hasOpacity = false;

    GpuProceduralResources AsHostResources() const {
        GpuProceduralResources res{};
        res.ops = ops.empty() ? nullptr : ops.data();
        res.rampStops = rampStops.empty() ? nullptr : rampStops.data();
        res.graphs = graphs.empty() ? nullptr : graphs.data();
        res.matToGraph = matToGraph.empty() ? nullptr : matToGraph.data();
        res.opCount = static_cast<uint32_t>(ops.size());
        res.rampStopCount = static_cast<uint32_t>(rampStops.size());
        res.graphCount = static_cast<uint32_t>(graphs.size());
        res.matToGraphCount = static_cast<uint32_t>(matToGraph.size());
        res.maxLiveRegs = maxLiveRegs;
        res.scratchStride = maxLiveRegs;
        res.hasAo = hasAo ? 1u : 0u;
        return res;
    }
};

struct ProceduralEvalHostContext {
    Point3f pref{0.0f, 0.0f, 0.0f};
    Point3f worldPos{0.0f, 0.0f, 0.0f};
    Normal3f ng{0.0f, 1.0f, 0.0f};
    Normal3f ns{0.0f, 1.0f, 0.0f};
    Vec3f wo{0.0f, 0.0f, 1.0f};
    Vec2f uv{0.0f, 0.0f};
    std::optional<Vec2f> uv1;
    float worldFootprint = 0.0f;
    float curvature = 0.0f;
    float ao = 1.0f;
};

bool CompileProceduralSceneGraphs(const SceneData& scene, CompiledProceduralGraphs* out,
                                  std::string* errMsg = nullptr, bool includeDisplacement = false);

bool EvalHostProceduralChannel(const CompiledProceduralGraphs& compiled,
                               const std::vector<HostTexture>& textures, uint32_t matId,
                               ProceduralChannel channel, const ProceduralEvalHostContext& ctx,
                               Vec4f* outVal);

float EstimateProceduralAoRadius(const SceneData& scene);

bool BakeSceneTriangleAoEmbree(const SceneData& scene, float aoRadius,
                               std::vector<uint32_t>* outPackedTriAo,
                               std::vector<uint32_t>* outInstAoOffsets = nullptr);

} // namespace pbrt
