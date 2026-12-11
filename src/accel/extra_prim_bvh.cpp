#include "accel/extra_prim_bvh.hpp"

#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace pbrt {

namespace {

Bounds3f TransformBounds3x4(const float o2w[12], const Bounds3f& local) {
    Bounds3f world;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f corner((mask & 1) ? local.pMax.x : local.pMin.x,
                       (mask & 2) ? local.pMax.y : local.pMin.y,
                       (mask & 4) ? local.pMax.z : local.pMin.z);
        world.Expand(TransformPoint3x4(o2w, corner));
    }
    return world;
}

Bounds3f TransformMotionBounds(const GpuExtraPrimMotion& mot, const Bounds3f& local) {
    Bounds3f world;
    constexpr int kSteps = 17;
    float o2w[12];
    for (int s = 0; s < kSteps; ++s) {
        float u = static_cast<float>(s) / static_cast<float>(kSteps - 1);
        InterpolateSRT(mot.startSrt, mot.endSrt, u, o2w);
        world.Expand(TransformBounds3x4(o2w, local));
    }
    constexpr float kChordSagPaddingFraction = 0.01f;
    Vec3f diag = world.Diagonal();
    float pad = kChordSagPaddingFraction * Length(diag);
    if (pad > 0.0f) {
        world.pMin -= Vec3f(pad);
        world.pMax += Vec3f(pad);
    }
    return world;
}

Bounds3f ApplyExtraTransformBounds(const Bounds3f& local, uint32_t transformIdx, uint32_t motionIdx,
                                   const std::vector<GpuExtraPrimTransform>& xforms,
                                   const std::vector<GpuExtraPrimMotion>& motions) {
    if (motionIdx != kInvalidExtraIndex && motionIdx < motions.size()) {
        return TransformMotionBounds(motions[motionIdx], local);
    }
    if (transformIdx != kInvalidExtraIndex && transformIdx < xforms.size()) {
        return TransformBounds3x4(xforms[transformIdx].objToWorld, local);
    }
    return local;
}

struct BuildPrimInfo {
    Bounds3f bounds;
    Point3f centroid;
    uint32_t primRef = 0u;
};

constexpr uint32_t kNumSahBins = 12u;
constexpr uint32_t kMaxLeafPrims = 4u;
constexpr uint32_t kMaxBvhDepth = 28u;

uint32_t BuildBvhRecursive(std::vector<BuildPrimInfo>& prims, uint32_t start, uint32_t end,
                           uint32_t depth, std::vector<GpuExtraPrimBvhNode>& nodes,
                           std::vector<uint32_t>& orderedRefs) {
    uint32_t nodeIdx = static_cast<uint32_t>(nodes.size());
    nodes.push_back(GpuExtraPrimBvhNode{});

    Bounds3f nodeBounds;
    Bounds3f centroidBounds;
    for (uint32_t i = start; i < end; ++i) {
        nodeBounds.Expand(prims[i].bounds);
        centroidBounds.Expand(prims[i].centroid);
    }

    auto writeNodeBounds = [&](GpuExtraPrimBvhNode& n) {
        n.bMin[0] = nodeBounds.pMin.x;
        n.bMin[1] = nodeBounds.pMin.y;
        n.bMin[2] = nodeBounds.pMin.z;
        n.bMax[0] = nodeBounds.pMax.x;
        n.bMax[1] = nodeBounds.pMax.y;
        n.bMax[2] = nodeBounds.pMax.z;
    };

    const uint32_t count = end - start;
    auto makeLeaf = [&]() -> uint32_t {
        uint32_t refStart = static_cast<uint32_t>(orderedRefs.size());
        for (uint32_t i = start; i < end; ++i) {
            orderedRefs.push_back(prims[i].primRef);
        }
        GpuExtraPrimBvhNode& n = nodes[nodeIdx];
        writeNodeBounds(n);
        n.leftOrStart = refStart;
        n.rightOrCount = GpuExtraPrimBvhNode::MakeLeaf(count);
        return nodeIdx;
    };

    if (count <= kMaxLeafPrims || depth >= kMaxBvhDepth) {
        return makeLeaf();
    }

    Vec3f cDiag = centroidBounds.Diagonal();
    int bestAxis = -1;
    uint32_t bestSplitBin = 0u;
    float bestCost = kInfinity;
    const float parentArea = std::max(1e-12f, nodeBounds.SurfaceArea());

    struct Bin {
        Bounds3f bounds;
        uint32_t count = 0u;
    };

    for (int axis = 0; axis < 3; ++axis) {
        float extent = cDiag[axis];
        if (extent <= 1e-7f) continue;

        std::array<Bin, kNumSahBins> bins{};
        float invExtent = static_cast<float>(kNumSahBins) / extent;
        float cMin = centroidBounds.pMin[axis];
        for (uint32_t i = start; i < end; ++i) {
            int b = static_cast<int>((prims[i].centroid[axis] - cMin) * invExtent);
            b = std::clamp(b, 0, static_cast<int>(kNumSahBins) - 1);
            bins[static_cast<size_t>(b)].bounds.Expand(prims[i].bounds);
            bins[static_cast<size_t>(b)].count += 1u;
        }

        std::array<Bounds3f, kNumSahBins - 1> rightBounds{};
        std::array<uint32_t, kNumSahBins - 1> rightCounts{};
        Bounds3f rAcc;
        uint32_t rCnt = 0u;
        for (int b = static_cast<int>(kNumSahBins) - 1; b >= 1; --b) {
            rAcc.Expand(bins[static_cast<size_t>(b)].bounds);
            rCnt += bins[static_cast<size_t>(b)].count;
            rightBounds[static_cast<size_t>(b - 1)] = rAcc;
            rightCounts[static_cast<size_t>(b - 1)] = rCnt;
        }

        Bounds3f lAcc;
        uint32_t lCnt = 0u;
        for (uint32_t b = 0u; b < kNumSahBins - 1u; ++b) {
            lAcc.Expand(bins[b].bounds);
            lCnt += bins[b].count;
            uint32_t rc = rightCounts[b];
            if (lCnt == 0u || rc == 0u) continue;
            float cost = 0.5f + (static_cast<float>(lCnt) * lAcc.SurfaceArea() +
                                 static_cast<float>(rc) * rightBounds[b].SurfaceArea()) /
                                    parentArea;
            if (cost < bestCost) {
                bestCost = cost;
                bestAxis = axis;
                bestSplitBin = b + 1u;
            }
        }
    }

    uint32_t mid = start + count / 2u;
    if (bestAxis >= 0 && bestCost < static_cast<float>(count)) {
        float cMin = centroidBounds.pMin[bestAxis];
        float invExtent = static_cast<float>(kNumSahBins) / cDiag[bestAxis];
        auto it = std::partition(
            prims.begin() + static_cast<ptrdiff_t>(start),
            prims.begin() + static_cast<ptrdiff_t>(end), [&](const BuildPrimInfo& p) {
                int b = static_cast<int>((p.centroid[bestAxis] - cMin) * invExtent);
                b = std::clamp(b, 0, static_cast<int>(kNumSahBins) - 1);
                return static_cast<uint32_t>(b) < bestSplitBin;
            });
        mid = static_cast<uint32_t>(it - prims.begin());
        if (mid == start || mid == end) {
            mid = start + count / 2u;
        }
    } else if (cDiag[MaxDimension(cDiag)] > 1e-7f) {
        int axis = MaxDimension(cDiag);
        std::nth_element(prims.begin() + static_cast<ptrdiff_t>(start),
                         prims.begin() + static_cast<ptrdiff_t>(mid),
                         prims.begin() + static_cast<ptrdiff_t>(end),
                         [axis](const BuildPrimInfo& a, const BuildPrimInfo& b) {
                             return a.centroid[axis] < b.centroid[axis];
                         });
    } else {
        return makeLeaf();
    }

    uint32_t leftChild = BuildBvhRecursive(prims, start, mid, depth + 1u, nodes, orderedRefs);
    uint32_t rightChild = BuildBvhRecursive(prims, mid, end, depth + 1u, nodes, orderedRefs);

    GpuExtraPrimBvhNode& n = nodes[nodeIdx];
    writeNodeBounds(n);
    n.leftOrStart = leftChild;
    n.rightOrCount = rightChild;
    return nodeIdx;
}

} // namespace

Bounds3f ComputeSpherePrimWorldBounds(const GpuSpherePrim& sp) {
    float r = std::max(1e-6f, sp.radius);
    return Bounds3f(sp.center - Vec3f(r), sp.center + Vec3f(r));
}

Bounds3f ComputeCurveWorldBounds(const GpuCurve& c, const GpuCurveExt* ext,
                                 const GpuCurveMotion* mot,
                                 const std::vector<GpuExtraPrimTransform>& xforms,
                                 const std::vector<GpuExtraPrimMotion>& motions) {
    CurveBasis basis = GetCurveBasis(c.flags);
    Point3f cp0[4];
    CurveToCubicBezier(c.p0, c.p1, c.p2, c.p3, basis, cp0);
    float maxR = 0.5f * std::max(std::max(1e-5f, c.w0), std::max(1e-5f, c.w1));

    Bounds3f local;
    for (const Point3f& p : cp0) {
        local.Expand(p);
    }

    if ((c.flags & kCurveFlagHasMotion) != 0u && mot != nullptr) {
        Point3f cp1[4];
        CurveToCubicBezier(c.p0 + mot->dp0, c.p1 + mot->dp1, c.p2 + mot->dp2, c.p3 + mot->dp3,
                           basis, cp1);
        for (const Point3f& p : cp1) {
            local.Expand(p);
        }
        float maxR1 =
            0.5f * std::max(std::max(1e-5f, c.w0 + mot->dw0), std::max(1e-5f, c.w1 + mot->dw1));
        maxR = std::max(maxR, maxR1);
    }

    local.pMin -= Vec3f(maxR);
    local.pMax += Vec3f(maxR);

    if (ext != nullptr) {
        return ApplyExtraTransformBounds(local, ext->transformIdx, ext->motionIdx, xforms, motions);
    }
    return local;
}

Bounds3f ComputeAnalyticPrimWorldBounds(const GpuAnalyticPrim& ap,
                                        const std::vector<GpuExtraPrimTransform>& xforms,
                                        const std::vector<GpuExtraPrimMotion>& motions) {
    Bounds3f local;
    auto type = static_cast<AnalyticPrimType>(ap.type);
    if (type == AnalyticPrimType::kPartialSphere) {
        float r = std::max(1e-6f, ap.p0);
        float zMin = Clamp(ap.p1, -r, r);
        float zMax = Clamp(ap.p2, zMin, r);
        local = Bounds3f(Point3f(-r, -r, zMin), Point3f(r, r, zMax));
    } else if (type == AnalyticPrimType::kCylinder) {
        float r = std::max(1e-6f, ap.p0);
        float zMin = std::min(ap.p1, ap.p2);
        float zMax = std::max(ap.p1, ap.p2);
        local = Bounds3f(Point3f(-r, -r, zMin), Point3f(r, r, zMax));
    } else if (type == AnalyticPrimType::kCone) {
        float r = std::max(1e-6f, ap.p0);
        float h = std::max(1e-6f, ap.p1);
        local = Bounds3f(Point3f(-r, -r, 0.0f), Point3f(r, r, h));
    } else if (type == AnalyticPrimType::kDisk) {
        float height = ap.p0;
        float r = std::max(1e-6f, ap.p1);
        float epsZ = std::max(1e-4f, 1e-4f * r);
        local = Bounds3f(Point3f(-r, -r, height - epsZ), Point3f(r, r, height + epsZ));
    } else if (type == AnalyticPrimType::kParaboloid) {
        float r = std::max(1e-6f, ap.p0);
        float zMin = std::max(0.0f, std::min(ap.p1, ap.p2));
        float zMax = std::max(zMin + 1e-6f, std::max(ap.p1, ap.p2));
        local = Bounds3f(Point3f(-r, -r, zMin), Point3f(r, r, zMax));
    } else if (type == AnalyticPrimType::kPoint) {
        Point3f center(ap.p0, ap.p1, ap.p2);
        float r = std::max(1e-6f, ap.p3);
        local = Bounds3f(center - Vec3f(r), center + Vec3f(r));
    } else {
        local = Bounds3f(Point3f(0.0f), Point3f(0.0f));
    }
    return ApplyExtraTransformBounds(local, ap.transformIdx, ap.motionIdx, xforms, motions);
}

bool CurvesRequireCustomOptixIntersector(const std::vector<GpuCurve>& curves,
                                         const std::vector<GpuCurveExt>& curveExts,
                                         const std::vector<GpuCurveMotion>& curveMotion) {
    for (size_t i = 0; i < curves.size(); ++i) {
        const GpuCurve& c = curves[i];
        if (GetCurveBasis(c.flags) != CurveBasis::kBezier) return true;
        if (GetCurveType(c.flags) != CurveType::kCylinder) return true;
        if ((c.flags & (kCurveFlagHasMotion | kCurveFlagHasTransform)) != 0u) return true;
        if (GetExtraVisMask(c.flags) != 0xFFu) return true;
        if (i < curveExts.size()) {
            const GpuCurveExt& ext = curveExts[i];
            if (ext.transformIdx != kInvalidExtraIndex || ext.motionIdx != kInvalidExtraIndex ||
                ext.objectId != 0u) {
                return true;
            }
        }
        if (i < curveMotion.size() && (c.flags & kCurveFlagHasMotion) != 0u) {
            return true;
        }
    }
    return false;
}

void BuildExtraPrimBVHFromArrays(const std::vector<GpuSpherePrim>& spheres,
                                 const std::vector<GpuCurve>& curves,
                                 const std::vector<GpuCurveExt>& curveExts,
                                 const std::vector<GpuCurveMotion>& curveMotion,
                                 const std::vector<GpuAnalyticPrim>& analyticPrims,
                                 const std::vector<GpuExtraPrimTransform>& transforms,
                                 const std::vector<GpuExtraPrimMotion>& motionTransforms,
                                 std::vector<GpuExtraPrimBvhNode>* outNodes,
                                 std::vector<uint32_t>* outRefs, Bounds3f* outWorldBounds) {
    if (outNodes != nullptr) outNodes->clear();
    if (outRefs != nullptr) outRefs->clear();

    const size_t totalPrims = spheres.size() + curves.size() + analyticPrims.size();
    if (totalPrims == 0u) return;

    std::vector<BuildPrimInfo> prims;
    prims.reserve(totalPrims);
    Bounds3f totalBounds;

    for (uint32_t i = 0u; i < static_cast<uint32_t>(spheres.size()); ++i) {
        Bounds3f b = ComputeSpherePrimWorldBounds(spheres[i]);
        totalBounds.Expand(b);
        prims.push_back(BuildPrimInfo{b, b.Centroid(), PackExtraPrimRef(kExtraKindSphere, i)});
    }
    for (uint32_t i = 0u; i < static_cast<uint32_t>(curves.size()); ++i) {
        const GpuCurveExt* ext = (i < curveExts.size()) ? &curveExts[i] : nullptr;
        const GpuCurveMotion* mot = (i < curveMotion.size()) ? &curveMotion[i] : nullptr;
        Bounds3f b = ComputeCurveWorldBounds(curves[i], ext, mot, transforms, motionTransforms);
        totalBounds.Expand(b);
        prims.push_back(BuildPrimInfo{b, b.Centroid(), PackExtraPrimRef(kExtraKindCurve, i)});
    }
    for (uint32_t i = 0u; i < static_cast<uint32_t>(analyticPrims.size()); ++i) {
        Bounds3f b = ComputeAnalyticPrimWorldBounds(analyticPrims[i], transforms, motionTransforms);
        totalBounds.Expand(b);
        prims.push_back(BuildPrimInfo{b, b.Centroid(), PackExtraPrimRef(kExtraKindAnalytic, i)});
    }

    if (outWorldBounds != nullptr) {
        outWorldBounds->Expand(totalBounds);
    }
    if (outNodes != nullptr && outRefs != nullptr) {
        outNodes->reserve(totalPrims * 2u);
        outRefs->reserve(totalPrims);
        BuildBvhRecursive(prims, 0u, static_cast<uint32_t>(prims.size()), 0u, *outNodes, *outRefs);
    }
}

void BuildExtraPrimBVH(const SceneData& scene, std::vector<GpuExtraPrimBvhNode>* outNodes,
                       std::vector<uint32_t>* outRefs, Bounds3f* outWorldBounds) {
    BuildExtraPrimBVHFromArrays(scene.spherePrims, scene.curves, scene.curveExts, scene.curveMotion,
                                scene.analyticPrims, scene.extraPrimTransforms,
                                scene.extraPrimMotion, outNodes, outRefs, outWorldBounds);
}

} // namespace pbrt
