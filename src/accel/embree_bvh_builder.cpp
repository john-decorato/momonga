#include "accel/embree_bvh_builder.hpp"

#include "core/arena.hpp"
#include "core/math.cuh"

#include <embree4/rtcore.h>
#include <embree4/rtcore_builder.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace pbrt {

namespace {

struct BinNode {
    bool isLeaf = false;
    Bounds3f bounds;
    uint32_t triCount = 0; // total primitives in subtree
    BinNode* left = nullptr;
    BinNode* right = nullptr;
    uint32_t leafTriOffset = 0; // index into flat leaf prim indices if leaf

    // DP collapse tables (1-indexed slots 1..7, plus costDist8 for internal node)
    float cost[8]{};
    float costDist8 = kInfinity;
    uint8_t distSplit[9]{}; // split k for i=2..8 (left gets k, right gets i-k)
    bool collapseToLeaf = false;
};

struct BuildContext {
    MemoryArena* arena = nullptr;
    std::vector<uint32_t> leafPrims;
    const Bounds3f* primBounds = nullptr;
};

void* CreateBinNode(RTCThreadLocalAllocator allocator, unsigned int childCount, void*) {
    (void)childCount;
    void* mem = rtcThreadLocalAlloc(allocator, sizeof(BinNode), 16);
    auto* node = new (mem) BinNode();
    node->isLeaf = false;
    return node;
}

void SetBinNodeChildren(void* nodePtr, void** children, unsigned int childCount, void*) {
    auto* node = static_cast<BinNode*>(nodePtr);
    node->left = (childCount > 0) ? static_cast<BinNode*>(children[0]) : nullptr;
    node->right = (childCount > 1) ? static_cast<BinNode*>(children[1]) : nullptr;
}

void SetBinNodeBounds(void* nodePtr, const RTCBounds** bounds, unsigned int childCount, void*) {
    auto* node = static_cast<BinNode*>(nodePtr);
    Bounds3f b;
    for (unsigned int i = 0; i < childCount; ++i) {
        b.Expand(Point3f(bounds[i]->lower_x, bounds[i]->lower_y, bounds[i]->lower_z));
        b.Expand(Point3f(bounds[i]->upper_x, bounds[i]->upper_y, bounds[i]->upper_z));
    }
    node->bounds = b;
}

void* CreateBinLeaf(RTCThreadLocalAllocator allocator, const RTCBuildPrimitive* primitives,
                    size_t primitiveCount, void* userPtr) {
    // Allocate a temporary leaf holding primitive IDs inside Embree's thread-local arena
    struct RawLeaf {
        BinNode node;
        uint32_t primIds[RTC_BUILD_MAX_PRIMITIVES_PER_LEAF]{};
    };
    (void)userPtr;
    void* mem = rtcThreadLocalAlloc(allocator, sizeof(RawLeaf), 16);
    auto* raw = new (mem) RawLeaf();
    raw->node.isLeaf = true;
    raw->node.triCount = static_cast<uint32_t>(primitiveCount);
    Bounds3f b;
    for (size_t i = 0; i < primitiveCount; ++i) {
        raw->primIds[i] = primitives[i].primID;
        b.Expand(Point3f(primitives[i].lower_x, primitives[i].lower_y, primitives[i].lower_z));
        b.Expand(Point3f(primitives[i].upper_x, primitives[i].upper_y, primitives[i].upper_z));
    }
    raw->node.bounds = b;
    return raw;
}

void SplitTrianglePrimitive(const RTCBuildPrimitive* primitive, unsigned int dimension,
                            float position, RTCBounds* leftBounds, RTCBounds* rightBounds,
                            void* userPtr) {
    const auto* mesh = static_cast<const HostTriangleMesh*>(userPtr);
    const TriGeom& tg = mesh->geom[primitive->primID];
    const Point3f verts[3] = {tg.v0, tg.v1, tg.v2};
    const int dim = static_cast<int>(dimension);

    Bounds3f bL;
    Bounds3f bR;
    for (int i = 0; i < 3; ++i) {
        const Point3f& a = verts[i];
        const Point3f& b = verts[(i + 1) % 3];
        float da = a[dim] - position;
        float db = b[dim] - position;
        if (da <= 0.0f) bL.Expand(a);
        if (da >= 0.0f) bR.Expand(a);
        if ((da < 0.0f && db > 0.0f) || (da > 0.0f && db < 0.0f)) {
            float t = da / (da - db);
            Point3f p = a + t * (b - a);
            p[dim] = position;
            bL.Expand(p);
            bR.Expand(p);
        }
    }

    Point3f pMin(primitive->lower_x, primitive->lower_y, primitive->lower_z);
    Point3f pMax(primitive->upper_x, primitive->upper_y, primitive->upper_z);
    bL.pMin = Max(bL.pMin, pMin);
    bL.pMax = Min(bL.pMax, pMax);
    bL.pMax[dim] = std::min(bL.pMax[dim], position);

    bR.pMin = Max(bR.pMin, pMin);
    bR.pMax = Min(bR.pMax, pMax);
    bR.pMin[dim] = std::max(bR.pMin[dim], position);

    if (bL.pMin.x > bL.pMax.x || bL.pMin.y > bL.pMax.y || bL.pMin.z > bL.pMax.z) {
        bL.pMin = pMin;
        bL.pMax = pMax;
        bL.pMax[dim] = position;
    }
    if (bR.pMin.x > bR.pMax.x || bR.pMin.y > bR.pMax.y || bR.pMin.z > bR.pMax.z) {
        bR.pMin = pMin;
        bR.pMax = pMax;
        bR.pMin[dim] = position;
    }

    leftBounds->lower_x = bL.pMin.x;
    leftBounds->lower_y = bL.pMin.y;
    leftBounds->lower_z = bL.pMin.z;
    leftBounds->upper_x = bL.pMax.x;
    leftBounds->upper_y = bL.pMax.y;
    leftBounds->upper_z = bL.pMax.z;

    rightBounds->lower_x = bR.pMin.x;
    rightBounds->lower_y = bR.pMin.y;
    rightBounds->lower_z = bR.pMin.z;
    rightBounds->upper_x = bR.pMax.x;
    rightBounds->upper_y = bR.pMax.y;
    rightBounds->upper_z = bR.pMax.z;
}

// Copy Embree tree into our MemoryArena and split any >3-tri leaf into <=3-tri binary leaves.
BinNode* CloneAndNormalizeTree(void* embreePtr, BuildContext& ctx) {
    auto* src = static_cast<BinNode*>(embreePtr);
    if (src == nullptr) return nullptr;

    if (src->isLeaf) {
        struct RawLeafView {
            BinNode node;
            uint32_t primIds[RTC_BUILD_MAX_PRIMITIVES_PER_LEAF]{};
        };
        auto* raw = static_cast<RawLeafView*>(embreePtr);
        uint32_t count = src->triCount;
        std::vector<uint32_t> prims(raw->primIds, raw->primIds + count);

        auto makeLeaf = [&](uint32_t start, uint32_t len) -> BinNode* {
            auto* leaf = ctx.arena->AllocNew<BinNode>();
            leaf->isLeaf = true;
            leaf->triCount = len;
            leaf->leafTriOffset = static_cast<uint32_t>(ctx.leafPrims.size());
            Bounds3f b;
            for (uint32_t i = 0; i < len; ++i) {
                uint32_t pid = prims[start + i];
                ctx.leafPrims.push_back(pid);
                b.Expand(ctx.primBounds[pid]);
            }
            leaf->bounds = b;
            return leaf;
        };

        auto buildBalanced = [&](auto& self, uint32_t start, uint32_t len) -> BinNode* {
            if (len <= 3) {
                return makeLeaf(start, len);
            }
            uint32_t mid = len / 2;
            auto* node = ctx.arena->AllocNew<BinNode>();
            node->isLeaf = false;
            node->left = self(self, start, mid);
            node->right = self(self, start + mid, len - mid);
            node->triCount = len;
            node->bounds = Union(node->left->bounds, node->right->bounds);
            return node;
        };

        return buildBalanced(buildBalanced, 0, count);
    }

    auto* node = ctx.arena->AllocNew<BinNode>();
    node->isLeaf = false;
    node->left = CloneAndNormalizeTree(src->left, ctx);
    node->right = CloneAndNormalizeTree(src->right, ctx);
    node->bounds = Bounds3f();
    node->triCount = 0;
    if (node->left != nullptr) {
        node->bounds.Expand(node->left->bounds);
        node->triCount += node->left->triCount;
    }
    if (node->right != nullptr) {
        node->bounds.Expand(node->right->bounds);
        node->triCount += node->right->triCount;
    }
    return node;
}

constexpr float kCostNode = 1.0f;
constexpr float kCostTri = 1.0f;

void ComputeCollapseDP(BinNode* u) {
    if (u == nullptr) return;
    if (u->isLeaf) {
        float leafCost = u->bounds.SurfaceArea() * static_cast<float>(u->triCount) * kCostTri;
        for (int i = 1; i <= 7; ++i) {
            u->cost[i] = leafCost;
        }
        u->collapseToLeaf = true;
        return;
    }

    ComputeCollapseDP(u->left);
    ComputeCollapseDP(u->right);

    float area = u->bounds.SurfaceArea();
    float distCost[9]{};
    for (int i = 2; i <= 8; ++i) {
        float best = kInfinity;
        uint8_t bestK = 1;
        int maxK = std::min(7, i - 1);
        for (int k = 1; k <= maxK; ++k) {
            int r = i - k;
            if (r > 7) continue;
            float c = u->left->cost[k] + u->right->cost[r];
            if (c < best) {
                best = c;
                bestK = static_cast<uint8_t>(k);
            }
        }
        distCost[i] = best;
        u->distSplit[i] = bestK;
    }
    u->costDist8 = distCost[8];

    float internalCost = area * kCostNode + distCost[8];
    float leafCost =
        (u->triCount <= 3) ? (area * static_cast<float>(u->triCount) * kCostTri) : kInfinity;

    if (leafCost <= internalCost) {
        u->cost[1] = leafCost;
        u->collapseToLeaf = true;
    } else {
        u->cost[1] = internalCost;
        u->collapseToLeaf = false;
    }

    for (int i = 2; i <= 7; ++i) {
        // Either keep u as 1 slot (cost[1]) or distribute i slots across L and R
        u->cost[i] = std::min(u->cost[1], distCost[i]);
    }
}

struct WideChild {
    BinNode* node = nullptr;
    bool asLeaf = false;
};

void CollectWideChildren(BinNode* u, int slots, std::vector<WideChild>& out) {
    if (u == nullptr) return;
    if (slots == 1) {
        out.push_back({u, u->collapseToLeaf || u->isLeaf});
        return;
    }
    if (u->isLeaf || u->cost[slots] == u->cost[1]) {
        out.push_back({u, u->collapseToLeaf || u->isLeaf});
        return;
    }
    int k = static_cast<int>(u->distSplit[slots]);
    CollectWideChildren(u->left, k, out);
    CollectWideChildren(u->right, slots - k, out);
}

void GatherSubtreePrims(const BinNode* u, const std::vector<uint32_t>& leafPrims,
                        std::vector<uint32_t>& outPrims) {
    if (u == nullptr) return;
    if (u->isLeaf) {
        for (uint32_t i = 0; i < u->triCount; ++i) {
            outPrims.push_back(leafPrims[u->leafTriOffset + i]);
        }
        return;
    }
    GatherSubtreePrims(u->left, leafPrims, outPrims);
    GatherSubtreePrims(u->right, leafPrims, outPrims);
}

void AssignOctantSlots(const Bounds3f& parentBounds, const std::vector<WideChild>& children,
                       std::array<int, 8>& slotToChild) {
    slotToChild.fill(-1);
    Point3f parentCenter = parentBounds.Centroid();
    int n = static_cast<int>(children.size());

    struct PairScore {
        int childIdx;
        int slot;
        float score;
    };
    std::vector<PairScore> pairs;
    pairs.reserve(static_cast<size_t>(n) * 8);

    for (int c = 0; c < n; ++c) {
        Vec3f delta = children[c].node->bounds.Centroid() - parentCenter;
        for (int o = 0; o < 8; ++o) {
            Vec3f dir((o & 1) ? 1.0f : -1.0f, (o & 2) ? 1.0f : -1.0f, (o & 4) ? 1.0f : -1.0f);
            pairs.push_back({c, o, Dot(delta, dir)});
        }
    }

    std::sort(pairs.begin(), pairs.end(),
              [](const PairScore& a, const PairScore& b) { return a.score > b.score; });

    std::array<bool, 8> childUsed{};
    for (const auto& p : pairs) {
        if (!childUsed[p.childIdx] && slotToChild[p.slot] == -1) {
            childUsed[p.childIdx] = true;
            slotToChild[p.slot] = p.childIdx;
        }
    }
}

uint8_t ComputeAxisQuantExponent(float pMin, float pMax) {
    float extent = pMax - pMin;
    if (extent <= 0.0f) {
        return 0;
    }
    double dExtent = static_cast<double>(extent);
    int exp = static_cast<int>(std::ceil(std::log2(dExtent / 255.0)));
    exp = std::clamp(exp, -126, 127);

    // Ensure 255 * scale covers pMax conservatively in FP32
    while (exp < 127) {
        uint32_t bits = static_cast<uint32_t>(exp + 127) << 23;
        float scale = BitsToFloat(bits);
        if (pMin + 255.0f * scale >= pMax) {
            break;
        }
        ++exp;
    }
    return static_cast<uint8_t>(exp + 127);
}

void QuantizeChildBounds(float parentMin, uint8_t biasedExp, float childMin, float childMax,
                         uint8_t& qloOut, uint8_t& qhiOut) {
    if (biasedExp == 0) {
        qloOut = 0;
        qhiOut = 0;
        return;
    }
    float scale = BitsToFloat(static_cast<uint32_t>(biasedExp) << 23);
    double invScale = 1.0 / static_cast<double>(scale);
    int qlo = static_cast<int>(std::floor((static_cast<double>(childMin) - parentMin) * invScale));
    int qhi = static_cast<int>(std::ceil((static_cast<double>(childMax) - parentMin) * invScale));
    qlo = std::clamp(qlo, 0, 255);
    qhi = std::clamp(qhi, 0, 255);

    while (qlo > 0 && parentMin + static_cast<float>(qlo) * scale > childMin) {
        --qlo;
    }
    while (qhi < 255 && parentMin + static_cast<float>(qhi) * scale < childMax) {
        ++qhi;
    }
    qloOut = static_cast<uint8_t>(qlo);
    qhiOut = static_cast<uint8_t>(qhi);
}

template <typename EmitPrimFn>
void CollapseAndPackCWBVH8(BinNode* binRoot, const BuildContext& ctx,
                           std::vector<CWBVHNode>& outNodes, uint32_t& outPrimCount,
                           EmitPrimFn&& emitPrim, uint32_t& outLeafSlots, uint32_t& outMaxDepth) {
    struct QueueItem {
        uint32_t cwbvhIdx = 0;
        uint32_t depth = 0;
        BinNode* binNode = nullptr;
        std::vector<WideChild> forcedChildren;
    };

    std::vector<QueueItem> queue;
    queue.reserve(outNodes.capacity());
    outNodes.emplace_back();

    if (binRoot->isLeaf || binRoot->collapseToLeaf) {
        QueueItem rootItem;
        rootItem.cwbvhIdx = 0;
        rootItem.depth = 0;
        rootItem.binNode = binRoot;
        rootItem.forcedChildren.push_back({binRoot, true});
        queue.push_back(std::move(rootItem));
    } else {
        QueueItem rootItem;
        rootItem.cwbvhIdx = 0;
        rootItem.depth = 0;
        rootItem.binNode = binRoot;
        CollectWideChildren(binRoot->left, static_cast<int>(binRoot->distSplit[8]),
                            rootItem.forcedChildren);
        CollectWideChildren(binRoot->right, 8 - static_cast<int>(binRoot->distSplit[8]),
                            rootItem.forcedChildren);
        queue.push_back(std::move(rootItem));
    }

    std::vector<uint32_t> tmpPrims;
    outLeafSlots = 0;
    outMaxDepth = 0;

    for (size_t qIdx = 0; qIdx < queue.size(); ++qIdx) {
        uint32_t nodeIdx = queue[qIdx].cwbvhIdx;
        uint32_t curDepth = queue[qIdx].depth;
        outMaxDepth = std::max(outMaxDepth, curDepth + 1u);
        std::vector<WideChild> children = std::move(queue[qIdx].forcedChildren);
        if (children.empty()) {
            BinNode* bn = queue[qIdx].binNode;
            int k = static_cast<int>(bn->distSplit[8]);
            CollectWideChildren(bn->left, k, children);
            CollectWideChildren(bn->right, 8 - k, children);
        }

        Bounds3f nodeBounds;
        for (const auto& ch : children) {
            nodeBounds.Expand(ch.node->bounds);
        }

        std::array<int, 8> slotToChild{};
        AssignOctantSlots(nodeBounds, children, slotToChild);

        CWBVHNode node{};
        node.pMin[0] = nodeBounds.pMin.x;
        node.pMin[1] = nodeBounds.pMin.y;
        node.pMin[2] = nodeBounds.pMin.z;
        node.e[0] = ComputeAxisQuantExponent(nodeBounds.pMin.x, nodeBounds.pMax.x);
        node.e[1] = ComputeAxisQuantExponent(nodeBounds.pMin.y, nodeBounds.pMax.y);
        node.e[2] = ComputeAxisQuantExponent(nodeBounds.pMin.z, nodeBounds.pMax.z);
        node.imask = 0;
        node.triBaseIdx = outPrimCount;

        uint32_t internalCount = 0;
        for (int s = 0; s < 8; ++s) {
            int cIdx = slotToChild[s];
            if (cIdx >= 0 && !children[cIdx].asLeaf) {
                ++internalCount;
                node.imask |= static_cast<uint8_t>(1u << s);
            }
        }
        node.childBaseIdx = static_cast<uint32_t>(outNodes.size());
        outNodes.resize(outNodes.size() + internalCount);

        uint32_t nextInternalOffset = 0;
        uint32_t primOffsetInNode = 0;

        for (int s = 0; s < 8; ++s) {
            int cIdx = slotToChild[s];
            if (cIdx < 0) {
                node.meta[s] = 0;
                node.qloX[s] = 0;
                node.qloY[s] = 0;
                node.qloZ[s] = 0;
                node.qhiX[s] = 0;
                node.qhiY[s] = 0;
                node.qhiZ[s] = 0;
                continue;
            }

            const WideChild& ch = children[cIdx];
            const Bounds3f& cb = ch.node->bounds;
            QuantizeChildBounds(node.pMin[0], node.e[0], cb.pMin.x, cb.pMax.x, node.qloX[s],
                                node.qhiX[s]);
            QuantizeChildBounds(node.pMin[1], node.e[1], cb.pMin.y, cb.pMax.y, node.qloY[s],
                                node.qhiY[s]);
            QuantizeChildBounds(node.pMin[2], node.e[2], cb.pMin.z, cb.pMax.z, node.qloZ[s],
                                node.qhiZ[s]);

            if (ch.asLeaf) {
                tmpPrims.clear();
                GatherSubtreePrims(ch.node, ctx.leafPrims, tmpPrims);
                uint32_t k = static_cast<uint32_t>(tmpPrims.size());
                uint32_t unary = (1u << k) - 1u;
                node.meta[s] = static_cast<uint8_t>((unary << 5) | (primOffsetInNode & 0x1Fu));
                for (uint32_t pid : tmpPrims) {
                    emitPrim(pid);
                }
                outPrimCount += k;
                primOffsetInNode += k;
                ++outLeafSlots;
            } else {
                node.meta[s] = static_cast<uint8_t>(0x20u | (24u + nextInternalOffset));
                QueueItem childItem;
                childItem.cwbvhIdx = node.childBaseIdx + nextInternalOffset;
                childItem.depth = curDepth + 1u;
                childItem.binNode = ch.node;
                queue.push_back(std::move(childItem));
                ++nextInternalOffset;
            }
        }

        outNodes[nodeIdx] = node;
    }
}

CWBVHData BuildMeshCWBVH8WithDevice(RTCDevice device, const HostTriangleMesh& mesh,
                                    const std::vector<TriGeomMotion>* triMotion = nullptr) {
    auto t0 = std::chrono::high_resolution_clock::now();
    CWBVHData result;
    if (mesh.geom.empty()) {
        return result;
    }

    const bool hasMotion = (triMotion != nullptr && triMotion->size() == mesh.geom.size());
    RTCBVH rtcBvh = rtcNewBVH(device);
    const uint32_t triCount = static_cast<uint32_t>(mesh.geom.size());
    std::vector<Bounds3f> triBounds(triCount);
    std::vector<RTCBuildPrimitive> prims(static_cast<size_t>(triCount) * 2);
    for (uint32_t i = 0; i < triCount; ++i) {
        const TriGeom& tg = mesh.geom[i];
        Bounds3f b;
        b.Expand(tg.v0);
        b.Expand(tg.v1);
        b.Expand(tg.v2);
        if (hasMotion) {
            const TriGeomMotion& tm = (*triMotion)[i];
            b.Expand(tg.v0 + tm.dv0);
            b.Expand(tg.v1 + tm.dv1);
            b.Expand(tg.v2 + tm.dv2);
        }
        triBounds[i] = b;
        result.worldBounds.Expand(b);
        prims[i].lower_x = b.pMin.x;
        prims[i].lower_y = b.pMin.y;
        prims[i].lower_z = b.pMin.z;
        prims[i].geomID = 0;
        prims[i].upper_x = b.pMax.x;
        prims[i].upper_y = b.pMax.y;
        prims[i].upper_z = b.pMax.z;
        prims[i].primID = i;
    }

    RTCBuildArguments args = rtcDefaultBuildArguments();
    args.byteSize = sizeof(args);
    args.buildQuality = RTC_BUILD_QUALITY_HIGH;
    args.maxBranchingFactor = 2;
    args.maxDepth = 64;
    args.sahBlockSize = 1;
    args.minLeafSize = 1;
    args.maxLeafSize = 3;
    args.traversalCost = kCostNode;
    args.intersectionCost = kCostTri;
    args.bvh = rtcBvh;
    args.primitives = prims.data();
    args.primitiveCount = triCount;
    args.primitiveArrayCapacity = prims.size();
    args.createNode = CreateBinNode;
    args.setNodeChildren = SetBinNodeChildren;
    args.setNodeBounds = SetBinNodeBounds;
    args.createLeaf = CreateBinLeaf;
    args.splitPrimitive = hasMotion ? nullptr : SplitTrianglePrimitive;
    args.userPtr = const_cast<HostTriangleMesh*>(&mesh);

    void* embreeRoot = rtcBuildBVH(&args);

    MemoryArena arena;
    BuildContext ctx;
    ctx.arena = &arena;
    ctx.primBounds = triBounds.data();
    ctx.leafPrims.reserve(triCount);

    BinNode* binRoot = CloneAndNormalizeTree(embreeRoot, ctx);
    rtcReleaseBVH(rtcBvh);

    ComputeCollapseDP(binRoot);

    result.nodes.reserve(triCount);
    result.triGeom.reserve(static_cast<size_t>(triCount) * 2);
    result.triShading.reserve(static_cast<size_t>(triCount) * 2);
    const bool hasExtra =
        (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty());
    if (hasExtra) result.triVertexExtra.reserve(static_cast<size_t>(triCount) * 2);
    if (hasMotion) result.triMotion.reserve(triCount);
    uint32_t outPrimCount = 0;
    uint32_t leafSlotCount = 0;
    uint32_t maxDepth = 0;
    CollapseAndPackCWBVH8(
        binRoot, ctx, result.nodes, outPrimCount,
        [&](uint32_t pid) {
            TriGeom tgOut = mesh.geom[pid];
            tgOut.origTriIdx = pid;
            result.triGeom.push_back(tgOut);
            result.triShading.push_back(mesh.shading[pid]);
            if (hasExtra) result.triVertexExtra.push_back(mesh.vertexExtra[pid]);
            if (hasMotion) result.triMotion.push_back((*triMotion)[pid]);
        },
        leafSlotCount, maxDepth);

    auto t1 = std::chrono::high_resolution_clock::now();
    if (maxDepth > 64u) {
        std::fprintf(stderr, "[CWBVH8] Warning: BLAS/flat BVH depth (%u) exceeds 64-entry stack.\n",
                     maxDepth);
    }
    result.stats.nodeCount = static_cast<uint32_t>(result.nodes.size());
    result.stats.triCount = static_cast<uint32_t>(result.triGeom.size());
    result.stats.leafCount = leafSlotCount;
    result.stats.maxDepth = maxDepth;
    result.stats.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return result;
}

void CopyRowMajor3x4(const Mat4f& m, float dst[12]) {
    for (int i = 0; i < 12; ++i) {
        dst[i] = m.m[i];
    }
}

Bounds3f TransformBounds3D(const Mat4f& m, const Bounds3f& b) {
    Bounds3f out;
    for (int mask = 0; mask < 8; ++mask) {
        Point3f c((mask & 1) ? b.pMax.x : b.pMin.x, (mask & 2) ? b.pMax.y : b.pMin.y,
                  (mask & 4) ? b.pMax.z : b.pMin.z);
        out.Expand(m.TransformPoint(c));
    }
    return out;
}

RTCDevice SharedEmbreeDevice() {
    struct Holder {
        RTCDevice dev = nullptr;
        Holder() : dev(rtcNewDevice(nullptr)) {}
        ~Holder() {
            if (dev != nullptr) rtcReleaseDevice(dev);
        }
    };
    static Holder holder;
    return holder.dev;
}

} // namespace

CWBVHData BuildCWBVH8FromEmbree(const HostTriangleMesh& mesh,
                                const std::vector<TriGeomMotion>* triMotion) {
    if (mesh.geom.empty()) {
        return CWBVHData{};
    }
    return BuildMeshCWBVH8WithDevice(SharedEmbreeDevice(), mesh, triMotion);
}

TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbree(const HostTriangleMesh& staticMesh,
                                                const std::vector<HostTriangleMesh>& blasMeshes,
                                                const std::vector<HostInstanceDesc>& instances,
                                                const std::vector<Mat4f>* instanceEndTransforms) {
    auto t0 = std::chrono::high_resolution_clock::now();
    TwoLevelCWBVHData result;

    RTCDevice device = SharedEmbreeDevice();

    const uint32_t userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    const bool hasStatic = !staticMesh.geom.empty();
    const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);

    std::vector<uint32_t> blasNodeOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);
    std::vector<uint32_t> blasSourceTriCount(totalBlasSlots, 0u);
    bool anyExtra = !staticMesh.vertexExtra.empty();
    for (const auto& bm : blasMeshes) {
        if (!bm.vertexExtra.empty()) {
            anyExtra = true;
            break;
        }
    }

    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        CWBVHData blas = BuildMeshCWBVH8WithDevice(device, mesh);
        const uint32_t nodeOff = static_cast<uint32_t>(result.blasNodes.size());
        const uint32_t triOff = static_cast<uint32_t>(result.triGeom.size());
        blasNodeOffsets[bi] = nodeOff;
        blasTriOffsets[bi] = triOff;
        blasLocalBounds[bi] = blas.worldBounds;
        blasSourceTriCount[bi] = static_cast<uint32_t>(mesh.geom.size());
        result.uniqueTriCount += static_cast<uint32_t>(mesh.geom.size());
        result.blasMaxDepth = std::max(result.blasMaxDepth, blas.stats.maxDepth);

        for (CWBVHNode n : blas.nodes) {
            n.childBaseIdx += nodeOff;
            n.triBaseIdx += triOff;
            result.blasNodes.push_back(n);
        }
        result.triGeom.insert(result.triGeom.end(), blas.triGeom.begin(), blas.triGeom.end());
        result.triShading.insert(result.triShading.end(), blas.triShading.begin(),
                                 blas.triShading.end());
        if (anyExtra) {
            if (blas.triVertexExtra.size() == blas.triShading.size()) {
                result.triVertexExtra.insert(result.triVertexExtra.end(),
                                             blas.triVertexExtra.begin(),
                                             blas.triVertexExtra.end());
            } else {
                TriVertexExtra def{};
                def.vcol0 = 0xFFFFFFFFu;
                def.vcol1 = 0xFFFFFFFFu;
                def.vcol2 = 0xFFFFFFFFu;
                result.triVertexExtra.insert(result.triVertexExtra.end(), blas.triShading.size(),
                                             def);
            }
        }
    }

    std::vector<HostInstanceDesc> allInstances = instances;
    std::vector<Mat4f> allEndTransforms;
    const bool hasInstMotion =
        (instanceEndTransforms != nullptr && instanceEndTransforms->size() == instances.size());
    if (hasInstMotion) {
        allEndTransforms = *instanceEndTransforms;
    }
    if (hasStatic) {
        allInstances.push_back(HostInstanceDesc{userBlasCount, Mat4f::Identity()});
        if (hasInstMotion) allEndTransforms.push_back(Mat4f::Identity());
    }

    result.blasLocalBounds = blasLocalBounds;
    result.blasNodeOffsets = blasNodeOffsets;
    result.blasTriOffsets = blasTriOffsets;
    result.blasSourceTriCounts = blasSourceTriCount;
    result.hasStaticMesh = hasStatic;
    result.userBlasCount = userBlasCount;

    std::vector<GpuInstance> unorderedInsts;
    std::vector<GpuInstanceMotion> unorderedInstMotion;
    std::vector<Bounds3f> instBounds;
    unorderedInsts.reserve(allInstances.size());
    if (hasInstMotion) unorderedInstMotion.reserve(allInstances.size());
    instBounds.reserve(allInstances.size());

    uint64_t effectiveTris = 0;
    for (uint32_t ii = 0; ii < static_cast<uint32_t>(allInstances.size()); ++ii) {
        const HostInstanceDesc& desc = allInstances[ii];
        if (desc.blasIdx >= totalBlasSlots || blasSourceTriCount[desc.blasIdx] == 0u) {
            continue;
        }
        GpuInstance gi{};
        Mat4f inv = desc.objToWorld.Inverse();
        CopyRowMajor3x4(inv, gi.worldToObj);
        CopyRowMajor3x4(desc.objToWorld, gi.objToWorld);
        gi.blasNodeOffset = blasNodeOffsets[desc.blasIdx];
        gi.blasTriOffset = blasTriOffsets[desc.blasIdx];
        gi.flags = (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        gi.instanceId = ii;

        Bounds3f wb = TransformBounds3D(desc.objToWorld, blasLocalBounds[desc.blasIdx]);
        if (hasInstMotion) {
            GpuInstanceMotion gm{};
            const Mat4f& endM = allEndTransforms[ii];
            Mat4f endInv = endM.Inverse();
            CopyRowMajor3x4(endInv, gm.worldToObjEnd);
            CopyRowMajor3x4(endM, gm.objToWorldEnd);
            unorderedInstMotion.push_back(gm);
            wb.Expand(TransformBounds3D(endM, blasLocalBounds[desc.blasIdx]));
        }
        result.worldBounds.Expand(wb);
        instBounds.push_back(wb);
        unorderedInsts.push_back(gi);
        effectiveTris += blasSourceTriCount[desc.blasIdx];
    }

    const uint32_t instCount = static_cast<uint32_t>(unorderedInsts.size());
    if (instCount > 0u) {
        RTCBVH rtcTlas = rtcNewBVH(device);
        std::vector<RTCBuildPrimitive> prims(instCount);
        for (uint32_t i = 0; i < instCount; ++i) {
            const Bounds3f& b = instBounds[i];
            prims[i].lower_x = b.pMin.x;
            prims[i].lower_y = b.pMin.y;
            prims[i].lower_z = b.pMin.z;
            prims[i].geomID = 0;
            prims[i].upper_x = b.pMax.x;
            prims[i].upper_y = b.pMax.y;
            prims[i].upper_z = b.pMax.z;
            prims[i].primID = i;
        }

        RTCBuildArguments args = rtcDefaultBuildArguments();
        args.byteSize = sizeof(args);
        args.buildQuality = RTC_BUILD_QUALITY_HIGH;
        args.maxBranchingFactor = 2;
        args.maxDepth = 64;
        args.sahBlockSize = 1;
        args.minLeafSize = 1;
        args.maxLeafSize = 3;
        args.traversalCost = kCostNode;
        args.intersectionCost = kCostTri;
        args.bvh = rtcTlas;
        args.primitives = prims.data();
        args.primitiveCount = instCount;
        args.primitiveArrayCapacity = prims.size();
        args.createNode = CreateBinNode;
        args.setNodeChildren = SetBinNodeChildren;
        args.setNodeBounds = SetBinNodeBounds;
        args.createLeaf = CreateBinLeaf;
        args.splitPrimitive = nullptr;
        args.userPtr = nullptr;

        void* embreeRoot = rtcBuildBVH(&args);
        MemoryArena arena;
        BuildContext ctx;
        ctx.arena = &arena;
        ctx.primBounds = instBounds.data();
        ctx.leafPrims.reserve(instCount);
        BinNode* binRoot = CloneAndNormalizeTree(embreeRoot, ctx);
        rtcReleaseBVH(rtcTlas);

        ComputeCollapseDP(binRoot);

        result.tlasNodes.reserve(instCount);
        result.instances.reserve(instCount);
        uint32_t outInstCount = 0;
        uint32_t tlasLeaves = 0;
        CollapseAndPackCWBVH8(
            binRoot, ctx, result.tlasNodes, outInstCount,
            [&](uint32_t pid) {
                result.instances.push_back(unorderedInsts[pid]);
                if (hasInstMotion) result.instanceMotion.push_back(unorderedInstMotion[pid]);
            },
            tlasLeaves, result.tlasMaxDepth);
        result.stats.leafCount = tlasLeaves;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    result.instanceCount = static_cast<uint32_t>(result.instances.size());
    result.stats.nodeCount =
        static_cast<uint32_t>(result.tlasNodes.size() + result.blasNodes.size());
    result.stats.triCount = static_cast<uint32_t>(std::min<uint64_t>(effectiveTris, 0xFFFFFFFFull));
    result.stats.maxDepth = result.tlasMaxDepth + result.blasMaxDepth;
    if (result.stats.maxDepth > 64u) {
        std::fprintf(stderr, "[CWBVH8] Warning: Two-level BVH depth (%u) exceeds 64-entry stack.\n",
                     result.stats.maxDepth);
    }
    result.stats.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return result;
}

void CWBVHBackend::BuildAndUpload(const HostTriangleMesh& mesh) {
    UploadPrebuilt(BuildCWBVH8FromEmbree(mesh));
}

void CWBVHBackend::BuildAndUploadWithMotion(const HostTriangleMesh& mesh,
                                            const std::vector<TriGeomMotion>& triMotion) {
    UploadPrebuilt(BuildCWBVH8FromEmbree(mesh, &triMotion));
}

void CWBVHBackend::BuildAndUploadTwoLevel(const HostTriangleMesh& staticMesh,
                                          const std::vector<HostTriangleMesh>& blasMeshes,
                                          const std::vector<HostInstanceDesc>& instances) {
    UploadPrebuiltTwoLevel(BuildTwoLevelCWBVH8FromEmbree(staticMesh, blasMeshes, instances));
}

void CWBVHBackend::BuildAndUploadTwoLevelWithMotion(const HostTriangleMesh& staticMesh,
                                                    const std::vector<HostTriangleMesh>& blasMeshes,
                                                    const std::vector<HostInstanceDesc>& instances,
                                                    const std::vector<Mat4f>& endTransforms) {
    UploadPrebuiltTwoLevel(
        BuildTwoLevelCWBVH8FromEmbree(staticMesh, blasMeshes, instances, &endTransforms));
}

void CWBVHBackend::RefitFlat(const HostTriangleMesh& mesh) {
    if (isTwoLevel_ || hostData_.nodes.empty() || mesh.geom.empty()) return;

    const bool hasExtra =
        (!hostData_.triVertexExtra.empty() && mesh.vertexExtra.size() == mesh.geom.size());
    for (size_t k = 0; k < hostData_.triGeom.size(); ++k) {
        uint32_t src = hostData_.triGeom[k].origTriIdx;
        if (src < mesh.geom.size()) {
            TriGeom tg = mesh.geom[src];
            tg.origTriIdx = src;
            hostData_.triGeom[k] = tg;
            hostData_.triShading[k] = mesh.shading[src];
            if (hasExtra) hostData_.triVertexExtra[k] = mesh.vertexExtra[src];
        }
    }

    std::vector<Bounds3f> nodeBounds(hostData_.nodes.size());
    for (size_t ni = hostData_.nodes.size(); ni-- > 0;) {
        CWBVHNode& node = hostData_.nodes[ni];
        Bounds3f slotBounds[8];
        bool slotValid[8]{};
        Bounds3f parentB;
        uint32_t intRank = 0u;
        for (int s = 0; s < 8; ++s) {
            uint8_t m = node.meta[s];
            if (m == 0) continue;
            slotValid[s] = true;
            if ((node.imask >> s) & 1u) {
                slotBounds[s] = nodeBounds[node.childBaseIdx + intRank];
                ++intRank;
            } else {
                uint32_t unary = static_cast<uint32_t>(m >> 5);
                uint32_t off = static_cast<uint32_t>(m & 0x1Fu);
                uint32_t mask = unary << off;
                while (mask != 0u) {
                    uint32_t bit = 0u;
                    while ((mask & (1u << bit)) == 0u)
                        ++bit;
                    mask &= ~(1u << bit);
                    const TriGeom& tg = hostData_.triGeom[node.triBaseIdx + bit];
                    slotBounds[s].Expand(tg.v0);
                    slotBounds[s].Expand(tg.v1);
                    slotBounds[s].Expand(tg.v2);
                }
            }
            parentB.Expand(slotBounds[s]);
        }

        nodeBounds[ni] = parentB;
        node.pMin[0] = parentB.pMin.x;
        node.pMin[1] = parentB.pMin.y;
        node.pMin[2] = parentB.pMin.z;
        node.e[0] = ComputeAxisQuantExponent(parentB.pMin.x, parentB.pMax.x);
        node.e[1] = ComputeAxisQuantExponent(parentB.pMin.y, parentB.pMax.y);
        node.e[2] = ComputeAxisQuantExponent(parentB.pMin.z, parentB.pMax.z);
        for (int s = 0; s < 8; ++s) {
            if (!slotValid[s]) continue;
            QuantizeChildBounds(node.pMin[0], node.e[0], slotBounds[s].pMin.x, slotBounds[s].pMax.x,
                                node.qloX[s], node.qhiX[s]);
            QuantizeChildBounds(node.pMin[1], node.e[1], slotBounds[s].pMin.y, slotBounds[s].pMax.y,
                                node.qloY[s], node.qhiY[s]);
            QuantizeChildBounds(node.pMin[2], node.e[2], slotBounds[s].pMin.z, slotBounds[s].pMax.z,
                                node.qloZ[s], node.qhiZ[s]);
        }
    }
    worldBounds_ = nodeBounds[0];
    hostData_.worldBounds = nodeBounds[0];
    dNodes_.Upload(hostData_.nodes);
    dTriGeom_.Upload(hostData_.triGeom);
    dTriShading_.Upload(hostData_.triShading);
    if (!hostData_.triVertexExtra.empty()) {
        dTriVertexExtra_.Upload(hostData_.triVertexExtra);
    }
}

void CWBVHBackend::RefitTLAS(const std::vector<HostInstanceDesc>& instances) {
    if (!isTwoLevel_ || twoLevelHostData_.blasLocalBounds.empty()) return;

    std::vector<HostInstanceDesc> allInstances = instances;
    if (twoLevelHostData_.hasStaticMesh) {
        allInstances.push_back(
            HostInstanceDesc{twoLevelHostData_.userBlasCount, Mat4f::Identity()});
    }
    const size_t totalSlots = twoLevelHostData_.blasLocalBounds.size();
    std::vector<GpuInstance> unorderedInsts;
    std::vector<Bounds3f> instBounds;
    Bounds3f wb;
    for (uint32_t ii = 0; ii < static_cast<uint32_t>(allInstances.size()); ++ii) {
        const HostInstanceDesc& desc = allInstances[ii];
        if (desc.blasIdx >= totalSlots ||
            twoLevelHostData_.blasSourceTriCounts[desc.blasIdx] == 0u) {
            continue;
        }
        GpuInstance gi{};
        Mat4f inv = desc.objToWorld.Inverse();
        CopyRowMajor3x4(inv, gi.worldToObj);
        CopyRowMajor3x4(desc.objToWorld, gi.objToWorld);
        gi.blasNodeOffset = twoLevelHostData_.blasNodeOffsets[desc.blasIdx];
        gi.blasTriOffset = twoLevelHostData_.blasTriOffsets[desc.blasIdx];
        gi.flags = (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
        gi.instanceId = ii;

        Bounds3f ib =
            TransformBounds3D(desc.objToWorld, twoLevelHostData_.blasLocalBounds[desc.blasIdx]);
        wb.Expand(ib);
        instBounds.push_back(ib);
        unorderedInsts.push_back(gi);
    }

    twoLevelHostData_.tlasNodes.clear();
    twoLevelHostData_.instances.clear();
    twoLevelHostData_.instanceMotion.clear();
    dInstanceMotion_.Free();

    const uint32_t instCount = static_cast<uint32_t>(unorderedInsts.size());
    if (instCount > 0u) {
        RTCDevice device = SharedEmbreeDevice();
        RTCBVH rtcTlas = rtcNewBVH(device);
        std::vector<RTCBuildPrimitive> prims(instCount);
        for (uint32_t i = 0; i < instCount; ++i) {
            const Bounds3f& b = instBounds[i];
            prims[i].lower_x = b.pMin.x;
            prims[i].lower_y = b.pMin.y;
            prims[i].lower_z = b.pMin.z;
            prims[i].geomID = 0;
            prims[i].upper_x = b.pMax.x;
            prims[i].upper_y = b.pMax.y;
            prims[i].upper_z = b.pMax.z;
            prims[i].primID = i;
        }
        RTCBuildArguments args = rtcDefaultBuildArguments();
        args.byteSize = sizeof(args);
        args.buildQuality = RTC_BUILD_QUALITY_LOW;
        args.maxBranchingFactor = 2;
        args.maxDepth = 64;
        args.sahBlockSize = 1;
        args.minLeafSize = 1;
        args.maxLeafSize = 3;
        args.traversalCost = kCostNode;
        args.intersectionCost = kCostTri;
        args.bvh = rtcTlas;
        args.primitives = prims.data();
        args.primitiveCount = instCount;
        args.primitiveArrayCapacity = prims.size();
        args.createNode = CreateBinNode;
        args.setNodeChildren = SetBinNodeChildren;
        args.setNodeBounds = SetBinNodeBounds;
        args.createLeaf = CreateBinLeaf;
        void* embreeRoot = rtcBuildBVH(&args);
        MemoryArena arena;
        BuildContext ctx;
        ctx.arena = &arena;
        ctx.primBounds = instBounds.data();
        ctx.leafPrims.reserve(instCount);
        BinNode* binRoot = CloneAndNormalizeTree(embreeRoot, ctx);
        rtcReleaseBVH(rtcTlas);
        ComputeCollapseDP(binRoot);
        uint32_t outInstCount = 0;
        uint32_t tlasLeaves = 0;
        CollapseAndPackCWBVH8(
            binRoot, ctx, twoLevelHostData_.tlasNodes, outInstCount,
            [&](uint32_t pid) { twoLevelHostData_.instances.push_back(unorderedInsts[pid]); },
            tlasLeaves, twoLevelHostData_.tlasMaxDepth);
    }
    worldBounds_ = wb;
    twoLevelHostData_.worldBounds = wb;
    instanceCount_ = static_cast<uint32_t>(twoLevelHostData_.instances.size());
    dTlasNodes_.Upload(twoLevelHostData_.tlasNodes);
    dInstances_.Upload(twoLevelHostData_.instances);
}

void CWBVHBackend::UploadPrebuilt(CWBVHData&& data) {
    isTwoLevel_ = false;
    twoLevelHostData_ = TwoLevelCWBVHData{};
    dTlasNodes_.Free();
    dInstances_.Free();
    dInstanceMotion_.Free();

    hostData_ = std::move(data);
    stats_ = hostData_.stats;
    tlasMaxDepth_ = 0;
    blasMaxDepth_ = stats_.maxDepth;
    uniqueTriCount_ = stats_.triCount;
    instanceCount_ = 0;
    worldBounds_ = hostData_.worldBounds;

    dNodes_.Upload(hostData_.nodes);
    dTriGeom_.Upload(hostData_.triGeom);
    dTriShading_.Upload(hostData_.triShading);
    if (!hostData_.triVertexExtra.empty()) {
        dTriVertexExtra_.Upload(hostData_.triVertexExtra);
    } else {
        dTriVertexExtra_.Free();
    }
    if (!hostData_.triMotion.empty()) {
        dTriMotion_.Upload(hostData_.triMotion);
    } else {
        dTriMotion_.Free();
    }
}

void CWBVHBackend::UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data) {
    isTwoLevel_ = true;
    hostData_ = CWBVHData{};
    dTriMotion_.Free();

    twoLevelHostData_ = std::move(data);
    stats_ = twoLevelHostData_.stats;
    tlasMaxDepth_ = twoLevelHostData_.tlasMaxDepth;
    blasMaxDepth_ = twoLevelHostData_.blasMaxDepth;
    uniqueTriCount_ = twoLevelHostData_.uniqueTriCount;
    instanceCount_ = twoLevelHostData_.instanceCount;
    worldBounds_ = twoLevelHostData_.worldBounds;

    dTlasNodes_.Upload(twoLevelHostData_.tlasNodes);
    dInstances_.Upload(twoLevelHostData_.instances);
    if (!twoLevelHostData_.instanceMotion.empty()) {
        dInstanceMotion_.Upload(twoLevelHostData_.instanceMotion);
    } else {
        dInstanceMotion_.Free();
    }
    dNodes_.Upload(twoLevelHostData_.blasNodes);
    dTriGeom_.Upload(twoLevelHostData_.triGeom);
    dTriShading_.Upload(twoLevelHostData_.triShading);
    if (!twoLevelHostData_.triVertexExtra.empty()) {
        dTriVertexExtra_.Upload(twoLevelHostData_.triVertexExtra);
    } else {
        dTriVertexExtra_.Free();
    }
}

} // namespace pbrt
