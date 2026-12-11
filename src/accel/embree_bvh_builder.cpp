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

float BoundsSurfaceArea(const Bounds3f& b) {
    Vec3f d = b.Diagonal();
    if (d.x < 0.0f || d.y < 0.0f || d.z < 0.0f) return 0.0f;
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
}

CWBVHData BuildMeshCWBVH8WithDevice(RTCDevice device, const HostTriangleMesh& mesh,
                                    const FlatMotionBuildDesc& motionDesc = {}) {
    auto t0 = std::chrono::high_resolution_clock::now();
    CWBVHData result;
    if (mesh.geom.empty()) {
        return result;
    }

    const uint32_t triCount = static_cast<uint32_t>(mesh.geom.size());
    const bool hasKeyVerts =
        (motionDesc.triKeyVerts != nullptr && motionDesc.triKeyVerts->size() >= 2u &&
         (*motionDesc.triKeyVerts)[0].size() == static_cast<size_t>(triCount) * 3u);
    const bool hasTriMotion2 =
        (motionDesc.triMotion != nullptr && motionDesc.triMotion->size() == mesh.geom.size());
    const bool hasNormalMotion = (motionDesc.triNormalMotion != nullptr &&
                                  motionDesc.triNormalMotion->size() == mesh.geom.size());
    const bool hasMotion = hasKeyVerts || hasTriMotion2;

    float tStart = motionDesc.timeStart;
    float tEnd = motionDesc.timeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }
    const float tSpan = std::max(1e-8f, tEnd - tStart);

    auto evalKeyTriAtTime = [&](uint32_t triIdx, float t, Vec3f* out0, Vec3f* out1, Vec3f* out2) {
        const auto& keys = *motionDesc.triKeyVerts;
        const uint32_t numKeys = static_cast<uint32_t>(keys.size());
        float uNorm = Clamp((t - tStart) / tSpan, 0.0f, 1.0f);
        float uScaled = uNorm * static_cast<float>(numKeys - 1u);
        uint32_t k0 = static_cast<uint32_t>(uScaled);
        if (k0 >= numKeys - 1u) k0 = numKeys - 2u;
        uint32_t k1 = k0 + 1u;
        float frac = Clamp(uScaled - static_cast<float>(k0), 0.0f, 1.0f);
        size_t base = static_cast<size_t>(triIdx) * 3u;
        *out0 = Lerp(frac, keys[k0][base + 0u], keys[k1][base + 0u]);
        *out1 = Lerp(frac, keys[k0][base + 1u], keys[k1][base + 1u]);
        *out2 = Lerp(frac, keys[k0][base + 2u], keys[k1][base + 2u]);
    };

    auto evalTriBounds = [&](uint32_t i, float tA, float tB) -> Bounds3f {
        Bounds3f b;
        if (hasKeyVerts) {
            const auto& keys = *motionDesc.triKeyVerts;
            const uint32_t numKeys = static_cast<uint32_t>(keys.size());
            Vec3f a0, a1, a2, b0, b1, b2;
            evalKeyTriAtTime(i, tA, &a0, &a1, &a2);
            evalKeyTriAtTime(i, tB, &b0, &b1, &b2);
            b.Expand(a0);
            b.Expand(a1);
            b.Expand(a2);
            b.Expand(b0);
            b.Expand(b1);
            b.Expand(b2);
            for (uint32_t k = 0u; k < numKeys; ++k) {
                float tk =
                    tStart + (static_cast<float>(k) / static_cast<float>(numKeys - 1u)) * tSpan;
                if (tk > tA && tk < tB) {
                    size_t base = static_cast<size_t>(i) * 3u;
                    b.Expand(keys[k][base + 0u]);
                    b.Expand(keys[k][base + 1u]);
                    b.Expand(keys[k][base + 2u]);
                }
            }
        } else {
            const TriGeom& tg = mesh.geom[i];
            if (hasTriMotion2) {
                const TriGeomMotion& tm = (*motionDesc.triMotion)[i];
                float uA = Clamp((tA - tStart) / tSpan, 0.0f, 1.0f);
                float uB = Clamp((tB - tStart) / tSpan, 0.0f, 1.0f);
                b.Expand(tg.v0 + tm.dv0 * uA);
                b.Expand(tg.v1 + tm.dv1 * uA);
                b.Expand(tg.v2 + tm.dv2 * uA);
                b.Expand(tg.v0 + tm.dv0 * uB);
                b.Expand(tg.v1 + tm.dv1 * uB);
                b.Expand(tg.v2 + tm.dv2 * uB);
            } else {
                b.Expand(tg.v0);
                b.Expand(tg.v1);
                b.Expand(tg.v2);
            }
        }
        return b;
    };

    uint32_t binCount = 1u;
    if (hasMotion && motionDesc.allowTemporalSplits && triCount <= 500000u) {
        std::vector<uint8_t> triMoves(triCount, 0u);
        double unionAllArea = 0.0;
        double unionMovArea = 0.0;
        for (uint32_t i = 0; i < triCount; ++i) {
            Bounds3f ub = evalTriBounds(i, tStart, tEnd);
            double sa = static_cast<double>(BoundsSurfaceArea(ub));
            unionAllArea += sa;
            bool moved = false;
            if (hasKeyVerts) {
                const auto& keys = *motionDesc.triKeyVerts;
                size_t base = static_cast<size_t>(i) * 3u;
                for (size_t k = 1; k < keys.size(); ++k) {
                    if (LengthSquared(keys[k][base + 0u] - keys[0][base + 0u]) > 1e-10f ||
                        LengthSquared(keys[k][base + 1u] - keys[0][base + 1u]) > 1e-10f ||
                        LengthSquared(keys[k][base + 2u] - keys[0][base + 2u]) > 1e-10f) {
                        moved = true;
                        break;
                    }
                }
            } else if (hasTriMotion2) {
                const TriGeomMotion& tm = (*motionDesc.triMotion)[i];
                moved = (LengthSquared(tm.dv0) + LengthSquared(tm.dv1) + LengthSquared(tm.dv2)) >
                        1e-10f;
            }
            if (moved) {
                triMoves[i] = 1u;
                unionMovArea += sa;
            }
        }

        auto evalAvgBinArea = [&](uint32_t B, double* avgAllOut, double* avgMovOut) {
            double sumMov = 0.0;
            for (uint32_t b = 0u; b < B; ++b) {
                float tA = tStart + (static_cast<float>(b) / static_cast<float>(B)) * tSpan;
                float tB = tStart + (static_cast<float>(b + 1u) / static_cast<float>(B)) * tSpan;
                for (uint32_t i = 0; i < triCount; ++i) {
                    if (triMoves[i] == 0u) continue;
                    double sa = static_cast<double>(BoundsSurfaceArea(evalTriBounds(i, tA, tB)));
                    sumMov += sa;
                }
            }
            double staticArea = unionAllArea - unionMovArea;
            *avgMovOut = sumMov / static_cast<double>(B);
            *avgAllOut = staticArea + *avgMovOut;
        };

        if (unionMovArea > 1e-6) {
            if (triCount <= 100000u) {
                double avgAll4 = 0.0;
                double avgMov4 = 0.0;
                evalAvgBinArea(4u, &avgAll4, &avgMov4);
                if (unionAllArea > 1.25 * avgAll4 || unionMovArea > 1.35 * avgMov4) {
                    binCount = 4u;
                    if (triCount <= 25000u) {
                        double avgAll8 = 0.0;
                        double avgMov8 = 0.0;
                        evalAvgBinArea(8u, &avgAll8, &avgMov8);
                        if (avgMov4 > 1.25 * avgMov8) {
                            binCount = 8u;
                        }
                    }
                }
            } else {
                double avgAll2 = 0.0;
                double avgMov2 = 0.0;
                evalAvgBinArea(2u, &avgAll2, &avgMov2);
                if (unionAllArea > 1.25 * avgAll2 || unionMovArea > 1.35 * avgMov2) {
                    binCount = 2u;
                }
            }
        }
    }

    const bool hasExtra =
        (mesh.vertexExtra.size() == mesh.geom.size() && !mesh.vertexExtra.empty());
    result.origTriCount = triCount;
    result.temporalBinCount = binCount;
    result.timeStart = tStart;
    result.timeEnd = tEnd;
    result.nodes.reserve(static_cast<size_t>(triCount) * binCount);
    result.triGeom.reserve(static_cast<size_t>(triCount) * (hasMotion ? binCount : 2u));
    result.triShading.reserve(static_cast<size_t>(triCount) * (hasMotion ? binCount : 2u));
    if (hasExtra) result.triVertexExtra.reserve(static_cast<size_t>(triCount) * binCount);
    if (hasTriMotion2) result.triMotion.reserve(static_cast<size_t>(triCount) * binCount);
    if (hasNormalMotion) result.triNormalMotion.reserve(static_cast<size_t>(triCount) * binCount);

    uint32_t totalLeafSlots = 0u;
    uint32_t maxDepth = 0u;
    std::vector<Bounds3f> triBounds(triCount);
    std::vector<RTCBuildPrimitive> prims(static_cast<size_t>(triCount) * 2u);

    for (uint32_t bin = 0u; bin < binCount; ++bin) {
        float tA = tStart + (static_cast<float>(bin) / static_cast<float>(binCount)) * tSpan;
        float tB = tStart + (static_cast<float>(bin + 1u) / static_cast<float>(binCount)) * tSpan;

        for (uint32_t i = 0; i < triCount; ++i) {
            Bounds3f b = evalTriBounds(i, tA, tB);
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

        RTCBVH rtcBvh = rtcNewBVH(device);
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

        const uint32_t nodeOff = static_cast<uint32_t>(result.nodes.size());
        const uint32_t triOff = static_cast<uint32_t>(result.triGeom.size());
        result.temporalRootNodes[bin] = nodeOff;

        std::vector<CWBVHNode> binNodes;
        binNodes.reserve(triCount);
        uint32_t outPrimCount = 0u;
        uint32_t binLeafSlots = 0u;
        uint32_t binMaxDepth = 0u;
        CollapseAndPackCWBVH8(
            binRoot, ctx, binNodes, outPrimCount,
            [&](uint32_t pid) {
                TriGeom tgOut = mesh.geom[pid];
                tgOut.origTriIdx = pid;
                result.triGeom.push_back(tgOut);
                result.triShading.push_back(mesh.shading[pid]);
                if (hasExtra) result.triVertexExtra.push_back(mesh.vertexExtra[pid]);
                if (hasTriMotion2) result.triMotion.push_back((*motionDesc.triMotion)[pid]);
                if (hasNormalMotion) {
                    result.triNormalMotion.push_back((*motionDesc.triNormalMotion)[pid]);
                }
            },
            binLeafSlots, binMaxDepth);

        for (CWBVHNode n : binNodes) {
            n.childBaseIdx += nodeOff;
            n.triBaseIdx += triOff;
            result.nodes.push_back(n);
        }
        totalLeafSlots += binLeafSlots;
        maxDepth = std::max(maxDepth, binMaxDepth);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    if (maxDepth > 64u) {
        std::fprintf(stderr, "[CWBVH8] Warning: BLAS/flat BVH depth (%u) exceeds 64-entry stack.\n",
                     maxDepth);
    }
    result.stats.nodeCount = static_cast<uint32_t>(result.nodes.size());
    result.stats.triCount = static_cast<uint32_t>(result.triGeom.size());
    result.stats.leafCount = totalLeafSlots;
    result.stats.maxDepth = maxDepth;
    result.stats.buildTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return result;
}

void CopyRowMajor3x4(const Mat4f& m, float dst[12]) {
    for (int i = 0; i < 12; ++i) {
        dst[i] = m.m[i];
    }
}

uint32_t PackGpuInstanceFlags(const HostInstanceDesc& desc) {
    uint32_t flags =
        (desc.objToWorld.Determinant3x3() < 0.0f) ? kInstFlagFlipWinding : kInstFlagNone;
    if (desc.materialOverride != kNoMaterialOverride) {
        flags |= kInstFlagHasMatOverride;
    }
    if (desc.forceAlphaTest) {
        flags |= kInstFlagForceAlphaTest;
    }
    if (desc.visibilityMask != kVisAll) {
        flags |= PackInstanceVisMask(desc.visibilityMask);
    }
    return flags;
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
    FlatMotionBuildDesc desc{};
    desc.triMotion = triMotion;
    return BuildCWBVH8FromEmbreeMotion(mesh, desc);
}

CWBVHData BuildCWBVH8FromEmbreeMotion(const HostTriangleMesh& mesh,
                                      const FlatMotionBuildDesc& motionDesc) {
    if (mesh.geom.empty()) {
        return CWBVHData{};
    }
    return BuildMeshCWBVH8WithDevice(SharedEmbreeDevice(), mesh, motionDesc);
}

TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbree(const HostTriangleMesh& staticMesh,
                                                const std::vector<HostTriangleMesh>& blasMeshes,
                                                const std::vector<HostInstanceDesc>& instances,
                                                const std::vector<Mat4f>* instanceEndTransforms) {
    TwoLevelMotionBuildDesc desc{};
    desc.instanceEndTransforms = instanceEndTransforms;
    return BuildTwoLevelCWBVH8FromEmbreeMotion(staticMesh, blasMeshes, instances, desc);
}

TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbreeMotion(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc) {
    auto t0 = std::chrono::high_resolution_clock::now();
    TwoLevelCWBVHData result;

    RTCDevice device = SharedEmbreeDevice();

    const uint32_t userBlasCount = static_cast<uint32_t>(blasMeshes.size());
    const bool hasStatic = !staticMesh.geom.empty();
    const uint32_t totalBlasSlots = userBlasCount + (hasStatic ? 1u : 0u);

    float tStart = motionDesc.timeStart;
    float tEnd = motionDesc.timeEnd;
    if (tEnd <= tStart) {
        tStart = 0.0f;
        tEnd = 1.0f;
    }
    const float tSpan = std::max(1e-8f, tEnd - tStart);

    std::vector<uint32_t> blasNodeOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);
    std::vector<uint32_t> blasSourceTriCount(totalBlasSlots, 0u);
    bool anyExtra = !staticMesh.vertexExtra.empty();
    bool anyBlasTriMotion = false;
    bool anyBlasNormalMotion = false;
    for (uint32_t bi = 0u; bi < userBlasCount; ++bi) {
        if (!blasMeshes[bi].vertexExtra.empty()) anyExtra = true;
        if (motionDesc.blasTriMotion != nullptr && bi < motionDesc.blasTriMotion->size() &&
            (*motionDesc.blasTriMotion)[bi].size() == blasMeshes[bi].geom.size() &&
            !blasMeshes[bi].geom.empty()) {
            anyBlasTriMotion = true;
        }
        if (motionDesc.blasTriNormalMotion != nullptr &&
            bi < motionDesc.blasTriNormalMotion->size() &&
            (*motionDesc.blasTriNormalMotion)[bi].size() == blasMeshes[bi].geom.size() &&
            !blasMeshes[bi].geom.empty()) {
            anyBlasNormalMotion = true;
        }
    }

    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        FlatMotionBuildDesc blasMotion{};
        blasMotion.timeStart = tStart;
        blasMotion.timeEnd = tEnd;
        blasMotion.allowTemporalSplits = false;
        if (bi < userBlasCount && motionDesc.blasTriMotion != nullptr &&
            bi < motionDesc.blasTriMotion->size() &&
            (*motionDesc.blasTriMotion)[bi].size() == mesh.geom.size()) {
            blasMotion.triMotion = &(*motionDesc.blasTriMotion)[bi];
        }
        if (bi < userBlasCount && motionDesc.blasTriNormalMotion != nullptr &&
            bi < motionDesc.blasTriNormalMotion->size() &&
            (*motionDesc.blasTriNormalMotion)[bi].size() == mesh.geom.size()) {
            blasMotion.triNormalMotion = &(*motionDesc.blasTriNormalMotion)[bi];
        }

        CWBVHData blas = BuildMeshCWBVH8WithDevice(device, mesh, blasMotion);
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
        if (anyBlasTriMotion) {
            if (blas.triMotion.size() == blas.triGeom.size()) {
                result.triMotion.insert(result.triMotion.end(), blas.triMotion.begin(),
                                        blas.triMotion.end());
            } else {
                result.triMotion.insert(result.triMotion.end(), blas.triGeom.size(),
                                        TriGeomMotion{});
            }
        }
        if (anyBlasNormalMotion) {
            if (blas.triNormalMotion.size() == blas.triGeom.size()) {
                result.triNormalMotion.insert(result.triNormalMotion.end(),
                                              blas.triNormalMotion.begin(),
                                              blas.triNormalMotion.end());
            } else {
                result.triNormalMotion.insert(result.triNormalMotion.end(), blas.triGeom.size(),
                                              TriNormalMotion{});
            }
        }
    }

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

    result.blasLocalBounds = blasLocalBounds;
    result.blasNodeOffsets = blasNodeOffsets;
    result.blasTriOffsets = blasTriOffsets;
    result.blasSourceTriCounts = blasSourceTriCount;
    result.hasStaticMesh = hasStatic;
    result.hasBlasTriMotion = anyBlasTriMotion || anyBlasNormalMotion;
    result.userBlasCount = userBlasCount;
    result.timeStart = tStart;
    result.timeEnd = tEnd;

    std::vector<GpuInstance> unorderedInsts;
    std::vector<AnimatedTransform> unorderedAnim;
    std::vector<uint32_t> unorderedBlasIdx;
    unorderedInsts.reserve(allInstances.size());
    unorderedAnim.reserve(allInstances.size());
    unorderedBlasIdx.reserve(allInstances.size());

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
        gi.flags = PackGpuInstanceFlags(desc);
        gi.instanceId = ii;

        AnimatedTransform at;
        if (hasKeyInstMotion && ii < instances.size()) {
            const auto& keyList = *motionDesc.instanceKeyTransforms;
            std::vector<Mat4f> mats(keyList.size());
            for (size_t k = 0; k < keyList.size(); ++k) {
                mats[k] = (ii < keyList[k].size()) ? keyList[k][ii] : desc.objToWorld;
            }
            at = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
        } else if (hasEndInstMotion && ii < instances.size()) {
            std::vector<Mat4f> mats = {desc.objToWorld, (*motionDesc.instanceEndTransforms)[ii]};
            at = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
        } else {
            std::vector<Mat4f> mats = {desc.objToWorld};
            at = AnimatedTransform::FromMatrices(mats, tStart, tEnd);
        }

        unorderedInsts.push_back(gi);
        unorderedAnim.push_back(std::move(at));
        unorderedBlasIdx.push_back(desc.blasIdx);
        effectiveTris += blasSourceTriCount[desc.blasIdx];
    }

    const uint32_t instCount = static_cast<uint32_t>(unorderedInsts.size());

    uint32_t binCount = 1u;
    if (instCount > 0u && hasInstMotion && motionDesc.allowTemporalSplits) {
        std::vector<uint8_t> instMoves(instCount, 0u);
        double unionAllArea = 0.0;
        double unionMovArea = 0.0;
        for (uint32_t i = 0; i < instCount; ++i) {
            Bounds3f ub =
                unorderedAnim[i].MotionBounds(blasLocalBounds[unorderedBlasIdx[i]], tStart, tEnd);
            double sa = static_cast<double>(BoundsSurfaceArea(ub));
            unionAllArea += sa;
            if (unorderedAnim[i].HasMotion()) {
                instMoves[i] = 1u;
                unionMovArea += sa;
            }
        }
        auto evalAvgInstArea = [&](uint32_t B, double* avgAllOut, double* avgMovOut) {
            double sumMov = 0.0;
            for (uint32_t b = 0u; b < B; ++b) {
                float tA = tStart + (static_cast<float>(b) / static_cast<float>(B)) * tSpan;
                float tB = tStart + (static_cast<float>(b + 1u) / static_cast<float>(B)) * tSpan;
                for (uint32_t i = 0; i < instCount; ++i) {
                    if (instMoves[i] == 0u) continue;
                    Bounds3f bb =
                        unorderedAnim[i].MotionBounds(blasLocalBounds[unorderedBlasIdx[i]], tA, tB);
                    sumMov += static_cast<double>(BoundsSurfaceArea(bb));
                }
            }
            double staticArea = unionAllArea - unionMovArea;
            *avgMovOut = sumMov / static_cast<double>(B);
            *avgAllOut = staticArea + *avgMovOut;
        };

        if (unionMovArea > 1e-6) {
            double avgAll4 = 0.0;
            double avgMov4 = 0.0;
            evalAvgInstArea(4u, &avgAll4, &avgMov4);
            if (unionAllArea > 1.25 * avgAll4 || unionMovArea > 1.35 * avgMov4) {
                binCount = 4u;
                double avgAll8 = 0.0;
                double avgMov8 = 0.0;
                evalAvgInstArea(8u, &avgAll8, &avgMov8);
                if (avgMov4 > 1.25 * avgMov8) {
                    binCount = 8u;
                }
            } else {
                double avgAll2 = 0.0;
                double avgMov2 = 0.0;
                evalAvgInstArea(2u, &avgAll2, &avgMov2);
                if (unionAllArea > 1.25 * avgAll2 || unionMovArea > 1.35 * avgMov2) {
                    binCount = 2u;
                }
            }
        }
    }

    result.temporalBinCount = binCount;
    if (instCount > 0u) {
        result.tlasNodes.reserve(static_cast<size_t>(instCount) * binCount);
        result.instances.reserve(static_cast<size_t>(instCount) * binCount);
        std::vector<Bounds3f> instBounds(instCount);
        std::vector<RTCBuildPrimitive> prims(instCount);
        uint32_t totalLeaves = 0u;

        for (uint32_t bin = 0u; bin < binCount; ++bin) {
            float tA = tStart + (static_cast<float>(bin) / static_cast<float>(binCount)) * tSpan;
            float tB =
                tStart + (static_cast<float>(bin + 1u) / static_cast<float>(binCount)) * tSpan;
            for (uint32_t i = 0; i < instCount; ++i) {
                Bounds3f b =
                    unorderedAnim[i].MotionBounds(blasLocalBounds[unorderedBlasIdx[i]], tA, tB);
                instBounds[i] = b;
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

            RTCBVH rtcTlas = rtcNewBVH(device);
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

            const uint32_t nodeOff = static_cast<uint32_t>(result.tlasNodes.size());
            const uint32_t instOff = static_cast<uint32_t>(result.instances.size());
            result.temporalRootNodes[bin] = nodeOff;

            std::vector<CWBVHNode> binNodes;
            binNodes.reserve(instCount);
            uint32_t outInstCount = 0u;
            uint32_t tlasLeaves = 0u;
            uint32_t binMaxDepth = 0u;
            CollapseAndPackCWBVH8(
                binRoot, ctx, binNodes, outInstCount,
                [&](uint32_t pid) { result.instances.push_back(unorderedInsts[pid]); }, tlasLeaves,
                binMaxDepth);

            for (CWBVHNode n : binNodes) {
                n.childBaseIdx += nodeOff;
                n.triBaseIdx += instOff;
                result.tlasNodes.push_back(n);
            }
            totalLeaves += tlasLeaves;
            result.tlasMaxDepth = std::max(result.tlasMaxDepth, binMaxDepth);
        }
        result.stats.leafCount = totalLeaves;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    result.instanceCount = instCount;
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

void CWBVHBackend::BuildAndUploadWithMotionDesc(const HostTriangleMesh& mesh,
                                                const FlatMotionBuildDesc& motionDesc) {
    UploadPrebuilt(BuildCWBVH8FromEmbreeMotion(mesh, motionDesc));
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

void CWBVHBackend::BuildAndUploadTwoLevelWithMotionDesc(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc) {
    UploadPrebuiltTwoLevel(
        BuildTwoLevelCWBVH8FromEmbreeMotion(staticMesh, blasMeshes, instances, motionDesc));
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
    hostData_.temporalBinCount = 1u;
    for (uint32_t& r : hostData_.temporalRootNodes) {
        r = 0u;
    }
    hostData_.triMotion.clear();
    hostData_.triNormalMotion.clear();
    dTriMotion_.Free();
    dTriNormalMotion_.Free();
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
        gi.flags = PackGpuInstanceFlags(desc);
        gi.instanceId = ii;

        Bounds3f ib =
            TransformBounds3D(desc.objToWorld, twoLevelHostData_.blasLocalBounds[desc.blasIdx]);
        wb.Expand(ib);
        instBounds.push_back(ib);
        unorderedInsts.push_back(gi);
    }

    twoLevelHostData_.tlasNodes.clear();
    twoLevelHostData_.instances.clear();
    twoLevelHostData_.temporalBinCount = 1u;
    for (uint32_t& r : twoLevelHostData_.temporalRootNodes) {
        r = 0u;
    }
    twoLevelHostData_.hasBlasTriMotion = false;
    twoLevelHostData_.triMotion.clear();
    twoLevelHostData_.triNormalMotion.clear();
    dTriMotion_.Free();
    dTriNormalMotion_.Free();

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
    refitLinksValid_ = false;
    twoLevelHostData_ = TwoLevelCWBVHData{};
    dTlasNodes_.Free();
    dInstances_.Free();

    hostData_ = std::move(data);
    stats_ = hostData_.stats;
    tlasMaxDepth_ = 0;
    blasMaxDepth_ = stats_.maxDepth;
    uniqueTriCount_ = (hostData_.origTriCount > 0u) ? hostData_.origTriCount : stats_.triCount;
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
    if (!hostData_.triNormalMotion.empty()) {
        dTriNormalMotion_.Upload(hostData_.triNormalMotion);
    } else {
        dTriNormalMotion_.Free();
    }
}

void CWBVHBackend::UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data) {
    isTwoLevel_ = true;
    refitLinksValid_ = false;
    hostData_ = CWBVHData{};

    twoLevelHostData_ = std::move(data);
    stats_ = twoLevelHostData_.stats;
    tlasMaxDepth_ = twoLevelHostData_.tlasMaxDepth;
    blasMaxDepth_ = twoLevelHostData_.blasMaxDepth;
    uniqueTriCount_ = twoLevelHostData_.uniqueTriCount;
    instanceCount_ = twoLevelHostData_.instanceCount;
    worldBounds_ = twoLevelHostData_.worldBounds;

    dTlasNodes_.Upload(twoLevelHostData_.tlasNodes);
    dInstances_.Upload(twoLevelHostData_.instances);
    dNodes_.Upload(twoLevelHostData_.blasNodes);
    dTriGeom_.Upload(twoLevelHostData_.triGeom);
    dTriShading_.Upload(twoLevelHostData_.triShading);
    if (!twoLevelHostData_.triVertexExtra.empty()) {
        dTriVertexExtra_.Upload(twoLevelHostData_.triVertexExtra);
    } else {
        dTriVertexExtra_.Free();
    }
    if (!twoLevelHostData_.triMotion.empty()) {
        dTriMotion_.Upload(twoLevelHostData_.triMotion);
    } else {
        dTriMotion_.Free();
    }
    if (!twoLevelHostData_.triNormalMotion.empty()) {
        dTriNormalMotion_.Upload(twoLevelHostData_.triNormalMotion);
    } else {
        dTriNormalMotion_.Free();
    }
}

} // namespace pbrt
