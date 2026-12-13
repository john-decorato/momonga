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

void SetCWBVHNodeHeaderBounds(CWBVHNode& node, const Bounds3f& bounds) {
    node.pMin[0] = bounds.pMin.x;
    node.pMin[1] = bounds.pMin.y;
    node.pMin[2] = bounds.pMin.z;
    node.e[0] = ComputeAxisQuantExponent(bounds.pMin.x, bounds.pMax.x);
    node.e[1] = ComputeAxisQuantExponent(bounds.pMin.y, bounds.pMax.y);
    node.e[2] = ComputeAxisQuantExponent(bounds.pMin.z, bounds.pMax.z);
}

void QuantizeCWBVHSlotBounds(CWBVHNode& node, int s, const Bounds3f& cb) {
    QuantizeChildBounds(node.pMin[0], node.e[0], cb.pMin.x, cb.pMax.x, node.qloX[s], node.qhiX[s]);
    QuantizeChildBounds(node.pMin[1], node.e[1], cb.pMin.y, cb.pMax.y, node.qloY[s], node.qhiY[s]);
    QuantizeChildBounds(node.pMin[2], node.e[2], cb.pMin.z, cb.pMax.z, node.qloZ[s], node.qhiZ[s]);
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
        SetCWBVHNodeHeaderBounds(node, nodeBounds);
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
            QuantizeCWBVHSlotBounds(node, s, ch.node->bounds);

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

struct ScopedRtcBvh {
    RTCBVH handle = nullptr;
    explicit ScopedRtcBvh(RTCDevice device) : handle(rtcNewBVH(device)) {}
    ~ScopedRtcBvh() {
        if (handle != nullptr) rtcReleaseBVH(handle);
    }
    ScopedRtcBvh(const ScopedRtcBvh&) = delete;
    ScopedRtcBvh& operator=(const ScopedRtcBvh&) = delete;
};

template <typename EmitPrimFn>
void BuildAndPackCWBVH8FromBounds(RTCDevice device, const std::vector<Bounds3f>& primBounds,
                                  RTCBuildQuality quality, RTCSplitPrimitiveFunction splitFn,
                                  void* userPtr, std::vector<RTCBuildPrimitive>& primScratch,
                                  std::vector<CWBVHNode>& outNodes, uint32_t primBaseOffset,
                                  EmitPrimFn&& emitPrim, uint32_t& outLeafSlots,
                                  uint32_t& outMaxDepth) {
    const uint32_t primCount = static_cast<uint32_t>(primBounds.size());
    const size_t reqCap = (splitFn != nullptr) ? (static_cast<size_t>(primCount) * 2u) : primCount;
    if (primScratch.size() < reqCap) {
        primScratch.resize(reqCap);
    }
    for (uint32_t i = 0u; i < primCount; ++i) {
        const Bounds3f& b = primBounds[i];
        primScratch[i].lower_x = b.pMin.x;
        primScratch[i].lower_y = b.pMin.y;
        primScratch[i].lower_z = b.pMin.z;
        primScratch[i].geomID = 0u;
        primScratch[i].upper_x = b.pMax.x;
        primScratch[i].upper_y = b.pMax.y;
        primScratch[i].upper_z = b.pMax.z;
        primScratch[i].primID = i;
    }

    MemoryArena arena;
    BuildContext ctx;
    ctx.arena = &arena;
    ctx.primBounds = primBounds.data();
    ctx.leafPrims.reserve(primCount);

    BinNode* binRoot = nullptr;
    {
        ScopedRtcBvh rtcBvh(device);
        RTCBuildArguments args = rtcDefaultBuildArguments();
        args.byteSize = sizeof(args);
        args.buildQuality = quality;
        args.maxBranchingFactor = 2;
        args.maxDepth = 64;
        args.sahBlockSize = 1;
        args.minLeafSize = 1;
        args.maxLeafSize = 3;
        args.traversalCost = kCostNode;
        args.intersectionCost = kCostTri;
        args.bvh = rtcBvh.handle;
        args.primitives = primScratch.data();
        args.primitiveCount = primCount;
        args.primitiveArrayCapacity = reqCap;
        args.createNode = CreateBinNode;
        args.setNodeChildren = SetBinNodeChildren;
        args.setNodeBounds = SetBinNodeBounds;
        args.createLeaf = CreateBinLeaf;
        args.splitPrimitive = splitFn;
        args.userPtr = userPtr;

        void* embreeRoot = rtcBuildBVH(&args);
        binRoot = CloneAndNormalizeTree(embreeRoot, ctx);
    }

    ComputeCollapseDP(binRoot);

    uint32_t outPrimCount = 0u;
    const uint32_t nodeOff = static_cast<uint32_t>(outNodes.size());
    if (nodeOff == 0u && primBaseOffset == 0u) {
        CollapseAndPackCWBVH8(binRoot, ctx, outNodes, outPrimCount,
                              std::forward<EmitPrimFn>(emitPrim), outLeafSlots, outMaxDepth);
        return;
    }

    std::vector<CWBVHNode> binNodes;
    binNodes.reserve(primCount);
    CollapseAndPackCWBVH8(binRoot, ctx, binNodes, outPrimCount, std::forward<EmitPrimFn>(emitPrim),
                          outLeafSlots, outMaxDepth);
    for (CWBVHNode n : binNodes) {
        n.childBaseIdx += nodeOff;
        n.triBaseIdx += primBaseOffset;
        outNodes.push_back(n);
    }
}

template <typename IsMovingFn, typename EvalBoundsFn>
uint32_t SelectTemporalBinCount(uint32_t count, float tStart, float tSpan, bool allow4, bool allow8,
                                bool fallback2OnFail4, IsMovingFn&& isMoving,
                                EvalBoundsFn&& evalBounds) {
    const float tEnd = tStart + tSpan;
    std::vector<uint8_t> moves(count, 0u);
    double unionAllArea = 0.0;
    double unionMovArea = 0.0;
    for (uint32_t i = 0u; i < count; ++i) {
        double sa = static_cast<double>(evalBounds(i, tStart, tEnd).SurfaceArea());
        unionAllArea += sa;
        if (isMoving(i)) {
            moves[i] = 1u;
            unionMovArea += sa;
        }
    }
    if (unionMovArea <= 1e-6) {
        return 1u;
    }

    auto evalAvgBinArea = [&](uint32_t B, double* avgAllOut, double* avgMovOut) {
        double sumMov = 0.0;
        for (uint32_t b = 0u; b < B; ++b) {
            float tA = tStart + (static_cast<float>(b) / static_cast<float>(B)) * tSpan;
            float tB = tStart + (static_cast<float>(b + 1u) / static_cast<float>(B)) * tSpan;
            for (uint32_t i = 0u; i < count; ++i) {
                if (moves[i] == 0u) continue;
                sumMov += static_cast<double>(evalBounds(i, tA, tB).SurfaceArea());
            }
        }
        double staticArea = unionAllArea - unionMovArea;
        *avgMovOut = sumMov / static_cast<double>(B);
        *avgAllOut = staticArea + *avgMovOut;
    };

    auto tryBins2 = [&]() -> uint32_t {
        double avgAll2 = 0.0;
        double avgMov2 = 0.0;
        evalAvgBinArea(2u, &avgAll2, &avgMov2);
        return (unionAllArea > 1.25 * avgAll2 || unionMovArea > 1.35 * avgMov2) ? 2u : 1u;
    };

    if (allow4) {
        double avgAll4 = 0.0;
        double avgMov4 = 0.0;
        evalAvgBinArea(4u, &avgAll4, &avgMov4);
        if (unionAllArea > 1.25 * avgAll4 || unionMovArea > 1.35 * avgMov4) {
            if (allow8) {
                double avgAll8 = 0.0;
                double avgMov8 = 0.0;
                evalAvgBinArea(8u, &avgAll8, &avgMov8);
                if (avgMov4 > 1.25 * avgMov8) {
                    return 8u;
                }
            }
            return 4u;
        }
        return fallback2OnFail4 ? tryBins2() : 1u;
    }
    return tryBins2();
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

    float tStart = 0.0f;
    float tEnd = 1.0f;
    NormalizeMotionTimeRange(motionDesc.timeStart, motionDesc.timeEnd, &tStart, &tEnd);
    const float tSpan = std::max(1e-8f, tEnd - tStart);

    auto evalKeyTriAtTime = [&](uint32_t triIdx, float t, Point3f* out0, Point3f* out1,
                                Point3f* out2) {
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
            Point3f a0, a1, a2, b0, b1, b2;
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
        auto isTriMoving = [&](uint32_t i) -> bool {
            if (hasKeyVerts) {
                const auto& keys = *motionDesc.triKeyVerts;
                size_t base = static_cast<size_t>(i) * 3u;
                for (size_t k = 1u; k < keys.size(); ++k) {
                    if (LengthSquared(keys[k][base + 0u] - keys[0][base + 0u]) > 1e-10f ||
                        LengthSquared(keys[k][base + 1u] - keys[0][base + 1u]) > 1e-10f ||
                        LengthSquared(keys[k][base + 2u] - keys[0][base + 2u]) > 1e-10f) {
                        return true;
                    }
                }
                return false;
            }
            if (hasTriMotion2) {
                const TriGeomMotion& tm = (*motionDesc.triMotion)[i];
                return (LengthSquared(tm.dv0) + LengthSquared(tm.dv1) + LengthSquared(tm.dv2)) >
                       1e-10f;
            }
            return false;
        };
        binCount = SelectTemporalBinCount(triCount, tStart, tSpan, triCount <= 100000u,
                                          triCount <= 25000u, false, isTriMoving, evalTriBounds);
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
    std::vector<RTCBuildPrimitive> prims;

    for (uint32_t bin = 0u; bin < binCount; ++bin) {
        float tA = tStart + (static_cast<float>(bin) / static_cast<float>(binCount)) * tSpan;
        float tB = tStart + (static_cast<float>(bin + 1u) / static_cast<float>(binCount)) * tSpan;
        for (uint32_t i = 0u; i < triCount; ++i) {
            triBounds[i] = evalTriBounds(i, tA, tB);
            result.worldBounds.Expand(triBounds[i]);
        }

        result.temporalRootNodes[bin] = static_cast<uint32_t>(result.nodes.size());
        const uint32_t triOff = static_cast<uint32_t>(result.triGeom.size());
        uint32_t binLeafSlots = 0u;
        uint32_t binMaxDepth = 0u;
        BuildAndPackCWBVH8FromBounds(
            device, triBounds, RTC_BUILD_QUALITY_HIGH, hasMotion ? nullptr : SplitTrianglePrimitive,
            const_cast<HostTriangleMesh*>(&mesh), prims, result.nodes, triOff,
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

CWBVHData BuildCWBVH8FromEmbreeMotion(const HostTriangleMesh& mesh,
                                      const FlatMotionBuildDesc& motionDesc) {
    if (mesh.geom.empty()) {
        return CWBVHData{};
    }
    return BuildMeshCWBVH8WithDevice(SharedEmbreeDevice(), mesh, motionDesc);
}

TwoLevelCWBVHData BuildTwoLevelCWBVH8FromEmbreeMotion(
    const HostTriangleMesh& staticMesh, const std::vector<HostTriangleMesh>& blasMeshes,
    const std::vector<HostInstanceDesc>& instances, const TwoLevelMotionBuildDesc& motionDesc) {
    auto t0 = std::chrono::high_resolution_clock::now();
    TwoLevelCWBVHData result;

    RTCDevice device = SharedEmbreeDevice();

    const TwoLevelBlasSummary summary =
        AnalyzeTwoLevelBlasInputs(staticMesh, blasMeshes, &motionDesc);
    const uint32_t userBlasCount = summary.userBlasCount;
    const bool hasStatic = summary.hasStaticMesh;
    const uint32_t totalBlasSlots = summary.totalBlasSlots;

    float tStart = 0.0f;
    float tEnd = 1.0f;
    NormalizeMotionTimeRange(motionDesc.timeStart, motionDesc.timeEnd, &tStart, &tEnd);
    const float tSpan = std::max(1e-8f, tEnd - tStart);

    std::vector<uint32_t> blasNodeOffsets(totalBlasSlots, 0u);
    std::vector<uint32_t> blasTriOffsets(totalBlasSlots, 0u);
    std::vector<Bounds3f> blasLocalBounds(totalBlasSlots);
    std::vector<uint32_t> blasSourceTriCount(totalBlasSlots, 0u);

    for (uint32_t bi = 0; bi < totalBlasSlots; ++bi) {
        const HostTriangleMesh& mesh = (bi < userBlasCount) ? blasMeshes[bi] : staticMesh;
        if (mesh.geom.empty()) continue;

        FlatMotionBuildDesc blasMotion{};
        blasMotion.timeStart = tStart;
        blasMotion.timeEnd = tEnd;
        blasMotion.allowTemporalSplits = false;
        if (summary.blasHasTriMotion[bi] != 0u) {
            blasMotion.triMotion = &(*motionDesc.blasTriMotion)[bi];
        }
        if (summary.blasHasNormalMotion[bi] != 0u) {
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
        AppendBlasOptionalStreams(
            summary.anyVertexExtra, summary.anyBlasTriMotion, summary.anyBlasNormalMotion,
            blas.triGeom.size(), blas.triVertexExtra, blas.triMotion, blas.triNormalMotion,
            &result.triVertexExtra, &result.triMotion, &result.triNormalMotion);
    }

    std::vector<HostInstanceDesc> allInstances =
        CollectAllTwoLevelInstances(instances, hasStatic, userBlasCount);
    const bool hasInstMotion =
        (motionDesc.instanceKeyTransforms != nullptr &&
         motionDesc.instanceKeyTransforms->size() >= 2u && !instances.empty() &&
         (*motionDesc.instanceKeyTransforms)[0].size() == instances.size());

    result.blasLocalBounds = blasLocalBounds;
    result.blasNodeOffsets = blasNodeOffsets;
    result.blasTriOffsets = blasTriOffsets;
    result.blasSourceTriCounts = blasSourceTriCount;
    result.hasStaticMesh = hasStatic;
    result.hasBlasTriMotion = summary.anyBlasTriMotion || summary.anyBlasNormalMotion;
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
        unorderedInsts.push_back(BuildGpuInstance(desc, blasNodeOffsets[desc.blasIdx],
                                                  blasTriOffsets[desc.blasIdx], ii));
        unorderedAnim.push_back(
            BuildInstanceAnimatedTransform(desc, ii, instances.size(), motionDesc, tStart, tEnd));
        unorderedBlasIdx.push_back(desc.blasIdx);
        effectiveTris += blasSourceTriCount[desc.blasIdx];
    }

    const uint32_t instCount = static_cast<uint32_t>(unorderedInsts.size());

    uint32_t binCount = 1u;
    if (instCount > 0u && hasInstMotion && motionDesc.allowTemporalSplits) {
        binCount = SelectTemporalBinCount(
            instCount, tStart, tSpan, true, true, true,
            [&](uint32_t i) { return unorderedAnim[i].HasMotion(); },
            [&](uint32_t i, float tA, float tB) {
                return unorderedAnim[i].MotionBounds(blasLocalBounds[unorderedBlasIdx[i]], tA, tB);
            });
    }

    result.temporalBinCount = binCount;
    if (instCount > 0u) {
        result.tlasNodes.reserve(static_cast<size_t>(instCount) * binCount);
        result.instances.reserve(static_cast<size_t>(instCount) * binCount);
        std::vector<Bounds3f> instBounds(instCount);
        std::vector<RTCBuildPrimitive> prims;
        uint32_t totalLeaves = 0u;

        for (uint32_t bin = 0u; bin < binCount; ++bin) {
            float tA = tStart + (static_cast<float>(bin) / static_cast<float>(binCount)) * tSpan;
            float tB =
                tStart + (static_cast<float>(bin + 1u) / static_cast<float>(binCount)) * tSpan;
            for (uint32_t i = 0u; i < instCount; ++i) {
                instBounds[i] =
                    unorderedAnim[i].MotionBounds(blasLocalBounds[unorderedBlasIdx[i]], tA, tB);
                result.worldBounds.Expand(instBounds[i]);
            }

            result.temporalRootNodes[bin] = static_cast<uint32_t>(result.tlasNodes.size());
            const uint32_t instOff = static_cast<uint32_t>(result.instances.size());
            uint32_t tlasLeaves = 0u;
            uint32_t binMaxDepth = 0u;
            BuildAndPackCWBVH8FromBounds(
                device, instBounds, RTC_BUILD_QUALITY_HIGH, nullptr, nullptr, prims,
                result.tlasNodes, instOff,
                [&](uint32_t pid) { result.instances.push_back(unorderedInsts[pid]); }, tlasLeaves,
                binMaxDepth);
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

bool CWBVHBackend::BuildEmbree(const AccelBuildDesc& desc) {
    static const HostTriangleMesh kEmptyMesh{};
    const HostTriangleMesh& staticMesh =
        (desc.staticMesh != nullptr) ? *desc.staticMesh : kEmptyMesh;
    if (desc.IsTwoLevel()) {
        if (desc.blasMeshes == nullptr || desc.instances == nullptr) return false;
        UploadPrebuiltTwoLevel(BuildTwoLevelCWBVH8FromEmbreeMotion(
            staticMesh, *desc.blasMeshes, *desc.instances, desc.twoLevelMotion));
        return true;
    }
    UploadPrebuilt(BuildCWBVH8FromEmbreeMotion(staticMesh, desc.flatMotion));
    return true;
}

bool CWBVHBackend::RefitFlat(const HostTriangleMesh& mesh) {
    if (isTwoLevel_ || hostMirrorState_ == HostMirrorState::kDeviceOnly ||
        hostData_.nodes.empty() || mesh.geom.empty()) {
        return false;
    }
    if (uniqueTriCount_ > 0u && mesh.geom.size() != uniqueTriCount_) {
        return false;
    }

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
        SetCWBVHNodeHeaderBounds(node, parentB);
        for (int s = 0; s < 8; ++s) {
            if (!slotValid[s]) continue;
            QuantizeCWBVHSlotBounds(node, s, slotBounds[s]);
        }
    }
    worldBounds_ = nodeBounds[0];
    hostData_.worldBounds = nodeBounds[0];
    temporalBinCount_ = 1u;
    hostData_.temporalBinCount = 1u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        temporalRootNodes_[i] = 0u;
        hostData_.temporalRootNodes[i] = 0u;
    }
    hostData_.triMotion.clear();
    hostData_.triNormalMotion.clear();
    geomStore_.ClearMotion();
    dNodes_.Upload(hostData_.nodes);
    geomStore_.UploadTriangles(hostData_.triGeom, hostData_.triShading, hostData_.triVertexExtra);
    hostMirrorState_ = HostMirrorState::kSynced;
    return true;
}

bool CWBVHBackend::RefitTLAS(const std::vector<HostInstanceDesc>& instances) {
    if (!isTwoLevel_ || !HasValidHostMirror() || twoLevelHostData_.blasLocalBounds.empty()) {
        return false;
    }

    std::vector<HostInstanceDesc> allInstances = CollectAllTwoLevelInstances(
        instances, twoLevelHostData_.hasStaticMesh, twoLevelHostData_.userBlasCount);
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
        GpuInstance gi = BuildGpuInstance(desc, twoLevelHostData_.blasNodeOffsets[desc.blasIdx],
                                          twoLevelHostData_.blasTriOffsets[desc.blasIdx], ii);
        Bounds3f ib =
            TransformBounds(desc.objToWorld, twoLevelHostData_.blasLocalBounds[desc.blasIdx]);
        wb.Expand(ib);
        instBounds.push_back(ib);
        unorderedInsts.push_back(gi);
    }

    const uint32_t instCount = static_cast<uint32_t>(unorderedInsts.size());
    if (instCount == 0u) {
        return false;
    }

    twoLevelHostData_.tlasNodes.clear();
    twoLevelHostData_.instances.clear();
    temporalBinCount_ = 1u;
    twoLevelHostData_.temporalBinCount = 1u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        temporalRootNodes_[i] = 0u;
        twoLevelHostData_.temporalRootNodes[i] = 0u;
    }
    twoLevelHostData_.hasBlasTriMotion = false;
    twoLevelHostData_.triMotion.clear();
    twoLevelHostData_.triNormalMotion.clear();
    geomStore_.ClearMotion();

    std::vector<RTCBuildPrimitive> prims;
    uint32_t tlasLeaves = 0u;
    BuildAndPackCWBVH8FromBounds(
        SharedEmbreeDevice(), instBounds, RTC_BUILD_QUALITY_LOW, nullptr, nullptr, prims,
        twoLevelHostData_.tlasNodes, 0u,
        [&](uint32_t pid) { twoLevelHostData_.instances.push_back(unorderedInsts[pid]); },
        tlasLeaves, twoLevelHostData_.tlasMaxDepth);

    worldBounds_ = wb;
    twoLevelHostData_.worldBounds = wb;
    instanceCount_ = static_cast<uint32_t>(twoLevelHostData_.instances.size());
    dTlasNodes_.Upload(twoLevelHostData_.tlasNodes);
    geomStore_.UploadInstances(twoLevelHostData_.instances);
    hostMirrorState_ = HostMirrorState::kSynced;
    return true;
}

bool CWBVHBackend::SyncTriShading(const HostTriangleMesh& staticMesh,
                                  const std::vector<HostTriangleMesh>& blasMeshes) {
    if (geomStore_.ShadingCount() == 0u) {
        return false;
    }
    if (!isTwoLevel_) {
        if (HasValidHostMirror()) {
            if (hostData_.triGeom.size() != hostData_.triShading.size() ||
                hostData_.triShading.size() != geomStore_.ShadingCount()) {
                return false;
            }
            for (size_t k = 0u; k < hostData_.triGeom.size(); ++k) {
                const uint32_t src = hostData_.triGeom[k].origTriIdx;
                if (src < staticMesh.shading.size()) {
                    hostData_.triShading[k] = staticMesh.shading[src];
                }
            }
            return geomStore_.UploadTriShading(hostData_.triShading);
        }

        if (geomStore_.TriCount() != geomStore_.ShadingCount()) {
            return false;
        }
        std::vector<TriGeom> devGeom;
        std::vector<TriShading> devShading;
        geomStore_.DownloadTriangles(&devGeom, &devShading, nullptr);
        if (devGeom.size() != devShading.size()) {
            return false;
        }
        for (size_t k = 0u; k < devGeom.size(); ++k) {
            const uint32_t src = devGeom[k].origTriIdx;
            if (src < staticMesh.shading.size()) {
                devShading[k].lightId = staticMesh.shading[src].lightId;
            }
        }
        return geomStore_.UploadTriShading(devShading);
    }

    if (!HasValidHostMirror() ||
        twoLevelHostData_.triGeom.size() != twoLevelHostData_.triShading.size() ||
        twoLevelHostData_.triShading.size() != geomStore_.ShadingCount()) {
        return false;
    }
    const size_t totalSlots = twoLevelHostData_.blasTriOffsets.size();
    for (size_t bi = 0u; bi < totalSlots; ++bi) {
        if (bi >= twoLevelHostData_.blasSourceTriCounts.size() ||
            twoLevelHostData_.blasSourceTriCounts[bi] == 0u) {
            continue;
        }
        const HostTriangleMesh* srcMesh =
            (bi < twoLevelHostData_.userBlasCount)
                ? ((bi < blasMeshes.size()) ? &blasMeshes[bi] : nullptr)
                : &staticMesh;
        if (srcMesh == nullptr || srcMesh->shading.empty()) continue;

        const uint32_t triStart = twoLevelHostData_.blasTriOffsets[bi];
        uint32_t triEnd = static_cast<uint32_t>(twoLevelHostData_.triGeom.size());
        for (size_t nextBi = bi + 1u; nextBi < totalSlots; ++nextBi) {
            if (nextBi < twoLevelHostData_.blasSourceTriCounts.size() &&
                twoLevelHostData_.blasSourceTriCounts[nextBi] != 0u) {
                triEnd = std::min(triEnd, twoLevelHostData_.blasTriOffsets[nextBi]);
                break;
            }
        }
        for (uint32_t k = triStart; k < triEnd; ++k) {
            const uint32_t src = twoLevelHostData_.triGeom[k].origTriIdx;
            if (src < srcMesh->shading.size()) {
                twoLevelHostData_.triShading[k] = srcMesh->shading[src];
            }
        }
    }
    return geomStore_.UploadTriShading(twoLevelHostData_.triShading);
}

bool CWBVHBackend::SyncHostMirrorsFromDevice(cudaStream_t stream) {
    if (HasValidHostMirror()) {
        return true;
    }
    if (isTwoLevel_) {
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    hostData_.nodes.resize(dNodes_.Size());
    if (!hostData_.nodes.empty()) {
        dNodes_.Download(hostData_.nodes.data(), hostData_.nodes.size());
    }
    geomStore_.DownloadTriangles(&hostData_.triGeom, &hostData_.triShading,
                                 &hostData_.triVertexExtra);
    hostData_.triMotion.clear();
    hostData_.triNormalMotion.clear();
    hostData_.origTriCount = uniqueTriCount_;
    hostData_.temporalBinCount = temporalBinCount_;
    for (uint32_t i = 0u; i < 8u; ++i) {
        hostData_.temporalRootNodes[i] = temporalRootNodes_[i];
    }
    hostData_.timeStart = 0.0f;
    hostData_.timeEnd = 1.0f;
    hostData_.stats = stats_;
    hostData_.worldBounds = worldBounds_;
    hostMirrorState_ = HostMirrorState::kSynced;
    return true;
}

void CWBVHBackend::UploadPrebuilt(CWBVHData&& data) {
    isTwoLevel_ = false;
    hostMirrorState_ = HostMirrorState::kSynced;
    refitLinksValid_ = false;
    twoLevelHostData_ = TwoLevelCWBVHData{};
    dTlasNodes_.Free();
    geomStore_.ClearInstances();

    hostData_ = std::move(data);
    stats_ = hostData_.stats;
    temporalBinCount_ = hostData_.temporalBinCount;
    for (uint32_t i = 0u; i < 8u; ++i) {
        temporalRootNodes_[i] = hostData_.temporalRootNodes[i];
    }
    tlasMaxDepth_ = 0;
    blasMaxDepth_ = stats_.maxDepth;
    uniqueTriCount_ = (hostData_.origTriCount > 0u) ? hostData_.origTriCount : stats_.triCount;
    instanceCount_ = 0;
    worldBounds_ = hostData_.worldBounds;

    dNodes_.Upload(hostData_.nodes);
    geomStore_.UploadTriangles(hostData_.triGeom, hostData_.triShading, hostData_.triVertexExtra);
    geomStore_.UploadMotion(hostData_.triMotion, hostData_.triNormalMotion);
}

void CWBVHBackend::UploadPrebuiltTwoLevel(TwoLevelCWBVHData&& data) {
    isTwoLevel_ = true;
    hostMirrorState_ = HostMirrorState::kSynced;
    refitLinksValid_ = false;
    hostData_ = CWBVHData{};

    twoLevelHostData_ = std::move(data);
    stats_ = twoLevelHostData_.stats;
    temporalBinCount_ = twoLevelHostData_.temporalBinCount;
    for (uint32_t i = 0u; i < 8u; ++i) {
        temporalRootNodes_[i] = twoLevelHostData_.temporalRootNodes[i];
    }
    tlasMaxDepth_ = twoLevelHostData_.tlasMaxDepth;
    blasMaxDepth_ = twoLevelHostData_.blasMaxDepth;
    uniqueTriCount_ = twoLevelHostData_.uniqueTriCount;
    instanceCount_ = twoLevelHostData_.instanceCount;
    worldBounds_ = twoLevelHostData_.worldBounds;

    dTlasNodes_.Upload(twoLevelHostData_.tlasNodes);
    dNodes_.Upload(twoLevelHostData_.blasNodes);
    geomStore_.UploadInstances(twoLevelHostData_.instances);
    geomStore_.UploadTriangles(twoLevelHostData_.triGeom, twoLevelHostData_.triShading,
                               twoLevelHostData_.triVertexExtra);
    geomStore_.UploadMotion(twoLevelHostData_.triMotion, twoLevelHostData_.triNormalMotion);
}

} // namespace pbrt
