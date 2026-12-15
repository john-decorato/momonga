#include "scene/procedural_graph.hpp"

#include "accel/bvh_common.cuh"
#include "accel/device_geometry_store.hpp"
#include "core/math.cuh"
#include "sampling/distributions.cuh"
#include "scene/scene.hpp"

#include <embree4/rtcore.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pbrt {
namespace {

struct RtcDeviceHolder {
    RTCDevice dev = nullptr;
    RtcDeviceHolder() : dev(rtcNewDevice(nullptr)) {}
    ~RtcDeviceHolder() {
        if (dev != nullptr) rtcReleaseDevice(dev);
    }
    RtcDeviceHolder(const RtcDeviceHolder&) = delete;
    RtcDeviceHolder& operator=(const RtcDeviceHolder&) = delete;
};

RTCDevice GetAoEmbreeDevice() {
    static RtcDeviceHolder holder;
    return holder.dev;
}

bool VisitProceduralDag(const std::vector<GpuProceduralNode>& nodes, int32_t nodeIdx,
                        std::vector<uint8_t>* state, std::vector<int32_t>* outPostOrder,
                        std::string* errMsg) {
    if (nodeIdx < 0) return true;
    if (static_cast<size_t>(nodeIdx) >= nodes.size()) {
        if (errMsg != nullptr) {
            *errMsg = "Procedural shader node index out of range";
        }
        return false;
    }
    const size_t uIdx = static_cast<size_t>(nodeIdx);
    if ((*state)[uIdx] == 2u) return true;
    if ((*state)[uIdx] == 1u) {
        if (errMsg != nullptr) {
            *errMsg = "Cycle detected in procedural shader graph";
        }
        return false;
    }
    (*state)[uIdx] = 1u;
    const GpuProceduralNode& n = nodes[uIdx];
    const int32_t deps[3] = {n.inputA, n.inputB, n.inputC};
    for (int32_t dep : deps) {
        if (!VisitProceduralDag(nodes, dep, state, outPostOrder, errMsg)) {
            return false;
        }
    }
    (*state)[uIdx] = 2u;
    outPostOrder->push_back(nodeIdx);
    return true;
}

bool CompileSubgraph(const std::vector<GpuProceduralNode>& nodes,
                     const std::vector<int32_t>& rootNodes, std::vector<GpuProceduralOp>* outOps,
                     std::vector<int32_t>* outRootRegs, uint32_t* outOpStart, uint32_t* outOpCount,
                     uint32_t* outLiveRegCount, bool* outHasAo, std::string* errMsg) {
    outRootRegs->assign(rootNodes.size(), -1);
    *outOpStart = static_cast<uint32_t>(outOps->size());
    *outOpCount = 0u;
    *outLiveRegCount = 0u;

    std::vector<uint8_t> state(nodes.size(), 0u);
    std::vector<int32_t> topoOrder;
    for (int32_t root : rootNodes) {
        if (!VisitProceduralDag(nodes, root, &state, &topoOrder, errMsg)) {
            return false;
        }
    }
    if (topoOrder.empty()) return true;

    const uint32_t opN = static_cast<uint32_t>(topoOrder.size());
    std::vector<int32_t> nodeToPos(nodes.size(), -1);
    for (uint32_t k = 0u; k < opN; ++k) {
        nodeToPos[static_cast<size_t>(topoOrder[k])] = static_cast<int32_t>(k);
        if (nodes[static_cast<size_t>(topoOrder[k])].type ==
            static_cast<uint32_t>(ProceduralNodeType::kAmbientOcclusion)) {
            *outHasAo = true;
        }
    }

    std::vector<uint32_t> lastUse(opN, 0u);
    for (uint32_t k = 0u; k < opN; ++k) {
        lastUse[k] = k;
        const GpuProceduralNode& n = nodes[static_cast<size_t>(topoOrder[k])];
        const int32_t deps[3] = {n.inputA, n.inputB, n.inputC};
        for (int32_t dep : deps) {
            if (dep >= 0 && static_cast<size_t>(dep) < nodeToPos.size()) {
                int32_t dp = nodeToPos[static_cast<size_t>(dep)];
                if (dp >= 0) {
                    lastUse[static_cast<size_t>(dp)] =
                        std::max(lastUse[static_cast<size_t>(dp)], k);
                }
            }
        }
    }
    for (int32_t root : rootNodes) {
        if (root >= 0 && static_cast<size_t>(root) < nodeToPos.size()) {
            int32_t rp = nodeToPos[static_cast<size_t>(root)];
            if (rp >= 0) {
                lastUse[static_cast<size_t>(rp)] = opN;
            }
        }
    }

    std::vector<int32_t> posReg(opN, -1);
    std::vector<bool> regBusy;
    auto allocFreeReg = [&]() -> int32_t {
        for (size_t r = 0; r < regBusy.size(); ++r) {
            if (!regBusy[r]) {
                regBusy[r] = true;
                return static_cast<int32_t>(r);
            }
        }
        int32_t rNew = static_cast<int32_t>(regBusy.size());
        regBusy.push_back(true);
        return rNew;
    };

    for (uint32_t k = 0u; k < opN; ++k) {
        const GpuProceduralNode& n = nodes[static_cast<size_t>(topoOrder[k])];
        auto resolveSrcReg = [&](int32_t dep) -> uint8_t {
            if (dep < 0 || static_cast<size_t>(dep) >= nodeToPos.size()) return 0xFFu;
            int32_t dp = nodeToPos[static_cast<size_t>(dep)];
            if (dp < 0 || posReg[static_cast<size_t>(dp)] < 0) return 0xFFu;
            return static_cast<uint8_t>(posReg[static_cast<size_t>(dp)]);
        };
        const uint8_t rA = resolveSrcReg(n.inputA);
        const uint8_t rB = resolveSrcReg(n.inputB);
        const uint8_t rC = resolveSrcReg(n.inputC);

        const int32_t deps[3] = {n.inputA, n.inputB, n.inputC};
        for (int32_t dep : deps) {
            if (dep >= 0 && static_cast<size_t>(dep) < nodeToPos.size()) {
                int32_t dp = nodeToPos[static_cast<size_t>(dep)];
                if (dp >= 0 && lastUse[static_cast<size_t>(dp)] == k &&
                    posReg[static_cast<size_t>(dp)] >= 0) {
                    regBusy[static_cast<size_t>(posReg[static_cast<size_t>(dp)])] = false;
                }
            }
        }

        const int32_t dstReg = allocFreeReg();
        if (dstReg >= 254) {
            if (errMsg != nullptr) {
                *errMsg = "Procedural shader graph exceeds 254 live registers";
            }
            return false;
        }
        posReg[k] = dstReg;

        GpuProceduralOp op{};
        op.type = n.type;
        op.octaves = n.octaves;
        op.regPack = PackProcRegs(static_cast<uint8_t>(dstReg), rA, rB, rC);
        op.mode = n.mode;
        op.colorA = n.colorA;
        op.scale = n.scale;
        op.colorB = n.colorB;
        op.lacunarity = n.lacunarity;
        op.offset = n.offset;
        op.gain = n.gain;
        op.param0 = n.param0;
        op.param1 = n.param1;
        op.texId = n.texId;
        op.coordSpace = n.coordSpace;
        op.rampStart = n.rampStart;
        op.rampCount = n.rampCount;
        outOps->push_back(op);
    }

    for (size_t i = 0; i < rootNodes.size(); ++i) {
        int32_t root = rootNodes[i];
        if (root >= 0 && static_cast<size_t>(root) < nodeToPos.size()) {
            int32_t rp = nodeToPos[static_cast<size_t>(root)];
            if (rp >= 0) {
                (*outRootRegs)[i] = posReg[static_cast<size_t>(rp)];
            }
        }
    }
    *outOpCount = opN;
    *outLiveRegCount = static_cast<uint32_t>(regBusy.size());
    return true;
}

float TraceVertexAoEmbree(RTCScene rtcScene, const Point3f& vCorner, const Point3f& centroid,
                          const Normal3f& surfN, const Normal3f& faceN, float aoRadius,
                          uint32_t seedBase) {
    if (rtcScene == nullptr || aoRadius <= 0.0f) return 1.0f;
    Normal3f nFace =
        (LengthSquared(Vec3f(faceN)) > 1e-12f) ? Normalize(faceN) : Normal3f(0.0f, 1.0f, 0.0f);
    Normal3f nShade = (LengthSquared(Vec3f(surfN)) > 1e-12f) ? Normalize(surfN) : nFace;
    if (Dot(nShade, nFace) < 0.0f) {
        nShade = -nShade;
    }
    const float eps = std::max(1e-4f, aoRadius * 5e-4f);
    const Point3f origin = Lerp(0.015f, vCorner, centroid) + Vec3f(nFace) * eps;
    const Frame frame = Frame::FromZ(nShade);

    constexpr uint32_t kAoSamples = 32u;
    uint32_t unoccluded = 0u;
    const float phaseShift = static_cast<float>(HashU32(seedBase) & 0xFFFFu) * (1.0f / 65536.0f);

    RTCOccludedArguments args{};
    rtcInitOccludedArguments(&args);
    for (uint32_t s = 0u; s < kAoSamples; ++s) {
        const float u0 = (static_cast<float>(s) + 0.5f) / static_cast<float>(kAoSamples);
        const float u1 = std::fmod(static_cast<float>(s) * 0.61803398875f + phaseShift, 1.0f);
        Vec3f dirLocal = SampleCosineHemisphere(Vec2f(u0, u1));
        Vec3f dirWorld = Normalize(frame.ToWorld(dirLocal));
        if (Dot(dirWorld, nFace) <= 1e-4f) {
            dirWorld = Normalize(dirWorld - Vec3f(nFace) * (2.0f * Dot(dirWorld, nFace)));
        }
        RTCRay ray{};
        ray.org_x = origin.x;
        ray.org_y = origin.y;
        ray.org_z = origin.z;
        ray.tnear = 0.0f;
        ray.dir_x = dirWorld.x;
        ray.dir_y = dirWorld.y;
        ray.dir_z = dirWorld.z;
        ray.time = 0.0f;
        ray.tfar = aoRadius;
        ray.mask = 0xFFFFFFFFu;
        ray.id = 0u;
        ray.flags = 0u;
        rtcOccluded1(rtcScene, &ray, &args);
        if (ray.tfar >= 0.0f) {
            ++unoccluded;
        }
    }
    return Clamp(static_cast<float>(unoccluded) / static_cast<float>(kAoSamples), 0.0f, 1.0f);
}

void AppendMeshToEmbreeAoScene(RTCDevice dev, RTCScene rtcScene, const HostTriangleMesh& mesh,
                               const Mat4f* objToWorld) {
    if (mesh.geom.empty()) return;
    RTCGeometry geom = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    const size_t triCount = mesh.geom.size();
    auto* vbuf = static_cast<float*>(rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_VERTEX, 0u, RTC_FORMAT_FLOAT3, 3u * sizeof(float), triCount * 3u));
    auto* ibuf = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_INDEX, 0u, RTC_FORMAT_UINT3, 3u * sizeof(uint32_t), triCount));
    for (size_t i = 0; i < triCount; ++i) {
        const TriGeom& tg = mesh.geom[i];
        Point3f p0 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v0) : Point3f(tg.v0);
        Point3f p1 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v1) : Point3f(tg.v1);
        Point3f p2 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v2) : Point3f(tg.v2);
        const size_t baseV = i * 9u;
        vbuf[baseV + 0u] = p0.x;
        vbuf[baseV + 1u] = p0.y;
        vbuf[baseV + 2u] = p0.z;
        vbuf[baseV + 3u] = p1.x;
        vbuf[baseV + 4u] = p1.y;
        vbuf[baseV + 5u] = p1.z;
        vbuf[baseV + 6u] = p2.x;
        vbuf[baseV + 7u] = p2.y;
        vbuf[baseV + 8u] = p2.z;
        const size_t baseI = i * 3u;
        ibuf[baseI + 0u] = static_cast<uint32_t>(baseI + 0u);
        ibuf[baseI + 1u] = static_cast<uint32_t>(baseI + 1u);
        ibuf[baseI + 2u] = static_cast<uint32_t>(baseI + 2u);
    }
    rtcCommitGeometry(geom);
    rtcAttachGeometry(rtcScene, geom);
    rtcReleaseGeometry(geom);
}

void BakeMeshTriangleAoList(RTCScene rtcScene, const HostTriangleMesh& mesh,
                            const Mat4f* objToWorld, const Mat4f* invObjToWorld, float aoRadius,
                            uint32_t instSeed, std::vector<uint32_t>* outPackedTriAo) {
    const size_t baseOut = outPackedTriAo->size();
    outPackedTriAo->resize(baseOut + mesh.geom.size(), PackTriCornerAo(1.0f, 1.0f, 1.0f));
    const bool flipWinding = (objToWorld != nullptr && objToWorld->Determinant3x3() < 0.0f);
    for (size_t i = 0; i < mesh.geom.size(); ++i) {
        const TriGeom& tg = mesh.geom[i];
        Point3f v0 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v0) : Point3f(tg.v0);
        Point3f v1 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v1) : Point3f(tg.v1);
        Point3f v2 = (objToWorld != nullptr) ? objToWorld->TransformPoint(tg.v2) : Point3f(tg.v2);
        Vec3f rawCross = Cross(v1 - v0, v2 - v0);
        if (LengthSquared(rawCross) <= 1e-16f) {
            continue;
        }
        Normal3f faceN = Normal3f(Normalize(rawCross));
        if (flipWinding) {
            faceN = -faceN;
        }
        Normal3f n0 = faceN;
        Normal3f n1 = faceN;
        Normal3f n2 = faceN;
        if (i < mesh.shading.size()) {
            const TriShading& ts = mesh.shading[i];
            auto xformN = [&](const Normal3f& n) -> Normal3f {
                if (LengthSquared(Vec3f(n)) <= 1e-12f) return faceN;
                Normal3f wn = (objToWorld != nullptr && invObjToWorld != nullptr)
                                  ? objToWorld->TransformNormal(n, *invObjToWorld)
                                  : n;
                return (LengthSquared(Vec3f(wn)) > 1e-12f) ? Normalize(wn) : faceN;
            };
            n0 = xformN(ts.n0);
            n1 = xformN(ts.n1);
            n2 = xformN(ts.n2);
        }
        const Point3f centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
        const uint32_t seedBase = HashCombine(instSeed, static_cast<uint32_t>(i));
        const float ao0 =
            TraceVertexAoEmbree(rtcScene, v0, centroid, n0, faceN, aoRadius, seedBase * 3u + 0u);
        const float ao1 =
            TraceVertexAoEmbree(rtcScene, v1, centroid, n1, faceN, aoRadius, seedBase * 3u + 1u);
        const float ao2 =
            TraceVertexAoEmbree(rtcScene, v2, centroid, n2, faceN, aoRadius, seedBase * 3u + 2u);
        const uint32_t outIdx = static_cast<uint32_t>(baseOut) + tg.origTriIdx;
        if (outIdx < outPackedTriAo->size()) {
            (*outPackedTriAo)[outIdx] = PackTriCornerAo(ao0, ao1, ao2);
        } else {
            (*outPackedTriAo)[baseOut + i] = PackTriCornerAo(ao0, ao1, ao2);
        }
    }
}

} // namespace

bool CompileProceduralSceneGraphs(const SceneData& scene, CompiledProceduralGraphs* out,
                                  std::string* errMsg, bool includeDisplacement) {
    if (out == nullptr) return false;
    *out = CompiledProceduralGraphs{};

    out->rampStops = scene.proceduralRampStops;
    std::vector<uint8_t> sortedRampSeen(scene.proceduralRampStops.size(), 0u);
    for (const GpuProceduralNode& n : scene.proceduralNodes) {
        if (n.type == static_cast<uint32_t>(ProceduralNodeType::kColorRamp) && n.rampCount > 1u &&
            static_cast<size_t>(n.rampStart) + n.rampCount <= out->rampStops.size() &&
            sortedRampSeen[n.rampStart] == 0u) {
            sortedRampSeen[n.rampStart] = 1u;
            std::sort(
                out->rampStops.begin() + n.rampStart,
                out->rampStops.begin() + n.rampStart + n.rampCount,
                [](const GpuColorRampStop& a, const GpuColorRampStop& b) { return a.pos < b.pos; });
        }
    }

    uint32_t maxMatIdPlus1 = static_cast<uint32_t>(scene.materials.size());
    for (const HostProceduralMaterialBinding& b : scene.proceduralBindings) {
        maxMatIdPlus1 = std::max(maxMatIdPlus1, b.matId + 1u);
    }
    if (maxMatIdPlus1 == 0u) return true;

    std::unordered_map<uint32_t, HostProceduralMaterialBinding> bindingMap;
    for (const HostProceduralMaterialBinding& b : scene.proceduralBindings) {
        bindingMap[b.matId] = b;
    }
    for (uint32_t mid = 0u; mid < static_cast<uint32_t>(scene.materials.size()); ++mid) {
        if (bindingMap.find(mid) != bindingMap.end()) continue;
        const GpuMaterial& m = scene.materials[mid];
        if ((m.flags & kMatFlagProcedural) != 0u && m.proceduralNodeIdx >= 0) {
            HostProceduralMaterialBinding legacy{};
            legacy.matId = mid;
            legacy.channelNode[static_cast<size_t>(ProceduralChannel::kAlbedo)] =
                m.proceduralNodeIdx;
            legacy.albedoReplace = false;
            bindingMap[mid] = legacy;
        }
    }
    if (bindingMap.empty()) return true;

    out->matToGraph.assign(maxMatIdPlus1, -1);

    std::vector<uint32_t> sortedMatIds;
    sortedMatIds.reserve(bindingMap.size());
    for (const auto& kv : bindingMap) {
        sortedMatIds.push_back(kv.first);
    }
    std::sort(sortedMatIds.begin(), sortedMatIds.end());

    for (uint32_t mid : sortedMatIds) {
        const HostProceduralMaterialBinding& b = bindingMap[mid];
        std::vector<int32_t> shadeRoots;
        std::vector<uint32_t> shadeChannels;
        for (uint32_t c = 0u; c < kProceduralChannelCount; ++c) {
            if (!includeDisplacement &&
                c == static_cast<uint32_t>(ProceduralChannel::kDisplacement)) {
                continue;
            }
            if (c == static_cast<uint32_t>(ProceduralChannel::kBump)) {
                continue;
            }
            if (b.channelNode[c] >= 0) {
                shadeRoots.push_back(b.channelNode[c]);
                shadeChannels.push_back(c);
            }
        }

        const bool hasBump = (b.channelNode[static_cast<size_t>(ProceduralChannel::kBump)] >= 0);
        const bool hasOpacity =
            (b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)] >= 0);
        if (shadeRoots.empty() && !hasBump && !hasOpacity) {
            continue;
        }

        GpuProceduralGraphDesc desc{};
        desc.bumpStrength = b.bumpStrength;
        if (b.albedoReplace) desc.flags |= kProcGraphFlagAlbedoReplace;
        if (b.normalIsWorldSpace) desc.flags |= kProcGraphFlagNormalWorldSpace;

        uint32_t fullLive = 0u;
        std::vector<int32_t> fullRootRegs;
        if (!CompileSubgraph(scene.proceduralNodes, shadeRoots, &out->ops, &fullRootRegs,
                             &desc.opStart, &desc.opCount, &fullLive, &out->hasAo, errMsg)) {
            return false;
        }
        for (size_t i = 0; i < shadeChannels.size(); ++i) {
            desc.channelReg[shadeChannels[i]] = static_cast<int16_t>(fullRootRegs[i]);
        }

        uint32_t bumpLive = 0u;
        if (hasBump) {
            const int32_t bumpRoot = b.channelNode[static_cast<size_t>(ProceduralChannel::kBump)];
            std::vector<int32_t> bumpRegs;
            if (!CompileSubgraph(scene.proceduralNodes, {bumpRoot}, &out->ops, &bumpRegs,
                                 &desc.bumpOpStart, &desc.bumpOpCount, &bumpLive, &out->hasAo,
                                 errMsg)) {
                return false;
            }
            if (desc.bumpOpCount > 0u && !bumpRegs.empty() && bumpRegs[0] >= 0) {
                desc.bumpOutReg = bumpRegs[0];
                desc.flags |= kProcGraphFlagHasBump;
            }
        }

        uint32_t opacityLive = 0u;
        if (hasOpacity) {
            const int32_t opRoot = b.channelNode[static_cast<size_t>(ProceduralChannel::kOpacity)];
            std::vector<int32_t> opRegs;
            if (!CompileSubgraph(scene.proceduralNodes, {opRoot}, &out->ops, &opRegs,
                                 &desc.opacityOpStart, &desc.opacityOpCount, &opacityLive,
                                 &out->hasAo, errMsg)) {
                return false;
            }
            if (desc.opacityOpCount > 0u && !opRegs.empty() && opRegs[0] >= 0) {
                desc.opacityOutReg = opRegs[0];
                desc.flags |= kProcGraphFlagHasOpacity;
                out->hasOpacity = true;
                if (static_cast<size_t>(opRoot) < scene.proceduralNodes.size()) {
                    const GpuProceduralNode& rn =
                        scene.proceduralNodes[static_cast<size_t>(opRoot)];
                    if ((rn.type == static_cast<uint32_t>(ProceduralNodeType::kImage) ||
                         rn.type == static_cast<uint32_t>(ProceduralNodeType::kTriplanar)) &&
                        rn.mode == 0u) {
                        desc.flags |= kProcGraphFlagOpacityAlphaW;
                    }
                }
            }
        }

        desc.liveRegCount = std::max({fullLive, bumpLive, opacityLive});
        out->maxLiveRegs = std::max(out->maxLiveRegs, desc.liveRegCount);
        const int32_t graphIdx = static_cast<int32_t>(out->graphs.size());
        out->graphs.push_back(desc);
        out->matToGraph[mid] = graphIdx;
        out->hasAnyProcedural = true;
    }

    return true;
}

bool EvalHostProceduralChannel(const CompiledProceduralGraphs& compiled,
                               const std::vector<HostTexture>& textures, uint32_t matId,
                               ProceduralChannel channel, const ProceduralEvalHostContext& ctx,
                               Vec4f* outVal) {
    if (outVal == nullptr) return false;
    if (!compiled.hasAnyProcedural || matId >= compiled.matToGraph.size()) return false;
    const int32_t gIdx = compiled.matToGraph[matId];
    if (gIdx < 0 || static_cast<size_t>(gIdx) >= compiled.graphs.size()) return false;

    const GpuProceduralGraphDesc& desc = compiled.graphs[static_cast<size_t>(gIdx)];
    const GpuProceduralResources res = compiled.AsHostResources();
    std::vector<Vec4f> hostScratch;
    if (desc.liveRegCount > 8u) {
        hostScratch.resize(desc.liveRegCount, Vec4f());
    }
    ProcRegBank8 bank;
    Vec4f* scratchPtr = hostScratch.empty() ? nullptr : hostScratch.data();

    uint32_t opStart = desc.opStart;
    uint32_t opCount = desc.opCount;
    int32_t outReg = desc.channelReg[static_cast<size_t>(channel)];
    if (channel == ProceduralChannel::kBump && (desc.flags & kProcGraphFlagHasBump) != 0u) {
        opStart = desc.bumpOpStart;
        opCount = desc.bumpOpCount;
        outReg = desc.bumpOutReg;
    } else if (channel == ProceduralChannel::kOpacity &&
               (desc.flags & kProcGraphFlagHasOpacity) != 0u) {
        opStart = desc.opacityOpStart;
        opCount = desc.opacityOpCount;
        outReg = desc.opacityOutReg;
    }
    if (opCount == 0u || outReg < 0) return false;

    *outVal = EvalProceduralSubgraphRange(
        &res, opStart, opCount, desc.liveRegCount, outReg, 0u, ctx.pref, ctx.worldPos, ctx.ng,
        ctx.ng, nullptr, ctx.ns, ctx.wo, ctx.uv, ctx.uv1.value_or(ctx.uv),
        float4{0.0f, 0.0f, 0.0f, 0.0f}, ctx.worldFootprint, ctx.curvature, ctx.ao, nullptr, 0u,
        nullptr, &bank, textures.data(), textures.size(), scratchPtr);
    if (channel == ProceduralChannel::kOpacity &&
        (desc.flags & kProcGraphFlagOpacityAlphaW) != 0u) {
        outVal->x = outVal->w;
    }
    return true;
}

float EstimateProceduralAoRadius(const SceneData& scene) {
    float maxRadius = 0.0f;
    for (const GpuProceduralNode& n : scene.proceduralNodes) {
        if (n.type == static_cast<uint32_t>(ProceduralNodeType::kAmbientOcclusion) &&
            n.param0 > 0.0f) {
            maxRadius = std::max(maxRadius, n.param0);
        }
    }
    if (maxRadius > 0.0f) return maxRadius;

    Bounds3f b;
    for (const TriGeom& tg : scene.mesh.geom) {
        b.Expand(Point3f(tg.v0));
        b.Expand(Point3f(tg.v1));
        b.Expand(Point3f(tg.v2));
    }
    for (const HostTriangleMesh& bm : scene.blasMeshes) {
        for (const TriGeom& tg : bm.geom) {
            b.Expand(Point3f(tg.v0));
            b.Expand(Point3f(tg.v1));
            b.Expand(Point3f(tg.v2));
        }
    }
    const bool isEmpty = (b.pMin.x > b.pMax.x);
    const float diag = isEmpty ? 1.0f : Length(b.Diagonal());
    return std::max(0.05f, diag * 0.2f);
}

bool BakeSceneTriangleAoEmbree(const SceneData& scene, float aoRadius,
                               std::vector<uint32_t>* outPackedTriAo,
                               std::vector<uint32_t>* outInstAoOffsets) {
    if (outPackedTriAo == nullptr) return false;
    outPackedTriAo->clear();
    if (outInstAoOffsets != nullptr) outInstAoOffsets->clear();

    RTCDevice dev = GetAoEmbreeDevice();
    if (dev == nullptr) return false;
    const float effectiveRadius = (aoRadius > 0.0f) ? aoRadius : EstimateProceduralAoRadius(scene);

    std::vector<HostInstanceDesc> flatInstances;
    FlattenInstanceHierarchies(scene, &flatInstances);

    RTCScene rtcScene = rtcNewScene(dev);
    if (rtcScene == nullptr) return false;

    if (flatInstances.empty()) {
        AppendMeshToEmbreeAoScene(dev, rtcScene, scene.mesh, nullptr);
        rtcCommitScene(rtcScene);
        BakeMeshTriangleAoList(rtcScene, scene.mesh, nullptr, nullptr, effectiveRadius, 1337u,
                               outPackedTriAo);
    } else {
        std::vector<HostInstanceDesc> allInstances =
            CollectAllTwoLevelInstances(flatInstances, !scene.mesh.geom.empty(),
                                        static_cast<uint32_t>(scene.blasMeshes.size()));
        for (const HostInstanceDesc& inst : allInstances) {
            const HostTriangleMesh& srcMesh = (inst.blasIdx < scene.blasMeshes.size())
                                                  ? scene.blasMeshes[inst.blasIdx]
                                                  : scene.mesh;
            AppendMeshToEmbreeAoScene(dev, rtcScene, srcMesh, &inst.objToWorld);
        }
        rtcCommitScene(rtcScene);

        if (outInstAoOffsets != nullptr) {
            outInstAoOffsets->resize(allInstances.size(), 0u);
        }
        for (size_t cid = 0; cid < allInstances.size(); ++cid) {
            const HostInstanceDesc& inst = allInstances[cid];
            if (outInstAoOffsets != nullptr) {
                (*outInstAoOffsets)[cid] = static_cast<uint32_t>(outPackedTriAo->size());
            }
            const HostTriangleMesh& srcMesh = (inst.blasIdx < scene.blasMeshes.size())
                                                  ? scene.blasMeshes[inst.blasIdx]
                                                  : scene.mesh;
            const Mat4f invM = inst.objToWorld.Inverse();
            BakeMeshTriangleAoList(rtcScene, srcMesh, &inst.objToWorld, &invM, effectiveRadius,
                                   static_cast<uint32_t>(cid + 1u) * 7919u, outPackedTriAo);
        }
    }

    rtcReleaseScene(rtcScene);
    return true;
}

} // namespace pbrt
