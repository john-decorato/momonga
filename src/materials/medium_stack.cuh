#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr uint64_t kEmptyMediumStack = 0xFFFFFFFFFFFFFFFFull;
inline constexpr uint16_t kAirMediumMatId = 0xFFFFu;

PBRT_HD uint16_t MediumStackAt(uint64_t stack, int slot) {
    return static_cast<uint16_t>((stack >> (static_cast<uint32_t>(slot) * 16u)) & 0xFFFFull);
}

PBRT_HD uint16_t TopMediumMatId(uint64_t stack) {
    return MediumStackAt(stack, 0);
}

PBRT_HD bool HasMediumMatId(uint64_t stack, uint16_t matId) {
    for (int i = 0; i < 4; ++i) {
        uint16_t m = MediumStackAt(stack, i);
        if (m == kAirMediumMatId) return false;
        if (m == matId) return true;
    }
    return false;
}

// Push matId maintaining descending dielectricPriority order (top slot = highest priority)
PBRT_HD uint64_t PushMediumPriority(uint64_t stack, uint16_t matId, const GpuMaterial* materials) {
    if (matId == kAirMediumMatId) return stack;
    uint16_t slots[4] = {MediumStackAt(stack, 0), MediumStackAt(stack, 1), MediumStackAt(stack, 2),
                         MediumStackAt(stack, 3)};
    // Avoid duplicates
    for (int i = 0; i < 4; ++i) {
        if (slots[i] == matId) return stack;
    }
    uint32_t newPrio = (materials != nullptr) ? materials[matId].dielectricPriority : 10u;
    int insertPos = 3;
    for (int i = 0; i < 4; ++i) {
        if (slots[i] == kAirMediumMatId) {
            insertPos = i;
            break;
        }
        uint32_t curPrio = (materials != nullptr) ? materials[slots[i]].dielectricPriority : 10u;
        if (newPrio >= curPrio) {
            insertPos = i;
            break;
        }
    }
    for (int i = 3; i > insertPos; --i) {
        slots[i] = slots[i - 1];
    }
    slots[insertPos] = matId;
    return static_cast<uint64_t>(slots[0]) | (static_cast<uint64_t>(slots[1]) << 16u) |
           (static_cast<uint64_t>(slots[2]) << 32u) | (static_cast<uint64_t>(slots[3]) << 48u);
}

PBRT_HD uint64_t RemoveMediumMatId(uint64_t stack, uint16_t matId) {
    uint16_t out[4] = {kAirMediumMatId, kAirMediumMatId, kAirMediumMatId, kAirMediumMatId};
    int w = 0;
    for (int i = 0; i < 4; ++i) {
        uint16_t m = MediumStackAt(stack, i);
        if (m != kAirMediumMatId && m != matId) {
            out[w++] = m;
        }
    }
    return static_cast<uint64_t>(out[0]) | (static_cast<uint64_t>(out[1]) << 16u) |
           (static_cast<uint64_t>(out[2]) << 32u) | (static_cast<uint64_t>(out[3]) << 48u);
}

struct DielectricInterfaceInfo {
    float etaI = 1.0f;
    float etaT = 1.5f;
    uint64_t transmittedStack = kEmptyMediumStack;
    bool isFalseInterface = false;
};

PBRT_HD DielectricInterfaceInfo ResolveDielectricInterface(uint64_t stack, uint32_t hitMatId32,
                                                           bool entering,
                                                           const GpuMaterial* materials) {
    DielectricInterfaceInfo info{};
    uint16_t hitMatId = static_cast<uint16_t>(hitMatId32 & 0xFFFFu);
    const GpuMaterial& hitMat = materials[hitMatId];
    uint16_t topId = TopMediumMatId(stack);

    if (entering) {
        if (topId == kAirMediumMatId) {
            info.etaI = 1.0f;
            info.etaT = hitMat.eta;
            info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
            info.isFalseInterface = false;
        } else {
            const GpuMaterial& topMat = materials[topId];
            if (hitMat.dielectricPriority < topMat.dielectricPriority) {
                info.isFalseInterface = true;
                info.etaI = topMat.eta;
                info.etaT = topMat.eta;
                info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
            } else {
                info.etaI = topMat.eta;
                info.etaT = hitMat.eta;
                info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
                info.isFalseInterface = false;
            }
        }
    } else {
        if (topId != kAirMediumMatId && topId != hitMatId && HasMediumMatId(stack, hitMatId)) {
            info.isFalseInterface = true;
            info.etaI = materials[topId].eta;
            info.etaT = materials[topId].eta;
            info.transmittedStack = RemoveMediumMatId(stack, hitMatId);
        } else {
            uint64_t popped = RemoveMediumMatId(stack, hitMatId);
            uint16_t nextId = TopMediumMatId(popped);
            info.etaI = hitMat.eta;
            info.etaT = (nextId == kAirMediumMatId) ? 1.0f : materials[nextId].eta;
            info.transmittedStack = popped;
            info.isFalseInterface = false;
        }
    }
    return info;
}

PBRT_HD float EvalDielectricEtaAtLambda(const GpuMaterial& mat, const GpuSpectralCurve* curves,
                                        uint32_t curveCount, const float2* spdSamples,
                                        const GpuMaterialSpectral* matSpectral,
                                        uint32_t matSpectralCount, uint16_t matId, float lambdaNm) {
    if (lambdaNm <= 0.0f) return mat.eta;
    if (matSpectral != nullptr && static_cast<uint32_t>(matId) < matSpectralCount &&
        matSpectral[matId].sellmeierSpdId >= 0) {
        return fmaxf(1.01f, EvalSpectralCurve(curves, curveCount, spdSamples,
                                              matSpectral[matId].sellmeierSpdId, lambdaNm));
    }
    if (mat.dispersionAbbe > 0.0f) {
        return CauchyIOR(mat.eta, mat.dispersionAbbe, lambdaNm);
    }
    return mat.eta;
}

PBRT_HD bool IsMaterialDispersive(const GpuMaterial& mat, const GpuMaterialSpectral* matSpectral,
                                  uint32_t matSpectralCount, uint16_t matId) {
    if (mat.dispersionAbbe > 0.0f) return true;
    return matSpectral != nullptr && static_cast<uint32_t>(matId) < matSpectralCount &&
           matSpectral[matId].sellmeierSpdId >= 0;
}

PBRT_HD DielectricInterfaceInfo ResolveDielectricInterfaceSpectral(
    uint64_t stack, uint32_t hitMatId32, bool entering, const GpuMaterial* materials,
    const GpuSpectralCurve* curves, uint32_t curveCount, const float2* spdSamples,
    const GpuMaterialSpectral* matSpectral, uint32_t matSpectralCount, float lambdaNm,
    bool* outIsDispersive = nullptr) {
    if (outIsDispersive != nullptr) *outIsDispersive = false;
    if (lambdaNm <= 0.0f) {
        return ResolveDielectricInterface(stack, hitMatId32, entering, materials);
    }
    DielectricInterfaceInfo info{};
    uint16_t hitMatId = static_cast<uint16_t>(hitMatId32 & 0xFFFFu);
    const GpuMaterial& hitMat = materials[hitMatId];
    float hitEta = EvalDielectricEtaAtLambda(hitMat, curves, curveCount, spdSamples, matSpectral,
                                             matSpectralCount, hitMatId, lambdaNm);
    bool hitDisp = IsMaterialDispersive(hitMat, matSpectral, matSpectralCount, hitMatId);
    uint16_t topId = TopMediumMatId(stack);

    if (entering) {
        if (topId == kAirMediumMatId) {
            info.etaI = 1.0f;
            info.etaT = hitEta;
            info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
            info.isFalseInterface = false;
            if (outIsDispersive != nullptr) *outIsDispersive = hitDisp;
        } else {
            const GpuMaterial& topMat = materials[topId];
            float topEta =
                EvalDielectricEtaAtLambda(topMat, curves, curveCount, spdSamples, matSpectral,
                                          matSpectralCount, topId, lambdaNm);
            bool topDisp = IsMaterialDispersive(topMat, matSpectral, matSpectralCount, topId);
            if (hitMat.dielectricPriority < topMat.dielectricPriority) {
                info.isFalseInterface = true;
                info.etaI = topEta;
                info.etaT = topEta;
                info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
            } else {
                info.etaI = topEta;
                info.etaT = hitEta;
                info.transmittedStack = PushMediumPriority(stack, hitMatId, materials);
                info.isFalseInterface = false;
                if (outIsDispersive != nullptr) *outIsDispersive = (hitDisp || topDisp);
            }
        }
    } else {
        if (topId != kAirMediumMatId && topId != hitMatId && HasMediumMatId(stack, hitMatId)) {
            const GpuMaterial& topMat = materials[topId];
            float topEta =
                EvalDielectricEtaAtLambda(topMat, curves, curveCount, spdSamples, matSpectral,
                                          matSpectralCount, topId, lambdaNm);
            info.isFalseInterface = true;
            info.etaI = topEta;
            info.etaT = topEta;
            info.transmittedStack = RemoveMediumMatId(stack, hitMatId);
        } else {
            uint64_t popped = RemoveMediumMatId(stack, hitMatId);
            uint16_t nextId = TopMediumMatId(popped);
            float nextEta = 1.0f;
            bool nextDisp = false;
            if (nextId != kAirMediumMatId) {
                const GpuMaterial& nextMat = materials[nextId];
                nextEta =
                    EvalDielectricEtaAtLambda(nextMat, curves, curveCount, spdSamples, matSpectral,
                                              matSpectralCount, nextId, lambdaNm);
                nextDisp = IsMaterialDispersive(nextMat, matSpectral, matSpectralCount, nextId);
            }
            info.etaI = hitEta;
            info.etaT = nextEta;
            info.transmittedStack = popped;
            info.isFalseInterface = false;
            if (outIsDispersive != nullptr) *outIsDispersive = (hitDisp || nextDisp);
        }
    }
    return info;
}

PBRT_HD float ResolveIncidentEta(uint64_t stack, const GpuMaterial* materials) {
    uint16_t topId = TopMediumMatId(stack);
    if (topId == kAirMediumMatId || materials == nullptr) return 1.0f;
    return fmaxf(1.0f, materials[topId].eta);
}

PBRT_HD float ResolveIncidentEtaSpectral(uint64_t stack, const GpuMaterial* materials,
                                         const GpuSpectralCurve* curves, uint32_t curveCount,
                                         const float2* spdSamples,
                                         const GpuMaterialSpectral* matSpectral,
                                         uint32_t matSpectralCount, float lambdaNm) {
    uint16_t topId = TopMediumMatId(stack);
    if (topId == kAirMediumMatId || materials == nullptr) return 1.0f;
    return fmaxf(1.0f, EvalDielectricEtaAtLambda(materials[topId], curves, curveCount, spdSamples,
                                                 matSpectral, matSpectralCount, topId, lambdaNm));
}

} // namespace pbrt
