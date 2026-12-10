#pragma once

#include "core/math.cuh"
#include "materials/material.cuh"
#include "media/medium.cuh"
#include "spectral/spectrum.cuh"

#include <cstdint>

namespace pbrt {

inline constexpr int kMaxMediumStackDepth = 8;
inline constexpr uint32_t kAirMediumEntry = 0xFFFFFFFFu;
inline constexpr uint8_t kMediumMetaRefMask = 0x3Fu;
inline constexpr uint8_t kMediumMetaRawBit = 0x40u;
inline constexpr uint8_t kMaxMediumRefCount = 63u;

// Unified 8-slot, 32-bit, reference-counted, deterministic-priority MediumStack.
// Each slot s in [0..7] packs 1 byte into meta at shift (s * 8):
//   bits 0..5 (0x3Fu): refCount (1..63; 0 = empty slot)
//   bit  6    (0x40u): isRawMedium (0 = matId in scene.materials[], 1 = medId in scene.media[])
//   bit  7           : reserved 0
// Slots are kept compacted and strictly sorted by (priority DESC, isRaw ASC, id ASC).
struct MediumStack {
    uint32_t ids[kMaxMediumStackDepth] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint64_t meta = 0ull;
};

PBRT_HD MediumStack MakeEmptyMediumStack() {
    MediumStack st{};
    return st;
}

PBRT_HD MediumStack MakeSingleRawMediumStack(uint32_t medId) {
    MediumStack st{};
    if (medId == kAirMediumEntry) return st;
    st.ids[0] = medId;
    st.meta = static_cast<uint64_t>(1u | kMediumMetaRawBit);
    return st;
}

PBRT_HD MediumStack MakeSingleDielectricMediumStack(uint32_t matId) {
    MediumStack st{};
    if (matId == kAirMediumEntry) return st;
    st.ids[0] = matId;
    st.meta = 1ull;
    return st;
}

PBRT_HD bool MediumStackIsEmpty(const MediumStack& st) {
    return st.meta == 0ull;
}

PBRT_HD uint8_t MediumStackSlotMeta(const MediumStack& st, int s) {
    return static_cast<uint8_t>((st.meta >> (static_cast<uint32_t>(s) * 8u)) & 0xFFull);
}

PBRT_HD uint8_t MediumStackSlotRefCount(const MediumStack& st, int s) {
    return static_cast<uint8_t>(MediumStackSlotMeta(st, s) & kMediumMetaRefMask);
}

PBRT_HD bool MediumStackSlotIsRaw(const MediumStack& st, int s) {
    return (MediumStackSlotMeta(st, s) & kMediumMetaRawBit) != 0u;
}

PBRT_HD uint32_t MediumStackTopId(const MediumStack& st) {
    return (MediumStackSlotRefCount(st, 0) > 0u) ? st.ids[0] : kAirMediumEntry;
}

PBRT_HD bool MediumStackTopIsRaw(const MediumStack& st) {
    return (MediumStackSlotRefCount(st, 0) > 0u) && MediumStackSlotIsRaw(st, 0);
}

PBRT_HD bool MediumStackHasEntry(const MediumStack& st, uint32_t id, bool isRaw) {
    if (st.meta == 0ull || id == kAirMediumEntry) return false;
    bool found = false;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        uint8_t m = MediumStackSlotMeta(st, k);
        uint8_t ref = static_cast<uint8_t>(m & kMediumMetaRefMask);
        bool slotRaw = (m & kMediumMetaRawBit) != 0u;
        if (ref > 0u && st.ids[k] == id && slotRaw == isRaw) {
            found = true;
        }
    }
    return found;
}

PBRT_HD uint32_t MediumEntryPriority(uint32_t id, bool isRaw, const GpuMaterial* materials,
                                     const GpuMedium* media) {
    if (isRaw) {
        return (media != nullptr) ? media[id].priority : 10u;
    }
    return (materials != nullptr) ? materials[id].dielectricPriority : 10u;
}

// Strict total ordering: (priority DESC, isRaw ASC, id ASC).
// Equal-priority ties are 100% deterministic regardless of entry order.
PBRT_HD bool MediumEntryOutranks(uint32_t prioA, bool rawA, uint32_t idA, uint32_t prioB, bool rawB,
                                 uint32_t idB) {
    if (prioA != prioB) return prioA > prioB;
    if (rawA != rawB) return !rawA;
    return idA < idB;
}

PBRT_HD MediumStack PushMediumEntry(MediumStack st, uint32_t id, bool isRaw,
                                    const GpuMaterial* materials, const GpuMedium* media) {
    if (id == kAirMediumEntry) return st;

    int foundSlot = -1;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        uint8_t m = MediumStackSlotMeta(st, k);
        uint8_t ref = static_cast<uint8_t>(m & kMediumMetaRefMask);
        bool slotRaw = (m & kMediumMetaRawBit) != 0u;
        if (ref > 0u && st.ids[k] == id && slotRaw == isRaw && foundSlot < 0) {
            foundSlot = k;
            if (ref < kMaxMediumRefCount) {
                uint8_t newM = static_cast<uint8_t>((ref + 1u) | (m & kMediumMetaRawBit));
                uint32_t shift = static_cast<uint32_t>(k) * 8u;
                st.meta = (st.meta & ~(0xFFull << shift)) | (static_cast<uint64_t>(newM) << shift);
            }
        }
    }
    if (foundSlot >= 0) return st;

    uint32_t newPrio = MediumEntryPriority(id, isRaw, materials, media);
    int insertPos = kMaxMediumStackDepth;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (insertPos == kMaxMediumStackDepth) {
            uint8_t m = MediumStackSlotMeta(st, k);
            uint8_t ref = static_cast<uint8_t>(m & kMediumMetaRefMask);
            if (ref == 0u) {
                insertPos = k;
            } else {
                bool curRaw = (m & kMediumMetaRawBit) != 0u;
                uint32_t curPrio = MediumEntryPriority(st.ids[k], curRaw, materials, media);
                if (MediumEntryOutranks(newPrio, isRaw, id, curPrio, curRaw, st.ids[k])) {
                    insertPos = k;
                }
            }
        }
    }
    if (insertPos >= kMaxMediumStackDepth) return st;

    uint32_t prevId = id;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (k >= insertPos) {
            uint32_t cur = st.ids[k];
            st.ids[k] = prevId;
            prevId = cur;
        }
    }
    uint32_t shift = static_cast<uint32_t>(insertPos) * 8u;
    uint64_t lowMask = (insertPos == 0) ? 0ull : ((1ull << shift) - 1ull);
    uint64_t low = st.meta & lowMask;
    uint64_t high = (st.meta & ~lowMask) << 8u;
    uint8_t newMeta = static_cast<uint8_t>(1u | (isRaw ? kMediumMetaRawBit : 0u));
    st.meta = low | (static_cast<uint64_t>(newMeta) << shift) | high;
    return st;
}

PBRT_HD MediumStack RemoveMediumEntry(MediumStack st, uint32_t id, bool isRaw) {
    if (st.meta == 0ull || id == kAirMediumEntry) return st;

    int removePos = -1;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (removePos < 0) {
            uint8_t m = MediumStackSlotMeta(st, k);
            uint8_t ref = static_cast<uint8_t>(m & kMediumMetaRefMask);
            bool slotRaw = (m & kMediumMetaRawBit) != 0u;
            if (ref > 0u && st.ids[k] == id && slotRaw == isRaw) {
                if (ref > 1u) {
                    uint8_t newM = static_cast<uint8_t>((ref - 1u) | (m & kMediumMetaRawBit));
                    uint32_t shift = static_cast<uint32_t>(k) * 8u;
                    st.meta =
                        (st.meta & ~(0xFFull << shift)) | (static_cast<uint64_t>(newM) << shift);
                    return st;
                }
                removePos = k;
            }
        }
    }
    if (removePos < 0) return st;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth - 1; ++k) {
        if (k >= removePos) {
            st.ids[k] = st.ids[k + 1];
        }
    }
    st.ids[kMaxMediumStackDepth - 1] = 0u;

    uint32_t shift = static_cast<uint32_t>(removePos) * 8u;
    uint64_t lowMask = (removePos == 0) ? 0ull : ((1ull << shift) - 1ull);
    uint64_t low = st.meta & lowMask;
    uint64_t high = (removePos < kMaxMediumStackDepth - 1) ? ((st.meta >> 8u) & ~lowMask) : 0ull;
    st.meta = low | high;
    return st;
}

// ---------------------------------------------------------------------------
// SoA Queue Load / Store / Copy Helpers (ZERO ids reads/writes for air rays)
// ---------------------------------------------------------------------------
PBRT_HD MediumStack LoadMediumStack(const uint32_t* ids, const uint64_t* meta, uint32_t cap,
                                    uint32_t slot) {
    MediumStack st{};
    if (meta == nullptr) return st;
    uint64_t m = meta[slot];
    st.meta = m;
    if (m == 0ull || ids == nullptr) return st;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (((m >> (static_cast<uint32_t>(k) * 8u)) & kMediumMetaRefMask) != 0u) {
            st.ids[k] = ids[static_cast<size_t>(k) * cap + slot];
        }
    }
    return st;
}

PBRT_HD void StoreMediumStack(uint32_t* ids, uint64_t* meta, uint32_t cap, uint32_t slot,
                              const MediumStack& st) {
    if (meta == nullptr) return;
    uint64_t m = st.meta;
    meta[slot] = m;
    if (m == 0ull || ids == nullptr) return;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (((m >> (static_cast<uint32_t>(k) * 8u)) & kMediumMetaRefMask) != 0u) {
            ids[static_cast<size_t>(k) * cap + slot] = st.ids[k];
        }
    }
}

PBRT_HD void CopyMediumStackSlot(uint32_t* dstIds, uint64_t* dstMeta, uint32_t dstCap,
                                 uint32_t dstSlot, const uint32_t* srcIds, const uint64_t* srcMeta,
                                 uint32_t srcCap, uint32_t srcSlot) {
    if (dstMeta == nullptr) return;
    if (srcMeta == nullptr) {
        dstMeta[dstSlot] = 0ull;
        return;
    }
    uint64_t m = srcMeta[srcSlot];
    dstMeta[dstSlot] = m;
    if (m == 0ull || dstIds == nullptr || srcIds == nullptr) return;
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        if (((m >> (static_cast<uint32_t>(k) * 8u)) & kMediumMetaRefMask) == 0u) break;
        dstIds[static_cast<size_t>(k) * dstCap + dstSlot] =
            srcIds[static_cast<size_t>(k) * srcCap + srcSlot];
    }
}

// Fast dielectric inspection helper (skips raw media & kInterface slots; ZERO ids reads for air)
PBRT_HD uint32_t LoadTopDielectricMatId(const uint32_t* ids, const uint64_t* meta, uint32_t cap,
                                        uint32_t slot, const GpuMaterial* materials = nullptr) {
    if (meta == nullptr || ids == nullptr) return kAirMediumEntry;
    uint64_t m = meta[slot];
    if (m == 0ull) return kAirMediumEntry;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        uint8_t mk = static_cast<uint8_t>((m >> (static_cast<uint32_t>(k) * 8u)) & 0xFFull);
        if ((mk & kMediumMetaRefMask) == 0u) break;
        if ((mk & kMediumMetaRawBit) != 0u) continue;
        uint32_t id = ids[static_cast<size_t>(k) * cap + slot];
        if (materials != nullptr &&
            static_cast<MaterialType>(materials[id].type) == MaterialType::kInterface) {
            continue;
        }
        return id;
    }
    return kAirMediumEntry;
}

PBRT_HD int32_t LoadTopMediumId(const uint32_t* ids, const uint64_t* meta, uint32_t slot,
                                const GpuMaterial* materials, const GpuMaterialExt* matExt,
                                uint32_t matExtCount = 0xFFFFFFFFu) {
    if (meta == nullptr || ids == nullptr) return -1;
    uint64_t m = meta[slot];
    uint8_t m0 = static_cast<uint8_t>(m & 0xFFull);
    if ((m0 & kMediumMetaRefMask) == 0u) return -1;
    uint32_t topId = ids[slot];
    if ((m0 & kMediumMetaRawBit) != 0u) return static_cast<int32_t>(topId);
    if (matExt != nullptr && topId < matExtCount &&
        (materials == nullptr || (materials[topId].flags & kMatFlagHasExt) != 0u)) {
        return matExt[topId].insideMediumId;
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Unified MediumInterface & Nested Dielectric Resolution
// ---------------------------------------------------------------------------
PBRT_HD int32_t ResolveTopMediumId(const MediumStack& st, const GpuMaterial* materials,
                                   const GpuMaterialExt* matExt,
                                   uint32_t matExtCount = 0xFFFFFFFFu) {
    if (st.meta == 0ull) return -1;
    uint8_t m0 = MediumStackSlotMeta(st, 0);
    if ((m0 & kMediumMetaRefMask) == 0u) return -1;
    uint32_t topId = st.ids[0];
    if ((m0 & kMediumMetaRawBit) != 0u) return static_cast<int32_t>(topId);
    if (matExt != nullptr && topId < matExtCount &&
        (materials == nullptr || (materials[topId].flags & kMatFlagHasExt) != 0u)) {
        return matExt[topId].insideMediumId;
    }
    return -1;
}

PBRT_HD uint32_t ResolveTopDielectricMatId(const MediumStack& st,
                                           const GpuMaterial* materials = nullptr) {
    if (st.meta == 0ull) return kAirMediumEntry;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int k = 0; k < kMaxMediumStackDepth; ++k) {
        uint8_t mk = MediumStackSlotMeta(st, k);
        if ((mk & kMediumMetaRefMask) == 0u) break;
        if ((mk & kMediumMetaRawBit) != 0u) continue;
        uint32_t id = st.ids[k];
        if (materials != nullptr &&
            static_cast<MaterialType>(materials[id].type) == MaterialType::kInterface) {
            continue;
        }
        return id;
    }
    return kAirMediumEntry;
}

PBRT_HD float EvalDielectricEtaAtLambda(const GpuMaterial& mat, const GpuSpectralCurve* curves,
                                        uint32_t curveCount, const float2* spdSamples,
                                        const GpuMaterialSpectral* matSpectral,
                                        uint32_t matSpectralCount, uint32_t matId, float lambdaNm) {
    if (lambdaNm <= 0.0f) return mat.eta;
    if (matSpectral != nullptr && matId < matSpectralCount &&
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
                                  uint32_t matSpectralCount, uint32_t matId) {
    if (mat.dispersionAbbe > 0.0f) return true;
    return matSpectral != nullptr && matId < matSpectralCount &&
           matSpectral[matId].sellmeierSpdId >= 0;
}

PBRT_HD float ResolveIncidentEta(const MediumStack& stack, const GpuMaterial* materials) {
    uint32_t topId = ResolveTopDielectricMatId(stack, materials);
    if (topId == kAirMediumEntry || materials == nullptr) return 1.0f;
    return fmaxf(1.0f, materials[topId].eta);
}

PBRT_HD float ResolveIncidentEtaFromTopMatId(uint32_t topDielectricMatId,
                                             const GpuMaterial* materials) {
    if (topDielectricMatId == kAirMediumEntry || materials == nullptr) return 1.0f;
    return fmaxf(1.0f, materials[topDielectricMatId].eta);
}

PBRT_HD float ResolveIncidentEtaSpectralFromTopMatId(uint32_t topDielectricMatId,
                                                     const GpuMaterial* materials,
                                                     const GpuSpectralCurve* curves,
                                                     uint32_t curveCount, const float2* spdSamples,
                                                     const GpuMaterialSpectral* matSpectral,
                                                     uint32_t matSpectralCount, float lambdaNm) {
    if (topDielectricMatId == kAirMediumEntry || materials == nullptr) return 1.0f;
    return fmaxf(1.0f, EvalDielectricEtaAtLambda(materials[topDielectricMatId], curves, curveCount,
                                                 spdSamples, matSpectral, matSpectralCount,
                                                 topDielectricMatId, lambdaNm));
}

PBRT_HD float ResolveIncidentEtaSpectral(const MediumStack& stack, const GpuMaterial* materials,
                                         const GpuSpectralCurve* curves, uint32_t curveCount,
                                         const float2* spdSamples,
                                         const GpuMaterialSpectral* matSpectral,
                                         uint32_t matSpectralCount, float lambdaNm) {
    uint32_t topId = ResolveTopDielectricMatId(stack, materials);
    return ResolveIncidentEtaSpectralFromTopMatId(topId, materials, curves, curveCount, spdSamples,
                                                  matSpectral, matSpectralCount, lambdaNm);
}

struct DielectricInterfaceInfo {
    float etaI = 1.0f;
    float etaT = 1.5f;
    MediumStack transmittedStack{};
    uint32_t etaIMatId = kAirMediumEntry;
    uint32_t etaTMatId = kAirMediumEntry;
    bool isFalseInterface = false;
};

PBRT_HD DielectricInterfaceInfo ResolveDielectricInterface(const MediumStack& stack,
                                                           uint32_t hitMatId32, bool entering,
                                                           const GpuMaterial* materials,
                                                           const GpuMedium* media = nullptr) {
    DielectricInterfaceInfo info{};
    const GpuMaterial& hitMat = materials[hitMatId32];
    uint32_t topDielId = ResolveTopDielectricMatId(stack, materials);

    if (entering) {
        info.transmittedStack = PushMediumEntry(stack, hitMatId32, false, materials, media);
        if (topDielId == kAirMediumEntry) {
            info.etaI = 1.0f;
            info.etaT = hitMat.eta;
            info.etaIMatId = kAirMediumEntry;
            info.etaTMatId = hitMatId32;
            info.isFalseInterface = false;
        } else {
            uint32_t topPrio = materials[topDielId].dielectricPriority;
            float topEta = materials[topDielId].eta;
            bool sameEntry = (topDielId == hitMatId32);
            bool hitWins = !sameEntry && MediumEntryOutranks(hitMat.dielectricPriority, false,
                                                             hitMatId32, topPrio, false, topDielId);
            if (!hitWins) {
                info.isFalseInterface = true;
                info.etaI = topEta;
                info.etaT = topEta;
                info.etaIMatId = topDielId;
                info.etaTMatId = topDielId;
            } else {
                info.etaI = topEta;
                info.etaT = hitMat.eta;
                info.etaIMatId = topDielId;
                info.etaTMatId = hitMatId32;
                info.isFalseInterface = false;
            }
        }
    } else {
        if (topDielId != kAirMediumEntry && topDielId != hitMatId32 &&
            MediumStackHasEntry(stack, hitMatId32, false)) {
            float topEta = materials[topDielId].eta;
            info.isFalseInterface = true;
            info.etaI = topEta;
            info.etaT = topEta;
            info.etaIMatId = topDielId;
            info.etaTMatId = topDielId;
            info.transmittedStack = RemoveMediumEntry(stack, hitMatId32, false);
        } else {
            MediumStack popped = RemoveMediumEntry(stack, hitMatId32, false);
            uint32_t nextDielId = ResolveTopDielectricMatId(popped, materials);
            if (nextDielId == hitMatId32) {
                // RefCount decremented from >=2 to >=1: still inside same dielectric.
                info.isFalseInterface = true;
                info.etaI = hitMat.eta;
                info.etaT = hitMat.eta;
                info.etaIMatId = hitMatId32;
                info.etaTMatId = hitMatId32;
                info.transmittedStack = popped;
            } else {
                info.etaI = hitMat.eta;
                info.etaT = (nextDielId == kAirMediumEntry) ? 1.0f : materials[nextDielId].eta;
                info.etaIMatId = hitMatId32;
                info.etaTMatId = nextDielId;
                info.transmittedStack = popped;
                info.isFalseInterface = false;
            }
        }
    }
    return info;
}

PBRT_HD DielectricInterfaceInfo ResolveDielectricInterfaceSpectral(
    const MediumStack& stack, uint32_t hitMatId32, bool entering, const GpuMaterial* materials,
    const GpuSpectralCurve* curves, uint32_t curveCount, const float2* spdSamples,
    const GpuMaterialSpectral* matSpectral, uint32_t matSpectralCount, float lambdaNm,
    bool* outIsDispersive = nullptr, const GpuMedium* media = nullptr) {
    if (outIsDispersive != nullptr) *outIsDispersive = false;
    if (lambdaNm <= 0.0f) {
        return ResolveDielectricInterface(stack, hitMatId32, entering, materials, media);
    }
    DielectricInterfaceInfo info =
        ResolveDielectricInterface(stack, hitMatId32, entering, materials, media);
    info.etaI =
        ResolveIncidentEtaSpectralFromTopMatId(info.etaIMatId, materials, curves, curveCount,
                                               spdSamples, matSpectral, matSpectralCount, lambdaNm);
    info.etaT =
        ResolveIncidentEtaSpectralFromTopMatId(info.etaTMatId, materials, curves, curveCount,
                                               spdSamples, matSpectral, matSpectralCount, lambdaNm);
    if (outIsDispersive != nullptr && !info.isFalseInterface) {
        bool dispI = (info.etaIMatId != kAirMediumEntry) &&
                     IsMaterialDispersive(materials[info.etaIMatId], matSpectral, matSpectralCount,
                                          info.etaIMatId);
        bool dispT = (info.etaTMatId != kAirMediumEntry) &&
                     IsMaterialDispersive(materials[info.etaTMatId], matSpectral, matSpectralCount,
                                          info.etaTMatId);
        *outIsDispersive = (dispI || dispT);
    }
    return info;
}

// Symmetric outsideMediumId handling on dielectric transmission.
PBRT_HD MediumStack TransitionDielectricMediumStack(MediumStack stack, uint32_t matId,
                                                    bool entering, const GpuMaterial* materials,
                                                    const GpuMaterialExt* matExt,
                                                    uint32_t matExtCount, const GpuMedium* media) {
    int32_t outMed = -1;
    if (matExt != nullptr && matId < matExtCount &&
        (materials == nullptr || (materials[matId].flags & kMatFlagHasExt) != 0u)) {
        outMed = matExt[matId].outsideMediumId;
    }
    if (entering) {
        if (outMed >= 0 && MediumStackHasEntry(stack, static_cast<uint32_t>(outMed), true)) {
            stack = RemoveMediumEntry(stack, static_cast<uint32_t>(outMed), true);
        }
        stack = PushMediumEntry(stack, matId, false, materials, media);
    } else {
        stack = RemoveMediumEntry(stack, matId, false);
        if (outMed >= 0) {
            stack = PushMediumEntry(stack, static_cast<uint32_t>(outMed), true, materials, media);
        }
    }
    return stack;
}

// Symmetric transition for kInterface null boundary surfaces and shadow-ray boundary crossings.
PBRT_HD MediumStack ResolveMediumInterfaceTransition(MediumStack stack, uint32_t hitMatId,
                                                     bool entering, const GpuMaterial* materials,
                                                     const GpuMaterialExt* matExt,
                                                     uint32_t matExtCount, const GpuMedium* media) {
    int32_t inMed = -1;
    int32_t outMed = -1;
    bool hasMatAtten = false;
    bool isInterfaceMat = false;
    if (materials != nullptr) {
        isInterfaceMat =
            (static_cast<MaterialType>(materials[hitMatId].type) == MaterialType::kInterface);
        const Vec3f& sig = materials[hitMatId].attenuationSigma;
        hasMatAtten = (sig.x > 0.0f || sig.y > 0.0f || sig.z > 0.0f);
        if (matExt != nullptr && hitMatId < matExtCount &&
            (materials[hitMatId].flags & kMatFlagHasExt) != 0u) {
            inMed = matExt[hitMatId].insideMediumId;
            outMed = matExt[hitMatId].outsideMediumId;
        }
    } else if (matExt != nullptr && hitMatId < matExtCount) {
        inMed = matExt[hitMatId].insideMediumId;
        outMed = matExt[hitMatId].outsideMediumId;
    }

    if (entering) {
        if (outMed >= 0 && MediumStackHasEntry(stack, static_cast<uint32_t>(outMed), true)) {
            stack = RemoveMediumEntry(stack, static_cast<uint32_t>(outMed), true);
        }
        if (isInterfaceMat) {
            if (inMed >= 0) {
                stack =
                    PushMediumEntry(stack, static_cast<uint32_t>(inMed), true, materials, media);
            }
        } else if (inMed >= 0 || hasMatAtten) {
            stack = PushMediumEntry(stack, hitMatId, false, materials, media);
        }
    } else {
        if (isInterfaceMat) {
            if (inMed >= 0 && MediumStackHasEntry(stack, static_cast<uint32_t>(inMed), true)) {
                stack = RemoveMediumEntry(stack, static_cast<uint32_t>(inMed), true);
            } else if (MediumStackHasEntry(stack, hitMatId, false)) {
                stack = RemoveMediumEntry(stack, hitMatId, false);
            }
        } else if (MediumStackHasEntry(stack, hitMatId, false)) {
            stack = RemoveMediumEntry(stack, hitMatId, false);
        } else if (inMed >= 0 && MediumStackHasEntry(stack, static_cast<uint32_t>(inMed), true)) {
            stack = RemoveMediumEntry(stack, static_cast<uint32_t>(inMed), true);
        }
        if (outMed >= 0) {
            stack = PushMediumEntry(stack, static_cast<uint32_t>(outMed), true, materials, media);
        }
    }
    return stack;
}

} // namespace pbrt
