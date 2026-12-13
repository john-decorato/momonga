#include "camera/gpu_camera.cuh"
#include "color/color_spaces.cuh"
#include "gpu/postprocess.cuh"
#include "gpu/wavefront_common.cuh"

namespace pbrt {
namespace kernels {

PBRT_D_NOINLINE void ResolvePassFilmPixel(const FilmBuffer::View& film, uint32_t pix,
                                          uint32_t spp) {
    const GpuPassFilmView* pf = film.passFilm;
    if (pf == nullptr) return;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    uint32_t base = pix * 3u;
    float alpha = 0.0f;
    if ((pf->passAovFlags & kPassAovAlpha) != 0u && pf->alphaAccum != nullptr) {
        alpha = pf->alphaAccum[pix] * invSpp;
    }
    if ((pf->passAovFlags & kPassAovShadowCatcher) != 0u && pf->scSamples != nullptr) {
        uint32_t scSmp = pf->scSamples[pix];
        if (scSmp > 0u) {
            float scFrac = fminf(1.0f, static_cast<float>(scSmp) * invSpp);
            float invSc = 1.0f / static_cast<float>(scSmp);
            float uR = (pf->scUnoccR != nullptr) ? pf->scUnoccR[pix] : 0.0f;
            float uG = (pf->scUnoccG != nullptr) ? pf->scUnoccG[pix] : 0.0f;
            float uB = (pf->scUnoccB != nullptr) ? pf->scUnoccB[pix] : 0.0f;
            float lR = (pf->scLitR != nullptr) ? pf->scLitR[pix] : 0.0f;
            float lG = (pf->scLitG != nullptr) ? pf->scLitG[pix] : 0.0f;
            float lB = (pf->scLitB != nullptr) ? pf->scLitB[pix] : 0.0f;
            Vec3f ratio((uR > 1e-6f) ? Clamp(lR / uR, 0.0f, 1.0f) : 1.0f,
                        (uG > 1e-6f) ? Clamp(lG / uG, 0.0f, 1.0f) : 1.0f,
                        (uB > 1e-6f) ? Clamp(lB / uB, 0.0f, 1.0f) : 1.0f);
            if (pf->linearShadowCatcher != nullptr) {
                pf->linearShadowCatcher[base + 0u] = ratio.x;
                pf->linearShadowCatcher[base + 1u] = ratio.y;
                pf->linearShadowCatcher[base + 2u] = ratio.z;
            }
            float scAlpha = Clamp(1.0f - Luminance(ratio), 0.0f, 1.0f);
            alpha = Clamp(alpha + scFrac * scAlpha, 0.0f, 1.0f);
            Vec3f bgAvg(((pf->scBgR != nullptr) ? pf->scBgR[pix] : 0.0f) * invSc,
                        ((pf->scBgG != nullptr) ? pf->scBgG[pix] : 0.0f) * invSc,
                        ((pf->scBgB != nullptr) ? pf->scBgB[pix] : 0.0f) * invSc);
            Vec3f scComp = bgAvg * ratio * scFrac;
            film.linearColor[base + 0u] = fmaxf(0.0f, film.linearColor[base + 0u] + scComp.x);
            film.linearColor[base + 1u] = fmaxf(0.0f, film.linearColor[base + 1u] + scComp.y);
            film.linearColor[base + 2u] = fmaxf(0.0f, film.linearColor[base + 2u] + scComp.z);
        } else if (pf->linearShadowCatcher != nullptr) {
            pf->linearShadowCatcher[base + 0u] = 1.0f;
            pf->linearShadowCatcher[base + 1u] = 1.0f;
            pf->linearShadowCatcher[base + 2u] = 1.0f;
        }
    }
    if ((pf->passAovFlags & kPassAovAlpha) != 0u && pf->linearAlpha != nullptr) {
        pf->linearAlpha[pix] = Clamp(alpha, 0.0f, 1.0f);
    }
}

PBRT_D void ResolvePixelAOV(FilmBuffer::View film, uint32_t pix, const GpuCamera& curCam,
                            const GpuCamera& prevCam, bool hasPrevCam) {
    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : film.sampleCount;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    float wSum = (film.filterWeightSum != nullptr) ? film.filterWeightSum[pix] : 0.0f;
    float invW = (fabsf(wSum) > 1e-4f) ? (1.0f / wSum) : invSpp;
    uint32_t hits = (film.hitSamples != nullptr) ? film.hitSamples[pix] : spp;
    float invHits = (hits > 0u) ? (1.0f / static_cast<float>(hits)) : 0.0f;
    uint32_t base = pix * 3u;

    float totR = fmaxf(0.0f, film.accumR[pix] * invW);
    float totG = fmaxf(0.0f, film.accumG[pix] * invW);
    float totB = fmaxf(0.0f, film.accumB[pix] * invW);
    film.linearColor[base + 0u] = totR;
    film.linearColor[base + 1u] = totG;
    film.linearColor[base + 2u] = totB;

    if (film.linearDirect != nullptr && film.directR != nullptr) {
        float dirR = fmaxf(0.0f, film.directR[pix] * invW);
        float dirG = fmaxf(0.0f, film.directG[pix] * invW);
        float dirB = fmaxf(0.0f, film.directB[pix] * invW);
        film.linearDirect[base + 0u] = dirR;
        film.linearDirect[base + 1u] = dirG;
        film.linearDirect[base + 2u] = dirB;
        if (film.linearIndirect != nullptr) {
            film.linearIndirect[base + 0u] = fmaxf(0.0f, totR - dirR);
            film.linearIndirect[base + 1u] = fmaxf(0.0f, totG - dirG);
            film.linearIndirect[base + 2u] = fmaxf(0.0f, totB - dirB);
        }
    }
    if (film.linearVolume != nullptr && film.volumeR != nullptr) {
        film.linearVolume[base + 0u] = fmaxf(0.0f, film.volumeR[pix] * invW);
        film.linearVolume[base + 1u] = fmaxf(0.0f, film.volumeG[pix] * invW);
        film.linearVolume[base + 2u] = fmaxf(0.0f, film.volumeB[pix] * invW);
    }
    if (film.linearVolumeScatter != nullptr && film.volumeScatterR != nullptr) {
        film.linearVolumeScatter[base + 0u] = fmaxf(0.0f, film.volumeScatterR[pix] * invW);
        film.linearVolumeScatter[base + 1u] = fmaxf(0.0f, film.volumeScatterG[pix] * invW);
        film.linearVolumeScatter[base + 2u] = fmaxf(0.0f, film.volumeScatterB[pix] * invW);
    }

    film.linearAlbedo[base + 0u] = Clamp(film.albedoR[pix] * invHits, 0.0f, 1.0f);
    film.linearAlbedo[base + 1u] = Clamp(film.albedoG[pix] * invHits, 0.0f, 1.0f);
    film.linearAlbedo[base + 2u] = Clamp(film.albedoB[pix] * invHits, 0.0f, 1.0f);

    Vec3f n(film.normalX[pix] * invHits, film.normalY[pix] * invHits, film.normalZ[pix] * invHits);
    float nLen = Length(n);
    if (nLen > 1e-6f) {
        n = n / nLen;
    }
    film.linearNormal[base + 0u] = n.x;
    film.linearNormal[base + 1u] = n.y;
    film.linearNormal[base + 2u] = n.z;

    if (film.linearPos != nullptr && film.posX != nullptr) {
        film.linearPos[base + 0u] = film.posX[pix] * invHits;
        film.linearPos[base + 1u] = film.posY[pix] * invHits;
        film.linearPos[base + 2u] = film.posZ[pix] * invHits;
    }
    if (film.linearDepth != nullptr && film.depthAccum != nullptr) {
        film.linearDepth[pix] = film.depthAccum[pix] * invHits;
    }
    if (film.linearRoughness != nullptr && film.roughAccum != nullptr) {
        film.linearRoughness[pix] = Clamp(film.roughAccum[pix] * invHits, 0.0f, 1.0f);
    }
    if (film.linearMetallic != nullptr && film.metalAccum != nullptr) {
        film.linearMetallic[pix] = Clamp(film.metalAccum[pix] * invHits, 0.0f, 1.0f);
    }
    if (film.linearObjectId != nullptr && film.objectId != nullptr) {
        film.linearObjectId[pix] = (hits > 0u) ? static_cast<float>(film.objectId[pix]) : 0.0f;
    }
    if (film.linearMotion != nullptr) {
        float mvX = (film.motionX != nullptr) ? (film.motionX[pix] * invHits) : 0.0f;
        float mvY = (film.motionY != nullptr) ? (film.motionY[pix] * invHits) : 0.0f;
        if (hits > 0u && hasPrevCam && film.posX != nullptr) {
            Point3f pWorld(film.posX[pix] * invHits, film.posY[pix] * invHits,
                           film.posZ[pix] * invHits);
            float curPx = 0.0f;
            float curPy = 0.0f;
            float prevPx = 0.0f;
            float prevPy = 0.0f;
            if (ProjectWorldToPixelFloat(curCam, pWorld, film.activeWidth, film.activeHeight,
                                         &curPx, &curPy) &&
                ProjectWorldToPixelFloat(prevCam, pWorld, film.activeWidth, film.activeHeight,
                                         &prevPx, &prevPy)) {
                mvX += curPx - prevPx;
                mvY += curPy - prevPy;
            }
        }
        film.linearMotion[pix * 2u + 0u] = mvX;
        film.linearMotion[pix * 2u + 1u] = mvY;
    }
    if (film.passFilm != nullptr) {
        ResolvePassFilmPixel(film, pix, spp);
    }
}

__global__ __launch_bounds__(256, 4) void ResolveAOVsKernel(FilmBuffer::View film, GpuCamera curCam,
                                                            GpuCamera prevCam, bool hasPrevCam) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = film.activeWidth * film.activeHeight;
    if (i >= total) return;
    ResolvePixelAOV(film, i, curCam, prevCam, hasPrevCam);
}

__global__ __launch_bounds__(128, 6) void ResolveAOVsTileKernel(FilmBuffer::View film,
                                                                RenderTile tile, GpuCamera curCam,
                                                                GpuCamera prevCam,
                                                                bool hasPrevCam) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    ResolvePixelAOV(film, y * film.activeWidth + x, curCam, prevCam, hasPrevCam);
}

__global__ __launch_bounds__(128, 6) void ResolveLightGroupsAndLpeKernel(FilmBuffer::View film,
                                                                         RenderTile tile) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    const GpuPassFilmView* pf = film.passFilm;
    if (pf == nullptr) return;
    uint32_t pix = y * film.activeWidth + x;
    if (pix >= pf->filmPixelCount) return;

    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : film.sampleCount;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    float wSum = (film.filterWeightSum != nullptr) ? film.filterWeightSum[pix] : 0.0f;
    float invW = (fabsf(wSum) > 1e-4f) ? (1.0f / wSum) : invSpp;
    uint32_t planePixels = pf->filmPixelCount;

    if ((pf->passAovFlags & kPassAovLightGroups) != 0u && pf->lightGroupAccum != nullptr &&
        pf->linearLightGroups != nullptr) {
        uint32_t nGrp =
            (pf->lightGroupCount < kMaxLightGroups) ? pf->lightGroupCount : kMaxLightGroups;
        for (uint32_t g = 0u; g < nGrp; ++g) {
            size_t base = (static_cast<size_t>(g) * planePixels + pix) * 3u;
            pf->linearLightGroups[base + 0u] = fmaxf(0.0f, pf->lightGroupAccum[base + 0u] * invW);
            pf->linearLightGroups[base + 1u] = fmaxf(0.0f, pf->lightGroupAccum[base + 1u] * invW);
            pf->linearLightGroups[base + 2u] = fmaxf(0.0f, pf->lightGroupAccum[base + 2u] * invW);
        }
    }

    if ((pf->passAovFlags & kPassAovLpe) != 0u && pf->lpeAccum != nullptr &&
        pf->linearLpe != nullptr) {
        uint32_t nLpe = (pf->lpeCount < kMaxLpeAovs) ? pf->lpeCount : kMaxLpeAovs;
        for (uint32_t k = 0u; k < nLpe; ++k) {
            size_t base = (static_cast<size_t>(k) * planePixels + pix) * 3u;
            pf->linearLpe[base + 0u] = fmaxf(0.0f, pf->lpeAccum[base + 0u] * invW);
            pf->linearLpe[base + 1u] = fmaxf(0.0f, pf->lpeAccum[base + 1u] * invW);
            pf->linearLpe[base + 2u] = fmaxf(0.0f, pf->lpeAccum[base + 2u] * invW);
        }
    }
}

PBRT_D void ResolveCryptoChannelSet(const uint2* slots, float* linearOut, uint32_t pix,
                                    uint32_t planePixels, float invSpp) {
    if (slots == nullptr || linearOut == nullptr) return;
    const uint2* row = slots + static_cast<size_t>(pix) * kCryptoMaxSlots;
    uint2 arr[kCryptoMaxSlots];
#pragma unroll
    for (uint32_t i = 0u; i < kCryptoMaxSlots; ++i) {
        arr[i] = row[i];
    }
#pragma unroll
    for (uint32_t pass = 0u; pass < kCryptoMaxSlots - 1u; ++pass) {
#pragma unroll
        for (uint32_t j = 0u; j < kCryptoMaxSlots - 1u; ++j) {
            bool swap = (arr[j + 1u].y > arr[j].y) ||
                        (arr[j + 1u].y == arr[j].y && arr[j + 1u].x > arr[j].x);
            if (swap) {
                uint2 tmp = arr[j];
                arr[j] = arr[j + 1u];
                arr[j + 1u] = tmp;
            }
        }
    }
#pragma unroll
    for (uint32_t l = 0u; l < kCryptoLayerCount; ++l) {
        size_t outIdx = (static_cast<size_t>(l) * planePixels + pix) * 4u;
        uint2 r0 = arr[l * kCryptoRanksPerLayer + 0u];
        uint2 r1 = arr[l * kCryptoRanksPerLayer + 1u];
        bool v0 = (r0.y > 0u && invSpp > 0.0f);
        bool v1 = (r1.y > 0u && invSpp > 0.0f);
        linearOut[outIdx + 0u] = v0 ? CryptoBitsToFloat(r0.x) : 0.0f;
        linearOut[outIdx + 1u] = v0 ? Clamp(static_cast<float>(r0.y) * invSpp, 0.0f, 1.0f) : 0.0f;
        linearOut[outIdx + 2u] = v1 ? CryptoBitsToFloat(r1.x) : 0.0f;
        linearOut[outIdx + 3u] = v1 ? Clamp(static_cast<float>(r1.y) * invSpp, 0.0f, 1.0f) : 0.0f;
    }
}

__global__ __launch_bounds__(128, 6) void ResolveCryptomatteKernel(FilmBuffer::View film,
                                                                   RenderTile tile) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    const GpuPassFilmView* pf = film.passFilm;
    if (pf == nullptr || (pf->passAovFlags & kPassAovCryptomatte) == 0u) return;
    uint32_t pix = y * film.activeWidth + x;
    if (pix >= pf->filmPixelCount) return;

    uint32_t spp = (film.pixelSamples != nullptr) ? film.pixelSamples[pix] : film.sampleCount;
    float invSpp = (spp > 0u) ? (1.0f / static_cast<float>(spp)) : 0.0f;
    ResolveCryptoChannelSet(pf->cryptoObjSlots, pf->linearCryptoObj, pix, pf->filmPixelCount,
                            invSpp);
    ResolveCryptoChannelSet(pf->cryptoMatSlots, pf->linearCryptoMat, pix, pf->filmPixelCount,
                            invSpp);
}

PBRT_D Vec3f ViridisColormap(float t) {
    t = Clamp(t, 0.0f, 1.0f);
    if (t < 0.25f) {
        return Lerp(t * 4.0f, Vec3f(0.267f, 0.005f, 0.329f), Vec3f(0.230f, 0.322f, 0.545f));
    }
    if (t < 0.50f) {
        return Lerp((t - 0.25f) * 4.0f, Vec3f(0.230f, 0.322f, 0.545f),
                    Vec3f(0.129f, 0.569f, 0.549f));
    }
    if (t < 0.75f) {
        return Lerp((t - 0.50f) * 4.0f, Vec3f(0.129f, 0.569f, 0.549f),
                    Vec3f(0.369f, 0.788f, 0.384f));
    }
    return Lerp((t - 0.75f) * 4.0f, Vec3f(0.369f, 0.788f, 0.384f), Vec3f(0.992f, 0.906f, 0.145f));
}

PBRT_D float FetchFilmAlpha(const FilmBuffer::View& film, uint32_t pix) {
    if (film.passFilm != nullptr && film.passFilm->linearAlpha != nullptr) {
        return Clamp(film.passFilm->linearAlpha[pix], 0.0f, 1.0f);
    }
    if (film.hitSamples != nullptr && film.pixelSamples != nullptr && film.pixelSamples[pix] > 0u) {
        return Clamp(static_cast<float>(film.hitSamples[pix]) /
                         static_cast<float>(film.pixelSamples[pix]),
                     0.0f, 1.0f);
    }
    return 0.0f;
}

PBRT_D Vec3f FetchFilmAOV(const FilmBuffer::View& film, uint32_t pix, AOVViewMode aovMode,
                          bool hasDenoised) {
    uint32_t base = pix * 3u;
    if (aovMode == AOVViewMode::kAlbedo) {
        return Vec3f(film.linearAlbedo[base], film.linearAlbedo[base + 1u],
                     film.linearAlbedo[base + 2u]);
    }
    if (aovMode == AOVViewMode::kNormal) {
        return Vec3f(film.linearNormal[base], film.linearNormal[base + 1u],
                     film.linearNormal[base + 2u]) *
                   0.5f +
               Vec3f(0.5f);
    }
    if (aovMode == AOVViewMode::kDepth) {
        float d = (film.linearDepth != nullptr) ? film.linearDepth[pix] : 0.0f;
        float v = 1.0f / (1.0f + 0.1f * fmaxf(0.0f, d));
        return Vec3f(v);
    }
    if (aovMode == AOVViewMode::kWorldPos && film.linearPos != nullptr) {
        Vec3f p(film.linearPos[base], film.linearPos[base + 1u], film.linearPos[base + 2u]);
        return Vec3f(0.5f + 0.5f * sinf(p.x), 0.5f + 0.5f * sinf(p.y), 0.5f + 0.5f * sinf(p.z));
    }
    if (aovMode == AOVViewMode::kRoughness && film.linearRoughness != nullptr) {
        return Vec3f(film.linearRoughness[pix]);
    }
    if (aovMode == AOVViewMode::kMetallic && film.linearMetallic != nullptr) {
        return Vec3f(film.linearMetallic[pix]);
    }
    if (aovMode == AOVViewMode::kObjectId && film.linearObjectId != nullptr) {
        uint32_t oid = static_cast<uint32_t>(film.linearObjectId[pix]);
        if (oid == 0u) return Vec3f(0.0f);
        uint32_t h = HashU32(oid);
        return Vec3f(static_cast<float>(h & 0xFFu) / 255.0f,
                     static_cast<float>((h >> 8u) & 0xFFu) / 255.0f,
                     static_cast<float>((h >> 16u) & 0xFFu) / 255.0f);
    }
    if (aovMode == AOVViewMode::kDirect && film.linearDirect != nullptr) {
        return Vec3f(film.linearDirect[base], film.linearDirect[base + 1u],
                     film.linearDirect[base + 2u]);
    }
    if (aovMode == AOVViewMode::kIndirect && film.linearIndirect != nullptr) {
        return Vec3f(film.linearIndirect[base], film.linearIndirect[base + 1u],
                     film.linearIndirect[base + 2u]);
    }
    if (aovMode == AOVViewMode::kMotionVec && film.linearMotion != nullptr) {
        float mx = film.linearMotion[pix * 2u + 0u];
        float my = film.linearMotion[pix * 2u + 1u];
        return Vec3f(Clamp(0.5f + mx * (1.0f / 16.0f), 0.0f, 1.0f),
                     Clamp(0.5f + my * (1.0f / 16.0f), 0.0f, 1.0f), 0.5f);
    }
    if (aovMode == AOVViewMode::kSampleCount && film.pixelSamples != nullptr) {
        float t = static_cast<float>(film.pixelSamples[pix]) /
                  fmaxf(1.0f, static_cast<float>(film.sampleCount));
        return ViridisColormap(t);
    }
    if (aovMode == AOVViewMode::kAdaptiveError && film.linearError != nullptr) {
        float t = film.linearError[pix] / 0.08f;
        return ViridisColormap(t);
    }
    if (aovMode == AOVViewMode::kVolume && film.linearVolume != nullptr) {
        return Vec3f(film.linearVolume[base], film.linearVolume[base + 1u],
                     film.linearVolume[base + 2u]);
    }
    if (aovMode == AOVViewMode::kVolumeScatter && film.linearVolumeScatter != nullptr) {
        return Vec3f(film.linearVolumeScatter[base], film.linearVolumeScatter[base + 1u],
                     film.linearVolumeScatter[base + 2u]);
    }
    if (aovMode == AOVViewMode::kAlpha) {
        return Vec3f(FetchFilmAlpha(film, pix));
    }
    if (aovMode == AOVViewMode::kShadowCatcher) {
        if (film.passFilm != nullptr && film.passFilm->linearShadowCatcher != nullptr) {
            return Vec3f(film.passFilm->linearShadowCatcher[base],
                         film.passFilm->linearShadowCatcher[base + 1u],
                         film.passFilm->linearShadowCatcher[base + 2u]);
        }
        return Vec3f(1.0f);
    }
    if (aovMode == AOVViewMode::kDenoised && hasDenoised) {
        return Vec3f(film.denoisedColor[base], film.denoisedColor[base + 1u],
                     film.denoisedColor[base + 2u]);
    }
    return Vec3f(film.linearColor[base], film.linearColor[base + 1u], film.linearColor[base + 2u]);
}

PBRT_D Vec3f SampleGpuColorLut3D(const GpuColorLut3D& lut, Vec3f rgb) {
    float uR = EncodeLutCoordinate(rgb.x, lut.domainMin, lut.domainMax, lut.shaperMode);
    float uG = EncodeLutCoordinate(rgb.y, lut.domainMin, lut.domainMax, lut.shaperMode);
    float uB = EncodeLutCoordinate(rgb.z, lut.domainMin, lut.domainMax, lut.shaperMode);
    float tx = LutCoordToTex3DCoord(uR, lut.size);
    float ty = LutCoordToTex3DCoord(uG, lut.size);
    float tz = LutCoordToTex3DCoord(uB, lut.size);
    float4 s = tex3D<float4>(lut.texObj, tx, ty, tz);
    return Vec3f(s.x, s.y, s.z);
}

PBRT_D Vec3f ApplyBuiltinTonemapAndTransfer(Vec3f col, const GpuPostProcessParams& pp) {
    if (pp.outputColorSpace != ColorSpace::kLinearSRGB) {
        col = MulMat3f(pp.srgbToOutputMat, col);
    }
    col = Max(col, Vec3f(0.0f));
    if (pp.tonemap == TonemapMode::kACES) {
        col = EvalACESFitted(col);
    } else if (pp.tonemap == TonemapMode::kReinhard) {
        col = col / (Vec3f(1.0f) + col);
    } else if (pp.tonemap == TonemapMode::kAgX) {
        col = EvalAgXTonemap(col, pp.agxLook);
    } else if (pp.tonemap == TonemapMode::kPBRNeutral) {
        col = EvalPBRNeutralTonemap(col);
    } else {
        col = ClampVec(col, 0.0f, 1.0f);
    }
    return LinearToDisplayTransfer(col, pp.outputColorSpace);
}

PBRT_D Vec3f ApplyPostProcessDisplayRGB(Vec3f col, Vec3f bloomAdd, const GpuPostProcessParams& pp) {
    if (!IsFinite(col)) {
        col = Vec3f(0.0f);
    }
    if (!IsFinite(bloomAdd)) {
        bloomAdd = Vec3f(0.0f);
    }
    bool isRadiometricAov =
        (pp.aovMode == AOVViewMode::kBeauty || pp.aovMode == AOVViewMode::kDenoised ||
         pp.aovMode == AOVViewMode::kDirect || pp.aovMode == AOVViewMode::kIndirect ||
         pp.aovMode == AOVViewMode::kVolume || pp.aovMode == AOVViewMode::kVolumeScatter);
    if (!isRadiometricAov) {
        return Vec3f(LinearToSRGB(col.x), LinearToSRGB(col.y), LinearToSRGB(col.z));
    }

    col = col * exp2f(pp.exposure) + bloomAdd;
    if (pp.hasColorGrade) {
        col = ApplyColorGrading(col, pp.whiteBalanceMat, pp.applyWhiteBalance, pp.contrast,
                                pp.saturation, pp.lift, pp.gamma, pp.gain, pp.hueShiftDeg);
    }

    if (pp.lut.stage == LutStage::kSceneToDisplayOcio && pp.lut.texObj != 0) {
        Vec3f ocioRgb = ClampVec(SampleGpuColorLut3D(pp.lut, col), 0.0f, 1.0f);
        float blend = Clamp(pp.lut.intensity, 0.0f, 1.0f);
        if (blend >= 0.9999f) {
            return ocioRgb;
        }
        Vec3f builtinRgb = ApplyBuiltinTonemapAndTransfer(col, pp);
        return ClampVec(Lerp(blend, builtinRgb, ocioRgb), 0.0f, 1.0f);
    }

    Vec3f dispRgb = ApplyBuiltinTonemapAndTransfer(col, pp);
    if (pp.lut.stage == LutStage::kPostTonemapDisplayLut && pp.lut.texObj != 0) {
        float blend = Clamp(pp.lut.intensity, 0.0f, 1.0f);
        if (blend > 0.0f) {
            Vec3f lutRgb = ClampVec(SampleGpuColorLut3D(pp.lut, dispRgb), 0.0f, 1.0f);
            dispRgb = Lerp(blend, dispRgb, lutRgb);
        }
    }
    return ClampVec(dispRgb, 0.0f, 1.0f);
}

PBRT_D uchar4 PackDisplayRGBA8(Vec3f dispRgb, float alpha) {
    uint8_t r = static_cast<uint8_t>(Clamp(dispRgb.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint8_t g = static_cast<uint8_t>(Clamp(dispRgb.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint8_t b = static_cast<uint8_t>(Clamp(dispRgb.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint8_t a = static_cast<uint8_t>(Clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
    return make_uchar4(r, g, b, a);
}

PBRT_D ushort4 PackDisplayRGBA16(Vec3f dispRgb, float alpha) {
    uint16_t r = static_cast<uint16_t>(Clamp(dispRgb.x, 0.0f, 1.0f) * 65535.0f + 0.5f);
    uint16_t g = static_cast<uint16_t>(Clamp(dispRgb.y, 0.0f, 1.0f) * 65535.0f + 0.5f);
    uint16_t b = static_cast<uint16_t>(Clamp(dispRgb.z, 0.0f, 1.0f) * 65535.0f + 0.5f);
    uint16_t a = static_cast<uint16_t>(Clamp(alpha, 0.0f, 1.0f) * 65535.0f + 0.5f);
    return make_ushort4(r, g, b, a);
}

PBRT_D Vec3f EvalPixelPostProcess(const FilmBuffer::View& film, uint32_t outIdx, uint32_t outWidth,
                                  uint32_t outHeight, const GpuPostProcessParams& pp,
                                  const float* bloomBuf, float* outAlpha) {
    bool wantBloom = (pp.aovMode == AOVViewMode::kBeauty || pp.aovMode == AOVViewMode::kDenoised) &&
                     bloomBuf != nullptr && pp.bloomStrength > 0.0f;

    Vec3f col(0.0f);
    Vec3f bloomAdd(0.0f);
    float alpha = 1.0f;

    if (film.activeWidth == outWidth && film.activeHeight == outHeight) {
        col = FetchFilmAOV(film, outIdx, pp.aovMode, pp.hasDenoised);
        if (wantBloom) {
            uint32_t base = outIdx * 3u;
            bloomAdd = Vec3f(bloomBuf[base + 0u], bloomBuf[base + 1u], bloomBuf[base + 2u]) *
                       pp.bloomStrength;
        }
        if (pp.transparentBackground) {
            alpha = FetchFilmAlpha(film, outIdx);
        }
    } else {
        uint32_t ox = outIdx % outWidth;
        uint32_t oy = outIdx / outWidth;
        float fx = (static_cast<float>(ox) + 0.5f) *
                       (static_cast<float>(film.activeWidth) / static_cast<float>(outWidth)) -
                   0.5f;
        float fy = (static_cast<float>(oy) + 0.5f) *
                       (static_cast<float>(film.activeHeight) / static_cast<float>(outHeight)) -
                   0.5f;
        float fxClamped = Clamp(fx, 0.0f, static_cast<float>(film.activeWidth - 1u));
        float fyClamped = Clamp(fy, 0.0f, static_cast<float>(film.activeHeight - 1u));

        uint32_t x0 = static_cast<uint32_t>(floorf(fxClamped));
        uint32_t y0 = static_cast<uint32_t>(floorf(fyClamped));
        uint32_t x1 = (x0 + 1u < film.activeWidth) ? (x0 + 1u) : x0;
        uint32_t y1 = (y0 + 1u < film.activeHeight) ? (y0 + 1u) : y0;
        float tx = fxClamped - static_cast<float>(x0);
        float ty = fyClamped - static_cast<float>(y0);

        uint32_t p00 = y0 * film.activeWidth + x0;
        uint32_t p10 = y0 * film.activeWidth + x1;
        uint32_t p01 = y1 * film.activeWidth + x0;
        uint32_t p11 = y1 * film.activeWidth + x1;

        Vec3f c00 = FetchFilmAOV(film, p00, pp.aovMode, pp.hasDenoised);
        Vec3f c10 = FetchFilmAOV(film, p10, pp.aovMode, pp.hasDenoised);
        Vec3f c01 = FetchFilmAOV(film, p01, pp.aovMode, pp.hasDenoised);
        Vec3f c11 = FetchFilmAOV(film, p11, pp.aovMode, pp.hasDenoised);
        Vec3f c0 = c00 * (1.0f - tx) + c10 * tx;
        Vec3f c1 = c01 * (1.0f - tx) + c11 * tx;
        col = c0 * (1.0f - ty) + c1 * ty;

        if (wantBloom) {
            Vec3f b00(bloomBuf[p00 * 3u + 0u], bloomBuf[p00 * 3u + 1u], bloomBuf[p00 * 3u + 2u]);
            Vec3f b10(bloomBuf[p10 * 3u + 0u], bloomBuf[p10 * 3u + 1u], bloomBuf[p10 * 3u + 2u]);
            Vec3f b01(bloomBuf[p01 * 3u + 0u], bloomBuf[p01 * 3u + 1u], bloomBuf[p01 * 3u + 2u]);
            Vec3f b11(bloomBuf[p11 * 3u + 0u], bloomBuf[p11 * 3u + 1u], bloomBuf[p11 * 3u + 2u]);
            Vec3f b0 = b00 * (1.0f - tx) + b10 * tx;
            Vec3f b1 = b01 * (1.0f - tx) + b11 * tx;
            bloomAdd = (b0 * (1.0f - ty) + b1 * ty) * pp.bloomStrength;
        }
        if (pp.transparentBackground) {
            float a00 = FetchFilmAlpha(film, p00);
            float a10 = FetchFilmAlpha(film, p10);
            float a01 = FetchFilmAlpha(film, p01);
            float a11 = FetchFilmAlpha(film, p11);
            float a0 = a00 * (1.0f - tx) + a10 * tx;
            float a1 = a01 * (1.0f - tx) + a11 * tx;
            alpha = a0 * (1.0f - ty) + a1 * ty;
        }
    }

    *outAlpha = alpha;
    if (pp.transparentBackground && alpha <= 0.0f && col.x <= 0.0f && col.y <= 0.0f &&
        col.z <= 0.0f && bloomAdd.x <= 0.0f && bloomAdd.y <= 0.0f && bloomAdd.z <= 0.0f) {
        return Vec3f(0.0f);
    }
    return ApplyPostProcessDisplayRGB(col, bloomAdd, pp);
}

__global__ __launch_bounds__(256, 4) void TonemapKernel(FilmBuffer::View film, uchar4* outRgba,
                                                        uint32_t outWidth, uint32_t outHeight,
                                                        GpuPostProcessParams pp,
                                                        const float* bloomBuf) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = outWidth * outHeight;
    if (i >= total || film.activeWidth == 0u || film.activeHeight == 0u) return;

    if (film.activeWidth == outWidth && film.activeHeight == outHeight && pp.preserveEmptyPixels &&
        film.pixelSamples != nullptr && film.pixelSamples[i] == 0u) {
        return;
    }

    float alpha = 1.0f;
    Vec3f disp = EvalPixelPostProcess(film, i, outWidth, outHeight, pp, bloomBuf, &alpha);
    outRgba[i] = PackDisplayRGBA8(disp, alpha);
}

__global__ __launch_bounds__(256, 4) void TonemapRGBA16Kernel(FilmBuffer::View film,
                                                              ushort4* outRgba16, uint32_t outWidth,
                                                              uint32_t outHeight,
                                                              GpuPostProcessParams pp,
                                                              const float* bloomBuf) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = outWidth * outHeight;
    if (i >= total || film.activeWidth == 0u || film.activeHeight == 0u) return;

    float alpha = 1.0f;
    Vec3f disp = EvalPixelPostProcess(film, i, outWidth, outHeight, pp, bloomBuf, &alpha);
    outRgba16[i] = PackDisplayRGBA16(disp, alpha);
}

__global__ __launch_bounds__(128, 6) void TonemapTileKernel(FilmBuffer::View film, uchar4* outRgba,
                                                            RenderTile tile,
                                                            GpuPostProcessParams pp,
                                                            const float* bloomBuf) {
    uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= tile.w || ly >= tile.h) return;

    uint32_t x = tile.x + lx;
    uint32_t y = tile.y + ly;
    if (x >= film.activeWidth || y >= film.activeHeight) return;

    uint32_t pix = y * film.activeWidth + x;
    float alpha = 1.0f;
    Vec3f disp =
        EvalPixelPostProcess(film, pix, film.activeWidth, film.activeHeight, pp, bloomBuf, &alpha);
    outRgba[pix] = PackDisplayRGBA8(disp, alpha);
}

void LaunchResolveAOVs(FilmBuffer::View film, const GpuCamera& curCam, const GpuCamera& prevCam,
                       bool hasPrevCam, cudaStream_t stream) {
    uint32_t total = film.activeWidth * film.activeHeight;
    if (total == 0u) return;
    uint32_t g = (total + 255u) / 256u;
    ResolveAOVsKernel<<<g, 256, 0, stream>>>(film, curCam, prevCam, hasPrevCam);
    CUDA_CHECK_LAST();
}

void LaunchResolveAOVsTile(FilmBuffer::View film, RenderTile tile, const GpuCamera& curCam,
                           const GpuCamera& prevCam, bool hasPrevCam, cudaStream_t stream) {
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    ResolveAOVsTileKernel<<<grid2D, block2D, 0, stream>>>(film, tile, curCam, prevCam, hasPrevCam);
    CUDA_CHECK_LAST();
}

void LaunchResolveLightGroupsAndLpe(FilmBuffer::View film, RenderTile tile, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    ResolveLightGroupsAndLpeKernel<<<grid2D, block2D, 0, stream>>>(film, tile);
    CUDA_CHECK_LAST();
}

void LaunchResolveCryptomatte(FilmBuffer::View film, RenderTile tile, cudaStream_t stream) {
    if (tile.w == 0u || tile.h == 0u) return;
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    ResolveCryptomatteKernel<<<grid2D, block2D, 0, stream>>>(film, tile);
    CUDA_CHECK_LAST();
}

void LaunchBloomPyramid(const float* srcCol, const BloomMipLevel* mips, uint32_t mipCount,
                        float exposureScale, float threshold, float knee, float radius,
                        float scatter, cudaStream_t stream) {
    if (srcCol == nullptr || mips == nullptr || mipCount == 0u) return;
    uint32_t basePix = mips[0].width * mips[0].height;
    if (basePix == 0u || mips[0].data == nullptr) return;

    uint32_t bGrid = (basePix + 255u) / 256u;
    BloomBrightPassKernel<<<bGrid, 256, 0, stream>>>(srcCol, mips[0].data, basePix, exposureScale,
                                                     threshold, knee);

    for (uint32_t lvl = 0u; lvl + 1u < mipCount; ++lvl) {
        const BloomMipLevel& src = mips[lvl];
        const BloomMipLevel& dst = mips[lvl + 1u];
        uint32_t dstPix = dst.width * dst.height;
        if (dstPix == 0u) break;
        uint32_t dGrid = (dstPix + 255u) / 256u;
        BloomDownsample13TapKernel<<<dGrid, 256, 0, stream>>>(
            src.data, src.width, src.height, dst.data, dst.width, dst.height, lvl == 0u);
    }

    for (uint32_t lvl = mipCount - 1u; lvl > 0u; --lvl) {
        const BloomMipLevel& srcLow = mips[lvl];
        const BloomMipLevel& dstHigh = mips[lvl - 1u];
        uint32_t highPix = dstHigh.width * dstHigh.height;
        if (highPix == 0u) continue;
        uint32_t uGrid = (highPix + 255u) / 256u;
        BloomUpsampleTent9TapKernel<<<uGrid, 256, 0, stream>>>(
            srcLow.data, srcLow.width, srcLow.height, dstHigh.data, dstHigh.width, dstHigh.height,
            radius, scatter);
    }
    CUDA_CHECK_LAST();
}

void LaunchBakeBloomToLinear(const float* srcLinear, const float* bloomMip0, float* outBakedLinear,
                             uint32_t pixelCount, float bloomStrength, float invExposureScale,
                             cudaStream_t stream) {
    if (srcLinear == nullptr || outBakedLinear == nullptr || pixelCount == 0u) return;
    uint32_t g = (pixelCount + 255u) / 256u;
    BakeBloomToLinearKernel<<<g, 256, 0, stream>>>(srcLinear, bloomMip0, outBakedLinear, pixelCount,
                                                   bloomStrength, invExposureScale);
    CUDA_CHECK_LAST();
}

void LaunchTonemap(FilmBuffer::View film, uchar4* outRgba, uint32_t outW, uint32_t outH,
                   const GpuPostProcessParams& pp, const float* bloomRgb, cudaStream_t stream) {
    uint32_t total = outW * outH;
    if (total == 0u) return;
    uint32_t g = (total + 255u) / 256u;
    TonemapKernel<<<g, 256, 0, stream>>>(film, outRgba, outW, outH, pp, bloomRgb);
    CUDA_CHECK_LAST();
}

void LaunchTonemapRGBA16(FilmBuffer::View film, ushort4* outRgba16, uint32_t outW, uint32_t outH,
                         const GpuPostProcessParams& pp, const float* bloomRgb,
                         cudaStream_t stream) {
    uint32_t total = outW * outH;
    if (total == 0u) return;
    uint32_t g = (total + 255u) / 256u;
    TonemapRGBA16Kernel<<<g, 256, 0, stream>>>(film, outRgba16, outW, outH, pp, bloomRgb);
    CUDA_CHECK_LAST();
}

void LaunchTonemapTile(FilmBuffer::View film, uchar4* outRgba, RenderTile tile,
                       const GpuPostProcessParams& pp, const float* bloomRgb, cudaStream_t stream) {
    dim3 block2D(16, 8);
    dim3 grid2D((tile.w + block2D.x - 1u) / block2D.x, (tile.h + block2D.y - 1u) / block2D.y);
    TonemapTileKernel<<<grid2D, block2D, 0, stream>>>(film, outRgba, tile, pp, bloomRgb);
    CUDA_CHECK_LAST();
}

} // namespace kernels
} // namespace pbrt
