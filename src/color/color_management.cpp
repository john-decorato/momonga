#include "color/color_management.hpp"

#include "core/io_utils.hpp"

#include <OpenColorIO/OpenColorIO.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

namespace pbrt {

namespace OCIO = OCIO_NAMESPACE;

bool ColorManagementConfig::HasColorGrade() const {
    return fabsf(whiteBalanceTempK - 6500.0f) > 1e-3f || fabsf(whiteBalanceTint) > 1e-5f ||
           fabsf(contrast - 1.0f) > 1e-5f || fabsf(saturation - 1.0f) > 1e-5f ||
           fabsf(lift.x) > 1e-5f || fabsf(lift.y) > 1e-5f || fabsf(lift.z) > 1e-5f ||
           fabsf(gamma.x - 1.0f) > 1e-5f || fabsf(gamma.y - 1.0f) > 1e-5f ||
           fabsf(gamma.z - 1.0f) > 1e-5f || fabsf(gain.x - 1.0f) > 1e-5f ||
           fabsf(gain.y - 1.0f) > 1e-5f || fabsf(gain.z - 1.0f) > 1e-5f ||
           fabsf(hueShiftDeg) > 1e-5f;
}

bool ColorManagementConfig::HasOcio() const {
    return !ocioConfig.empty();
}

bool ColorManagementConfig::HasLut() const {
    return !lutPath.empty();
}

std::string ColorManagementConfig::CacheKey() const {
    return "ocio=" + ocioConfig + "|in=" + ocioInputSpace + "|disp=" + ocioDisplay +
           "|view=" + ocioView + "|look=" + ocioLook + "|lut=" + lutPath;
}

namespace {

void SetError(std::string* outErr, const std::string& msg) {
    if (outErr != nullptr) {
        *outErr = msg;
    }
}

bool HasPrefixAscii(const std::string& s, const char* prefix) {
    const std::string low = ToLowerAscii(s);
    const std::string pfx = ToLowerAscii(prefix);
    return low.size() >= pfx.size() && low.compare(0u, pfx.size(), pfx) == 0;
}

OCIO::ConstConfigRcPtr LoadOcioConfig(const std::string& configSpec, std::string* outErr) {
    const std::string low = ToLowerAscii(configSpec);
    if (low == "builtin://cg" || low == "ocio://cg") {
        return OCIO::Config::CreateFromBuiltinConfig("ocio://cg-config-latest");
    }
    if (low == "builtin://studio" || low == "ocio://studio") {
        return OCIO::Config::CreateFromBuiltinConfig("ocio://studio-config-latest");
    }
    if (low == "builtin://default") {
        return OCIO::Config::CreateFromBuiltinConfig("ocio://default");
    }
    if (HasPrefixAscii(configSpec, "builtin://")) {
        const std::string builtinUri = "ocio://" + configSpec.substr(10u);
        return OCIO::Config::CreateFromBuiltinConfig(builtinUri.c_str());
    }
    if (HasPrefixAscii(configSpec, "ocio://")) {
        return OCIO::Config::CreateFromBuiltinConfig(configSpec.c_str());
    }
    if (!configSpec.empty()) {
        return OCIO::Config::CreateFromFile(configSpec.c_str());
    }
    SetError(outErr, "Empty OCIO config specification");
    return nullptr;
}

std::string ResolveInputColorSpace(const OCIO::ConstConfigRcPtr& config,
                                   const std::string& requested, std::string* outErr) {
    if (!requested.empty()) {
        if (config->getColorSpace(requested.c_str()) != nullptr) {
            return requested;
        }
        SetError(outErr, "OCIO input color space not found: '" + requested + "'");
        return "";
    }

    // Momonga's scene film buffer is Linear Rec.709 / sRGB; prefer an explicit Linear sRGB space
    // when available (e.g., OCIO built-in ACES configs whose scene_linear role is ACEScg).
    static constexpr const char* kPreferredLinearSRGBNames[] = {
        "Linear Rec.709 (sRGB)", "lin_rec709_srgb",         "lin_srgb",      "Linear sRGB",
        "linear_srgb",           "Utility - Linear - sRGB", "Linear BT.709", "Linear - sRGB",
    };
    for (const char* candidate : kPreferredLinearSRGBNames) {
        if (config->getColorSpace(candidate) != nullptr) {
            return candidate;
        }
    }
    if (config->hasRole(OCIO::ROLE_SCENE_LINEAR)) {
        const char* roleSpace = config->getRoleColorSpace(OCIO::ROLE_SCENE_LINEAR);
        if (roleSpace != nullptr && roleSpace[0] != '\0') {
            return roleSpace;
        }
    }
    if (config->hasRole(OCIO::ROLE_RENDERING)) {
        const char* roleSpace = config->getRoleColorSpace(OCIO::ROLE_RENDERING);
        if (roleSpace != nullptr && roleSpace[0] != '\0') {
            return roleSpace;
        }
    }
    if (config->getNumColorSpaces() > 0) {
        const char* first = config->getColorSpaceNameByIndex(0);
        if (first != nullptr && first[0] != '\0') {
            return first;
        }
    }
    SetError(outErr, "OCIO config defines no usable input color space");
    return "";
}

bool ValidateDisplayAndView(const OCIO::ConstConfigRcPtr& config, const std::string& reqDisplay,
                            const std::string& reqView, std::string* outDisplay,
                            std::string* outView, std::string* outErr) {
    std::string display = reqDisplay;
    if (display.empty()) {
        const char* defDisp = config->getDefaultDisplay();
        display = (defDisp != nullptr) ? defDisp : "";
    }
    if (display.empty()) {
        SetError(outErr, "OCIO config defines no default display");
        return false;
    }

    bool displayFound = (config->getDisplayAllByName(display.c_str()) >= 0);
    if (!displayFound) {
        const int numDisplays = config->getNumDisplays();
        for (int i = 0; i < numDisplays; ++i) {
            const char* name = config->getDisplay(i);
            if (name != nullptr && display == name) {
                displayFound = true;
                break;
            }
        }
    }
    if (!displayFound) {
        SetError(outErr, "OCIO display not found: '" + display + "'");
        return false;
    }

    std::string view = reqView;
    if (view.empty()) {
        const char* defView = config->getDefaultView(display.c_str());
        view = (defView != nullptr) ? defView : "";
    }
    if (view.empty()) {
        SetError(outErr, "OCIO display '" + display + "' defines no default view");
        return false;
    }

    bool viewFound = false;
    const int numViews = config->getNumViews(display.c_str());
    for (int i = 0; i < numViews; ++i) {
        const char* name = config->getView(display.c_str(), i);
        if (name != nullptr && view == name) {
            viewFound = true;
            break;
        }
    }
    if (!viewFound) {
        SetError(outErr, "OCIO view '" + view + "' not found for display '" + display + "'");
        return false;
    }

    *outDisplay = display;
    *outView = view;
    return true;
}

bool BuildCpuProcessor(const ColorManagementConfig& cfg, OCIO::ConstCPUProcessorRcPtr* outCpu,
                       LutStage* outStage, std::string* outErr) {
    if (outCpu == nullptr || outStage == nullptr) {
        SetError(outErr, "Null output parameter in BuildCpuProcessor");
        return false;
    }

    try {
        if (cfg.HasOcio()) {
            OCIO::ConstConfigRcPtr config = LoadOcioConfig(cfg.ocioConfig, outErr);
            if (!config) {
                if (outErr != nullptr && outErr->empty()) {
                    *outErr = "Failed to load OCIO config: '" + cfg.ocioConfig + "'";
                }
                return false;
            }

            const std::string inputSpace =
                ResolveInputColorSpace(config, cfg.ocioInputSpace, outErr);
            if (inputSpace.empty()) {
                return false;
            }

            std::string display;
            std::string view;
            if (!ValidateDisplayAndView(config, cfg.ocioDisplay, cfg.ocioView, &display, &view,
                                        outErr)) {
                return false;
            }

            OCIO::DisplayViewTransformRcPtr dvt = OCIO::DisplayViewTransform::Create();
            dvt->setSrc(inputSpace.c_str());
            dvt->setDisplay(display.c_str());
            dvt->setView(view.c_str());
            dvt->setDirection(OCIO::TRANSFORM_DIR_FORWARD);

            OCIO::ConstProcessorRcPtr processor;
            if (cfg.ocioLook.empty()) {
                processor = config->getProcessor(dvt);
            } else {
                OCIO::LegacyViewingPipelineRcPtr vp = OCIO::LegacyViewingPipeline::Create();
                vp->setDisplayViewTransform(dvt);
                vp->setLooksOverrideEnabled(true);
                vp->setLooksOverride(cfg.ocioLook.c_str());
                processor = vp->getProcessor(config);
            }
            if (!processor) {
                SetError(outErr,
                         "OCIO returned null processor for config '" + cfg.ocioConfig + "'");
                return false;
            }
            *outCpu = processor->getDefaultCPUProcessor();
            if (!(*outCpu)) {
                SetError(outErr, "OCIO returned null CPUProcessor");
                return false;
            }
            *outStage = LutStage::kSceneToDisplayOcio;
            return true;
        }

        if (cfg.HasLut()) {
            OCIO::ConstConfigRcPtr rawConfig = OCIO::Config::CreateRaw();
            OCIO::FileTransformRcPtr fileTransform = OCIO::FileTransform::Create();
            fileTransform->setSrc(cfg.lutPath.c_str());
            fileTransform->setInterpolation(OCIO::INTERP_BEST);
            fileTransform->setDirection(OCIO::TRANSFORM_DIR_FORWARD);

            OCIO::ConstProcessorRcPtr processor = rawConfig->getProcessor(fileTransform);
            if (!processor) {
                SetError(outErr, "OCIO returned null processor for LUT file '" + cfg.lutPath + "'");
                return false;
            }
            *outCpu = processor->getDefaultCPUProcessor();
            if (!(*outCpu)) {
                SetError(outErr, "OCIO returned null CPUProcessor for LUT file");
                return false;
            }
            *outStage = LutStage::kPostTonemapDisplayLut;
            return true;
        }

        SetError(outErr, "Neither OCIO config nor 3D LUT path is configured");
        return false;
    } catch (const OCIO::Exception& ex) {
        SetError(outErr, std::string("OpenColorIO error: ") + ex.what());
        return false;
    } catch (const std::exception& ex) {
        SetError(outErr, std::string("Color management error: ") + ex.what());
        return false;
    }
}

} // namespace

bool BakeColorTransformToLut3D(const ColorManagementConfig& cfg, uint32_t lutSize,
                               BakedColorLut3D* outLut, std::string* outErr) {
    if (outLut == nullptr) {
        SetError(outErr, "Null outLut passed to BakeColorTransformToLut3D");
        return false;
    }
    if (lutSize < 2u || lutSize > 129u) {
        SetError(outErr, "Invalid 3D LUT size (expected 2..129)");
        return false;
    }

    OCIO::ConstCPUProcessorRcPtr cpu;
    LutStage stage = LutStage::kNone;
    if (!BuildCpuProcessor(cfg, &cpu, &stage, outErr)) {
        return false;
    }

    BakedColorLut3D baked{};
    baked.size = lutSize;
    baked.stage = stage;
    if (stage == LutStage::kSceneToDisplayOcio) {
        baked.shaperMode = LutShaperMode::kLog2Ev;
        baked.domainMin = -10.0f;
        baked.domainMax = 6.5f;
    } else {
        baked.shaperMode = LutShaperMode::kLinear;
        baked.domainMin = 0.0f;
        baked.domainMax = 1.0f;
    }

    const size_t totalTexels = static_cast<size_t>(lutSize) * lutSize * lutSize;
    baked.rgbaData.resize(totalTexels * 4u);

    const float invMaxIdx = 1.0f / static_cast<float>(lutSize - 1u);
    std::vector<float> axisValues(lutSize, 0.0f);
    for (uint32_t i = 0u; i < lutSize; ++i) {
        const float u = static_cast<float>(i) * invMaxIdx;
        axisValues[i] = DecodeLutCoordinate(u, baked.domainMin, baked.domainMax, baked.shaperMode);
    }

    for (uint32_t b = 0u; b < lutSize; ++b) {
        const float inB = axisValues[b];
        for (uint32_t g = 0u; g < lutSize; ++g) {
            const float inG = axisValues[g];
            for (uint32_t r = 0u; r < lutSize; ++r) {
                const size_t idx = ((static_cast<size_t>(b) * lutSize + g) * lutSize + r) * 4u;
                baked.rgbaData[idx + 0u] = axisValues[r];
                baked.rgbaData[idx + 1u] = inG;
                baked.rgbaData[idx + 2u] = inB;
                baked.rgbaData[idx + 3u] = 1.0f;
            }
        }
    }

    try {
        OCIO::PackedImageDesc img(baked.rgbaData.data(), static_cast<long>(lutSize) * lutSize,
                                  static_cast<long>(lutSize), 4);
        cpu->apply(img);
    } catch (const OCIO::Exception& ex) {
        SetError(outErr, std::string("OpenColorIO LUT bake error: ") + ex.what());
        return false;
    }

    for (size_t i = 0u; i < totalTexels; ++i) {
        const size_t base = i * 4u;
        for (size_t c = 0u; c < 3u; ++c) {
            if (!std::isfinite(baked.rgbaData[base + c])) {
                baked.rgbaData[base + c] = 0.0f;
            }
        }
        baked.rgbaData[base + 3u] = 1.0f;
    }

    *outLut = std::move(baked);
    return true;
}

bool ApplyOcioCpuDirect(const ColorManagementConfig& cfg, float* rgbPixels, size_t pixelCount,
                        std::string* outErr) {
    if (rgbPixels == nullptr && pixelCount > 0u) {
        SetError(outErr, "Null rgbPixels passed to ApplyOcioCpuDirect");
        return false;
    }

    OCIO::ConstCPUProcessorRcPtr cpu;
    LutStage stage = LutStage::kNone;
    if (!BuildCpuProcessor(cfg, &cpu, &stage, outErr)) {
        return false;
    }

    if (pixelCount == 0u) {
        return true;
    }

    try {
        OCIO::PackedImageDesc img(rgbPixels, static_cast<long>(pixelCount), 1, 3);
        cpu->apply(img);
    } catch (const OCIO::Exception& ex) {
        SetError(outErr, std::string("OpenColorIO apply error: ") + ex.what());
        return false;
    }

    return true;
}

} // namespace pbrt
