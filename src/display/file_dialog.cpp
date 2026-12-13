#include "display/file_dialog.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <system_error>

#ifdef _WIN32
#include <windows.h>

#include <commdlg.h>
#endif

namespace pbrt {

namespace {

#ifdef _WIN32

struct FilterSpec {
    FileDialogFilter filter;
    const char* filterPattern;
    const char* defaultExt;
    const char* openTitle;
    const char* saveTitle;
};

constexpr std::array<FilterSpec, 7> kFilterSpecs = {{
    {
        FileDialogFilter::kScene,
        "Scene Files "
        "(*.pbrt;*.gltf;*.glb;*.obj;*.ply;*.usd;*.usda;*.usdc;*.usdz;*.mtlx;*.fbx;*.stl)\0"
        "*.pbrt;*.gltf;*.glb;*.obj;*.ply;*.usd;*.usda;*.usdc;*.usdz;*.mtlx;*.fbx;*.stl\0"
        "All Files (*.*)\0*.*\0",
        "pbrt",
        "Open Scene",
        "Save Scene",
    },
    {
        FileDialogFilter::kEnvMap,
        "Environment Maps (*.hdr;*.exr)\0*.hdr;*.exr\0All Files (*.*)\0*.*\0",
        "hdr",
        "Open Environment Map",
        "Save Environment Map",
    },
    {
        FileDialogFilter::kImageSavePng,
        "PNG Image (*.png)\0*.png\0JPEG Image (*.jpg;*.jpeg)\0*.jpg;*.jpeg\0HDR / PFM "
        "(*.hdr;*.pfm)\0*.hdr;*.pfm\0All Files (*.*)\0*.*\0",
        nullptr,
        "Open Image",
        "Save Image",
    },
    {
        FileDialogFilter::kImageSaveExr,
        "OpenEXR Image (*.exr)\0*.exr\0All Files (*.*)\0*.*\0",
        "exr",
        "Open EXR Image",
        "Save Multi-Layer EXR",
    },
    {
        FileDialogFilter::kLensFile,
        "Lens Files (*.dat;*.zmx)\0*.dat;*.zmx\0All Files (*.*)\0*.*\0",
        "dat",
        "Open Lens Prescription",
        "Save Lens Prescription",
    },
    {
        FileDialogFilter::kColorLutOrOcio,
        "Color LUT / OCIO (*.cube;*.ocio)\0*.cube;*.ocio\0All Files (*.*)\0*.*\0",
        "cube",
        "Open Color LUT or OCIO Config",
        "Save Color LUT",
    },
    {
        FileDialogFilter::kDisplacementMap,
        "Texture / Displacement Maps "
        "(*.exr;*.hdr;*.png;*.tif;*.tiff;*.tga;*.bmp;*.jpg;*.jpeg;*.dds;*.ktx2;*.webp)\0"
        "*.exr;*.hdr;*.png;*.tif;*.tiff;*.tga;*.bmp;*.jpg;*.jpeg;*.dds;*.ktx2;*.webp\0"
        "All Files (*.*)\0*.*\0",
        "exr",
        "Open Displacement / Texture Map",
        "Save Texture Map",
    },
}};

const FilterSpec& FindFilterSpec(FileDialogFilter filter) {
    for (const FilterSpec& spec : kFilterSpecs) {
        if (spec.filter == filter) {
            return spec;
        }
    }
    return kFilterSpecs[0];
}

std::optional<std::string> RunWin32FileDialog(FileDialogFilter filter, const std::string& pathHint,
                                              bool isSave) {
    const FilterSpec& spec = FindFilterSpec(filter);
    std::string initialDir;
    char fileBuf[4096] = {};

    if (!pathHint.empty()) {
        std::error_code ec;
        const std::filesystem::path p(pathHint);
        if (!isSave && std::filesystem::is_directory(p, ec)) {
            initialDir = p.string();
        } else {
            const std::filesystem::path parent = p.parent_path();
            if (!parent.empty() && std::filesystem::is_directory(parent, ec)) {
                initialDir = parent.string();
            }
            const std::string name =
                (!parent.empty() && !initialDir.empty()) ? p.filename().string() : pathHint;
            const size_t copyLen = std::min(name.size(), sizeof(fileBuf) - 1u);
            if (copyLen > 0u) {
                std::memcpy(fileBuf, name.data(), copyLen);
                fileBuf[copyLen] = '\0';
            }
        }
    }

    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;
    ofn.lpstrFilter = spec.filterPattern;
    ofn.nFilterIndex = 1u;
    ofn.lpstrFile = fileBuf;
    ofn.nMaxFile = static_cast<DWORD>(sizeof(fileBuf));
    ofn.lpstrInitialDir = initialDir.empty() ? nullptr : initialDir.c_str();
    ofn.lpstrTitle = isSave ? spec.saveTitle : spec.openTitle;
    ofn.lpstrDefExt = spec.defaultExt;
    ofn.Flags = isSave ? (OFN_NOCHANGEDIR | OFN_EXPLORER | OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST)
                       : (OFN_NOCHANGEDIR | OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST);

    const BOOL ok = isSave ? GetSaveFileNameA(&ofn) : GetOpenFileNameA(&ofn);
    if (ok == FALSE || fileBuf[0] == '\0') {
        return std::nullopt;
    }
    return std::string(fileBuf);
}

#endif

} // namespace

std::optional<std::string> ShowOpenFileDialog(FileDialogFilter filter,
                                              const std::string& initialPath) {
#ifdef _WIN32
    return RunWin32FileDialog(filter, initialPath, false);
#else
    (void)filter;
    (void)initialPath;
    return std::nullopt;
#endif
}

std::optional<std::string> ShowSaveFileDialog(FileDialogFilter filter,
                                              const std::string& defaultFileName) {
#ifdef _WIN32
    return RunWin32FileDialog(filter, defaultFileName, true);
#else
    (void)filter;
    (void)defaultFileName;
    return std::nullopt;
#endif
}

} // namespace pbrt
