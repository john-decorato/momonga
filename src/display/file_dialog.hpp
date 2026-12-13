#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace pbrt {

enum class FileDialogFilter : uint8_t {
    kScene = 0,
    kEnvMap,
    kImageSavePng,
    kImageSaveExr,
    kLensFile,
    kColorLutOrOcio,
    kDisplacementMap,
};

std::optional<std::string> ShowOpenFileDialog(FileDialogFilter filter,
                                              const std::string& initialPath = "");

std::optional<std::string> ShowSaveFileDialog(FileDialogFilter filter,
                                              const std::string& defaultFileName = "");

} // namespace pbrt
