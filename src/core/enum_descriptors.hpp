#pragma once

#include "core/io_utils.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace pbrt {

template <typename EnumT, size_t MaxAliases = 4u> struct EnumDescriptor {
    EnumT value{};
    const char* cliName = "";
    const char* uiLabel = "";
    std::array<const char*, MaxAliases> aliases{};
};

template <typename EnumT, size_t MaxAliases, size_t N>
inline std::optional<EnumT>
TryParseEnumDescriptor(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table,
                       std::string_view name) {
    const std::string low = ToLowerAscii(std::string(name));
    for (const auto& desc : table) {
        if (desc.cliName != nullptr && low == desc.cliName) {
            return desc.value;
        }
        for (const char* alias : desc.aliases) {
            if (alias != nullptr && alias[0] != '\0' && low == alias) {
                return desc.value;
            }
        }
    }
    return std::nullopt;
}

template <typename EnumT, size_t MaxAliases, size_t N>
inline EnumT ParseEnumDescriptor(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table,
                                 std::string_view name, EnumT fallback) {
    return TryParseEnumDescriptor(table, name).value_or(fallback);
}

template <typename EnumT, size_t MaxAliases, size_t N>
constexpr int EnumDescriptorIndex(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table,
                                  EnumT value) {
    for (size_t i = 0u; i < N; ++i) {
        if (table[i].value == value) {
            return static_cast<int>(i);
        }
    }
    return 0;
}

template <typename EnumT, size_t MaxAliases, size_t N>
constexpr const char* EnumCliName(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table,
                                  EnumT value) {
    const int idx = EnumDescriptorIndex(table, value);
    return table[static_cast<size_t>(idx)].cliName;
}

template <typename EnumT, size_t MaxAliases, size_t N>
constexpr const char* EnumUiLabel(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table,
                                  EnumT value) {
    const int idx = EnumDescriptorIndex(table, value);
    return table[static_cast<size_t>(idx)].uiLabel;
}

template <typename EnumT, size_t MaxAliases, size_t N>
constexpr std::array<const char*, N>
EnumUiLabels(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table) {
    std::array<const char*, N> labels{};
    for (size_t i = 0u; i < N; ++i) {
        labels[i] = table[i].uiLabel;
    }
    return labels;
}

template <typename EnumT, size_t MaxAliases, size_t N>
inline std::string
FormatEnumCliChoices(const std::array<EnumDescriptor<EnumT, MaxAliases>, N>& table) {
    std::string out;
    for (size_t i = 0u; i < N; ++i) {
        if (table[i].cliName == nullptr || table[i].cliName[0] == '\0') continue;
        if (!out.empty()) out += ", ";
        out += table[i].cliName;
    }
    return out;
}

} // namespace pbrt
