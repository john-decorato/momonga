#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace pbrt {

inline std::string ToLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline std::string ToUpperAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

inline std::string TrimAscii(const std::string& s) {
    size_t a = 0u;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])) != 0) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1u])) != 0) {
        --b;
    }
    return s.substr(a, b - a);
}

inline std::string LowerExtension(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return "";
    return ToLowerAscii(path.substr(dot));
}

inline bool ReadTextFile(const std::string& path, std::string* outText) {
    if (outText == nullptr) return false;
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    *outText = ss.str();
    return true;
}

inline bool ReadBinaryFile(const std::string& path, std::vector<uint8_t>* outBytes) {
    if (outBytes == nullptr) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 0) return false;
    in.seekg(0, std::ios::beg);
    outBytes->resize(static_cast<size_t>(sz));
    if (sz > 0 && !in.read(reinterpret_cast<char*>(outBytes->data()), sz)) {
        outBytes->clear();
        return false;
    }
    return true;
}

inline std::string EscapeJsonString(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char ch : s) {
        switch (ch) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (ch < 0x20u) {
                char buf[8]{};
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
                out += buf;
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    return out;
}

inline bool EnsureParentDirExists(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    const std::filesystem::path fsPath(path);
    if (std::filesystem::exists(fsPath, ec) && std::filesystem::is_directory(fsPath, ec)) {
        return false;
    }
    const std::filesystem::path parent = fsPath.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent, ec)) {
        if (!std::filesystem::create_directories(parent, ec) && ec) {
            return false;
        }
    }
    return true;
}

} // namespace pbrt
