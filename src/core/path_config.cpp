#include "core/path_config.hpp"

#include "core/io_utils.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace pbrt {

namespace {

std::string GetEnvString(const char* name) {
    if (name == nullptr || name[0] == '\0') return {};
#if defined(_WIN32)
    char* raw = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) {
        return {};
    }
    std::string value(raw);
    std::free(raw);
    return value;
#else
    const char* raw = std::getenv(name);
    return (raw != nullptr) ? std::string(raw) : std::string();
#endif
}

bool ReadRegularTextFile(const std::filesystem::path& p, std::string* out) {
    if (out == nullptr || p.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) return false;
    return ReadTextFile(p.string(), out);
}

class FlatJsonReader {
public:
    explicit FlatJsonReader(const std::string& src) : src_(src) {}

    bool Parse(PathConfig* out) {
        if (out == nullptr) return false;
        *out = PathConfig{};
        SkipWs();
        if (!Consume('{')) return false;
        SkipWs();
        if (Peek() == '}') {
            ++pos_;
            SkipWs();
            return pos_ == src_.size();
        }
        while (pos_ < src_.size()) {
            std::string key;
            if (!ParseString(&key)) return false;
            SkipWs();
            if (!Consume(':')) return false;
            SkipWs();
            if (Peek() == '"') {
                std::string val;
                if (!ParseString(&val)) return false;
                if (key == "assets_dir") {
                    out->assetsDir = std::move(val);
                } else if (key == "cache_dir") {
                    out->cacheDir = std::move(val);
                } else if (key == "verify_dir") {
                    out->verifyDir = std::move(val);
                }
            } else if (!SkipValue()) {
                return false;
            }
            SkipWs();
            if (Consume(',')) {
                SkipWs();
                continue;
            }
            if (Consume('}')) {
                SkipWs();
                return pos_ == src_.size();
            }
            return false;
        }
        return false;
    }

private:
    const std::string& src_;
    size_t pos_ = 0u;

    char Peek() const { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }

    void SkipWs() {
        while (pos_ < src_.size() && (src_[pos_] == ' ' || src_[pos_] == '\t' ||
                                      src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool Consume(char expected) {
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool ParseString(std::string* out) {
        if (!Consume('"')) return false;
        std::string result;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                *out = std::move(result);
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                const char esc = src_[pos_++];
                switch (esc) {
                case '"':
                    result.push_back('"');
                    break;
                case '\\':
                    result.push_back('\\');
                    break;
                case '/':
                    result.push_back('/');
                    break;
                case 'b':
                    result.push_back('\b');
                    break;
                case 'f':
                    result.push_back('\f');
                    break;
                case 'n':
                    result.push_back('\n');
                    break;
                case 'r':
                    result.push_back('\r');
                    break;
                case 't':
                    result.push_back('\t');
                    break;
                default:
                    return false;
                }
            } else {
                result.push_back(c);
            }
        }
        return false;
    }

    bool SkipValue() {
        SkipWs();
        const char c = Peek();
        if (c == '"') {
            std::string dummy;
            return ParseString(&dummy);
        }
        if (c == '{' || c == '[') {
            const char open = c;
            const char close = (open == '{') ? '}' : ']';
            ++pos_;
            int depth = 1;
            while (pos_ < src_.size() && depth > 0) {
                const char cur = src_[pos_];
                if (cur == '"') {
                    std::string dummy;
                    if (!ParseString(&dummy)) return false;
                    continue;
                }
                if (cur == open) {
                    ++depth;
                } else if (cur == close) {
                    --depth;
                }
                ++pos_;
            }
            return depth == 0;
        }
        const size_t start = pos_;
        while (pos_ < src_.size() && src_[pos_] != ',' && src_[pos_] != '}' && src_[pos_] != ']' &&
               std::isspace(static_cast<unsigned char>(src_[pos_])) == 0) {
            ++pos_;
        }
        return pos_ > start;
    }
};

void ApplyOverrides(const PathConfig& overlay, PathConfig* target) {
    if (target == nullptr) return;
    if (!overlay.assetsDir.empty()) target->assetsDir = overlay.assetsDir;
    if (!overlay.cacheDir.empty()) target->cacheDir = overlay.cacheDir;
    if (!overlay.verifyDir.empty()) target->verifyDir = overlay.verifyDir;
}

std::filesystem::path DiscoverGitCommonRoot(const std::filesystem::path& repoRoot) {
    const std::filesystem::path dotGit = repoRoot / ".git";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dotGit, ec) || ec) {
        return {};
    }
    std::string gitFileText;
    if (!ReadRegularTextFile(dotGit, &gitFileText)) return {};
    const std::string trimmed = TrimAscii(gitFileText);
    const std::string prefix = "gitdir:";
    if (trimmed.rfind(prefix, 0u) != 0u) return {};
    std::filesystem::path gitDir = TrimAscii(trimmed.substr(prefix.size()));
    if (!gitDir.is_absolute()) {
        gitDir = (repoRoot / gitDir).lexically_normal();
    }
    std::string commonDirText;
    if (ReadRegularTextFile(gitDir / "commondir", &commonDirText)) {
        std::filesystem::path commonDir = TrimAscii(commonDirText);
        if (!commonDir.is_absolute()) {
            commonDir = (gitDir / commonDir).lexically_normal();
        }
        return commonDir.parent_path();
    }
    return {};
}

std::filesystem::path FindDefaultRepoConfigPath() {
    std::error_code ec;
    std::filesystem::path cur = std::filesystem::current_path(ec);
    if (ec || cur.empty()) return {};
    while (true) {
        std::filesystem::path direct = cur / ".momonga.paths.json";
        if (std::filesystem::is_regular_file(direct, ec) && !ec) {
            return direct;
        }
        const std::filesystem::path dotGit = cur / ".git";
        if (std::filesystem::exists(dotGit, ec) && !ec) {
            const std::filesystem::path commonRoot = DiscoverGitCommonRoot(cur);
            if (!commonRoot.empty()) {
                std::filesystem::path shared = commonRoot / ".momonga.paths.json";
                if (std::filesystem::is_regular_file(shared, ec) && !ec) {
                    return shared;
                }
            }
            break;
        }
        const std::filesystem::path parent = cur.parent_path();
        if (parent == cur || parent.empty()) break;
        cur = parent;
    }
    return {};
}

std::filesystem::path FindDefaultUserConfigPath() {
#if defined(_WIN32)
    const std::string localAppData = GetEnvString("LOCALAPPDATA");
    if (!localAppData.empty()) {
        return std::filesystem::path(localAppData) / "Momonga" / "paths.json";
    }
    return {};
#else
    const std::string xdg = GetEnvString("XDG_CONFIG_HOME");
    if (!xdg.empty()) {
        return std::filesystem::path(xdg) / "momonga" / "paths.json";
    }
    const std::string home = GetEnvString("HOME");
    if (!home.empty()) {
        return std::filesystem::path(home) / ".config" / "momonga" / "paths.json";
    }
    return {};
#endif
}

uint64_t Fnv1a64(const std::string& text) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : text) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string SanitizeStem(const std::string& stem) {
    std::string out;
    out.reserve(stem.size());
    for (char c : stem) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) != 0 || c == '-' || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("scene") : out;
}

} // namespace

bool ParsePathConfigJson(const std::string& jsonText, PathConfig* out) {
    FlatJsonReader reader(jsonText);
    return reader.Parse(out);
}

PathConfig LoadPathConfig(const PathConfig& cliOverrides, const PathConfigSources& sources) {
    PathConfig cfg;

    const std::filesystem::path userPath = sources.userConfigPath.empty()
                                               ? FindDefaultUserConfigPath()
                                               : std::filesystem::path(sources.userConfigPath);
    std::string text;
    if (ReadRegularTextFile(userPath, &text)) {
        PathConfig parsed;
        if (ParsePathConfigJson(text, &parsed)) {
            ApplyOverrides(parsed, &cfg);
        }
    }

    const std::filesystem::path repoPath = sources.repoConfigPath.empty()
                                               ? FindDefaultRepoConfigPath()
                                               : std::filesystem::path(sources.repoConfigPath);
    if (ReadRegularTextFile(repoPath, &text)) {
        PathConfig parsed;
        if (ParsePathConfigJson(text, &parsed)) {
            ApplyOverrides(parsed, &cfg);
        }
    }

    if (sources.readEnvironment) {
        PathConfig envCfg;
        envCfg.assetsDir = TrimAscii(GetEnvString("MOMONGA_ASSETS_DIR"));
        envCfg.cacheDir = TrimAscii(GetEnvString("MOMONGA_CACHE_DIR"));
        envCfg.verifyDir = TrimAscii(GetEnvString("MOMONGA_VERIFY_DIR"));
        ApplyOverrides(envCfg, &cfg);
    }

    ApplyOverrides(cliOverrides, &cfg);
    return cfg;
}

std::string ResolveAutoBvhCachePath(const std::string& sceneFile, const std::string& cacheDir,
                                    bool ensureDir) {
    if (sceneFile.empty()) return {};
    if (cacheDir.empty()) {
        return sceneFile + ".bvhcache";
    }

    std::error_code ec;
    const std::filesystem::path cacheRoot(cacheDir);
    if (ensureDir) {
        std::filesystem::create_directories(cacheRoot, ec);
    }

    std::filesystem::path normalized = std::filesystem::weakly_canonical(sceneFile, ec);
    if (ec || normalized.empty()) {
        normalized = std::filesystem::path(sceneFile).lexically_normal();
    }
    std::string key = normalized.generic_string();
#if defined(_WIN32)
    key = ToLowerAscii(std::move(key));
#endif
    char hexBuf[24]{};
    std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", static_cast<unsigned long long>(Fnv1a64(key)));

    const std::string stem = SanitizeStem(std::filesystem::path(sceneFile).stem().string());
    const std::filesystem::path outPath = cacheRoot / (stem + "-" + hexBuf + ".bvhcache");
    return outPath.string();
}

std::string ResolveScenePath(const std::string& sceneArg, const std::string& assetsDir) {
    if (sceneArg.empty() || assetsDir.empty()) return sceneArg;
    std::error_code ec;
    const std::filesystem::path direct(sceneArg);
    if (std::filesystem::exists(direct, ec) && !ec) {
        return sceneArg;
    }
    if (direct.is_absolute()) {
        return sceneArg;
    }
    const std::filesystem::path candidate = std::filesystem::path(assetsDir) / direct;
    if (std::filesystem::exists(candidate, ec) && !ec) {
        return candidate.string();
    }
    return sceneArg;
}

} // namespace pbrt
