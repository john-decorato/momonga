#pragma once

#include <string>

namespace pbrt {

struct PathConfig {
    std::string assetsDir;
    std::string cacheDir;
    std::string verifyDir;
};

struct PathConfigSources {
    std::string repoConfigPath;
    std::string userConfigPath;
    bool readEnvironment = true;
};

// Parses a flat JSON object with optional string fields:
//   "assets_dir", "cache_dir", "verify_dir".
bool ParsePathConfigJson(const std::string& jsonText, PathConfig* out);

// Resolves PathConfig using precedence:
//   cliOverrides > environment (MOMONGA_ASSETS_DIR / MOMONGA_CACHE_DIR / MOMONGA_VERIFY_DIR)
//   > repo config (.momonga.paths.json) > user config (%LOCALAPPDATA%/Momonga/paths.json)
//   > empty (caller built-in defaults).
PathConfig LoadPathConfig(const PathConfig& cliOverrides = {},
                          const PathConfigSources& sources = {});

// Resolves `--bvh-cache auto` and GUI Auto BVH Cache paths.
// When cacheDir is non-empty, returns `<cacheDir>/<stem>-<hash>.bvhcache` (creating cacheDir when
// ensureDir is true). Otherwise returns `<sceneFile>.bvhcache`.
std::string ResolveAutoBvhCachePath(const std::string& sceneFile, const std::string& cacheDir,
                                    bool ensureDir = true);

// Resolves a scene file argument against assetsDir when not found directly on disk.
std::string ResolveScenePath(const std::string& sceneArg, const std::string& assetsDir);

} // namespace pbrt
