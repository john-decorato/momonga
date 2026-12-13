#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pbrt {

struct BenchmarkConfig {
    uint32_t warmupTrials = 1u;
    uint32_t measureTrials = 3u;
    std::string csvPath;
    std::string jsonPath;
};

struct BenchmarkTrial {
    uint32_t trialIndex = 0u;
    double gpuTimeMs = 0.0;
    uint64_t raysTraced = 0ull;
    double mraysPerSec = 0.0;
    uint32_t completedSamples = 0u;
};

struct BenchmarkSummary {
    uint32_t warmupTrials = 0u;
    uint32_t measureTrials = 0u;
    double minMs = 0.0;
    double maxMs = 0.0;
    double meanMs = 0.0;
    double medianMs = 0.0;
    double p95Ms = 0.0;
    double stddevMs = 0.0;
    double meanMraysPerSec = 0.0;
    double medianMraysPerSec = 0.0;
    double minMraysPerSec = 0.0;
    double maxMraysPerSec = 0.0;
    uint64_t medianTrialRays = 0ull;
    double medianTrialMs = 0.0;
};

struct BenchmarkMetadata {
    std::string sceneName;
    std::string gpuName;
    std::string backendName;
    std::string integratorName;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t spp = 0u;
    int maxDepth = 0;
    uint32_t bvhNodes = 0u;
    uint32_t bvhTris = 0u;
    double bvhBuildMs = 0.0;
};

BenchmarkSummary ComputeBenchmarkSummary(const std::vector<BenchmarkTrial>& trials,
                                         uint32_t warmupTrials);

bool WriteBenchmarkCsv(const std::string& path, const BenchmarkMetadata& meta,
                       const std::vector<BenchmarkTrial>& trials, const BenchmarkSummary& summary);

bool WriteBenchmarkJson(const std::string& path, const BenchmarkMetadata& meta,
                        const std::vector<BenchmarkTrial>& trials, const BenchmarkSummary& summary);

} // namespace pbrt
