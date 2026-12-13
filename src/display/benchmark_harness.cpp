#include "display/benchmark_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <system_error>

namespace pbrt {

namespace {

double SafeFinite(double v) {
    return std::isfinite(v) ? v : 0.0;
}

double ComputeMedianSorted(const std::vector<double>& sorted) {
    const size_t n = sorted.size();
    if (n == 0u) return 0.0;
    if ((n & 1u) != 0u) {
        return sorted[n / 2u];
    }
    return 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
}

double ComputePercentileLinearSorted(const std::vector<double>& sorted, double p) {
    const size_t n = sorted.size();
    if (n == 0u) return 0.0;
    if (n == 1u) return sorted[0];
    const double clampedP = std::clamp(p, 0.0, 1.0);
    const double pos = clampedP * static_cast<double>(n - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

std::string EscapeCsvField(const std::string& s) {
    bool needsQuotes = false;
    for (unsigned char ch : s) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') {
            needsQuotes = true;
            break;
        }
    }
    if (!needsQuotes) return s;
    std::string out;
    out.reserve(s.size() + 4u);
    out.push_back('"');
    for (char ch : s) {
        if (ch == '"') out.push_back('"');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string EscapeJsonString(const std::string& s) {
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
                char buf[8];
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

bool EnsureParentDirExists(const std::string& path) {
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

} // namespace

BenchmarkSummary ComputeBenchmarkSummary(const std::vector<BenchmarkTrial>& trials,
                                         uint32_t warmupTrials) {
    BenchmarkSummary s{};
    s.warmupTrials = warmupTrials;
    s.measureTrials = static_cast<uint32_t>(trials.size());
    if (trials.empty()) {
        return s;
    }

    const size_t n = trials.size();
    std::vector<double> sortedMs;
    std::vector<double> sortedMrays;
    std::vector<size_t> orderByMs;
    sortedMs.reserve(n);
    sortedMrays.reserve(n);
    orderByMs.reserve(n);

    double sumMs = 0.0;
    double sumMrays = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double ms = SafeFinite(trials[i].gpuTimeMs);
        const double mr = SafeFinite(trials[i].mraysPerSec);
        sortedMs.push_back(ms);
        sortedMrays.push_back(mr);
        orderByMs.push_back(i);
        sumMs += ms;
        sumMrays += mr;
    }

    std::sort(sortedMs.begin(), sortedMs.end());
    std::sort(sortedMrays.begin(), sortedMrays.end());
    std::sort(orderByMs.begin(), orderByMs.end(), [&trials](size_t a, size_t b) {
        const double ta = SafeFinite(trials[a].gpuTimeMs);
        const double tb = SafeFinite(trials[b].gpuTimeMs);
        if (ta != tb) return ta < tb;
        return trials[a].trialIndex < trials[b].trialIndex;
    });

    const double countD = static_cast<double>(n);
    s.minMs = sortedMs.front();
    s.maxMs = sortedMs.back();
    s.meanMs = sumMs / countD;
    s.medianMs = ComputeMedianSorted(sortedMs);
    s.p95Ms = ComputePercentileLinearSorted(sortedMs, 0.95);

    if (n >= 2u) {
        double sqDiffSum = 0.0;
        for (double ms : sortedMs) {
            const double d = ms - s.meanMs;
            sqDiffSum += d * d;
        }
        s.stddevMs = std::sqrt(sqDiffSum / static_cast<double>(n - 1u));
    } else {
        s.stddevMs = 0.0;
    }

    s.minMraysPerSec = sortedMrays.front();
    s.maxMraysPerSec = sortedMrays.back();
    s.meanMraysPerSec = sumMrays / countD;
    s.medianMraysPerSec = ComputeMedianSorted(sortedMrays);

    const BenchmarkTrial& medTrial = trials[orderByMs[n / 2u]];
    s.medianTrialMs = SafeFinite(medTrial.gpuTimeMs);
    s.medianTrialRays = medTrial.raysTraced;
    return s;
}

bool WriteBenchmarkCsv(const std::string& path, const BenchmarkMetadata& meta,
                       const std::vector<BenchmarkTrial>& trials, const BenchmarkSummary& summary) {
    if (!EnsureParentDirExists(path)) {
        std::fprintf(stderr, "[Benchmark] Invalid CSV output path '%s'\n", path.c_str());
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::fprintf(stderr, "[Benchmark] Failed to open CSV output '%s'\n", path.c_str());
        return false;
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4);

    out << "trial_index,warmup_trials,measure_trials,scene,gpu,backend,integrator,"
           "width,height,spp,max_depth,bvh_nodes,bvh_tris,bvh_build_ms,"
           "gpu_time_ms,rays_traced,mrays_per_sec,completed_samples,"
           "summary_mean_ms,summary_median_ms,summary_p95_ms,summary_min_ms,summary_max_ms,"
           "summary_stddev_ms,summary_mean_mrays_per_sec,summary_median_mrays_per_sec\n";

    const std::string escScene = EscapeCsvField(meta.sceneName);
    const std::string escGpu = EscapeCsvField(meta.gpuName);
    const std::string escBackend = EscapeCsvField(meta.backendName);
    const std::string escInteg = EscapeCsvField(meta.integratorName);

    for (const BenchmarkTrial& t : trials) {
        out << t.trialIndex << ',' << summary.warmupTrials << ',' << summary.measureTrials << ','
            << escScene << ',' << escGpu << ',' << escBackend << ',' << escInteg << ','
            << meta.width << ',' << meta.height << ',' << meta.spp << ',' << meta.maxDepth << ','
            << meta.bvhNodes << ',' << meta.bvhTris << ',' << SafeFinite(meta.bvhBuildMs) << ','
            << SafeFinite(t.gpuTimeMs) << ',' << t.raysTraced << ',' << SafeFinite(t.mraysPerSec)
            << ',' << t.completedSamples << ',' << SafeFinite(summary.meanMs) << ','
            << SafeFinite(summary.medianMs) << ',' << SafeFinite(summary.p95Ms) << ','
            << SafeFinite(summary.minMs) << ',' << SafeFinite(summary.maxMs) << ','
            << SafeFinite(summary.stddevMs) << ',' << SafeFinite(summary.meanMraysPerSec) << ','
            << SafeFinite(summary.medianMraysPerSec) << '\n';
    }

    const std::string text = out.str();
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    if (!ofs.good()) {
        std::fprintf(stderr, "[Benchmark] Failed while writing CSV output '%s'\n", path.c_str());
        return false;
    }
    return true;
}

bool WriteBenchmarkJson(const std::string& path, const BenchmarkMetadata& meta,
                        const std::vector<BenchmarkTrial>& trials,
                        const BenchmarkSummary& summary) {
    if (!EnsureParentDirExists(path)) {
        std::fprintf(stderr, "[Benchmark] Invalid JSON output path '%s'\n", path.c_str());
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::fprintf(stderr, "[Benchmark] Failed to open JSON output '%s'\n", path.c_str());
        return false;
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4);

    out << "{\n";
    out << "  \"metadata\": {\n";
    out << "    \"scene\": \"" << EscapeJsonString(meta.sceneName) << "\",\n";
    out << "    \"gpu\": \"" << EscapeJsonString(meta.gpuName) << "\",\n";
    out << "    \"backend\": \"" << EscapeJsonString(meta.backendName) << "\",\n";
    out << "    \"integrator\": \"" << EscapeJsonString(meta.integratorName) << "\",\n";
    out << "    \"width\": " << meta.width << ",\n";
    out << "    \"height\": " << meta.height << ",\n";
    out << "    \"spp\": " << meta.spp << ",\n";
    out << "    \"max_depth\": " << meta.maxDepth << ",\n";
    out << "    \"bvh_nodes\": " << meta.bvhNodes << ",\n";
    out << "    \"bvh_tris\": " << meta.bvhTris << ",\n";
    out << "    \"bvh_build_ms\": " << SafeFinite(meta.bvhBuildMs) << "\n";
    out << "  },\n";

    out << "  \"summary\": {\n";
    out << "    \"warmup_trials\": " << summary.warmupTrials << ",\n";
    out << "    \"measure_trials\": " << summary.measureTrials << ",\n";
    out << "    \"min_ms\": " << SafeFinite(summary.minMs) << ",\n";
    out << "    \"max_ms\": " << SafeFinite(summary.maxMs) << ",\n";
    out << "    \"mean_ms\": " << SafeFinite(summary.meanMs) << ",\n";
    out << "    \"median_ms\": " << SafeFinite(summary.medianMs) << ",\n";
    out << "    \"p95_ms\": " << SafeFinite(summary.p95Ms) << ",\n";
    out << "    \"stddev_ms\": " << SafeFinite(summary.stddevMs) << ",\n";
    out << "    \"mean_mrays_per_sec\": " << SafeFinite(summary.meanMraysPerSec) << ",\n";
    out << "    \"median_mrays_per_sec\": " << SafeFinite(summary.medianMraysPerSec) << ",\n";
    out << "    \"min_mrays_per_sec\": " << SafeFinite(summary.minMraysPerSec) << ",\n";
    out << "    \"max_mrays_per_sec\": " << SafeFinite(summary.maxMraysPerSec) << ",\n";
    out << "    \"median_trial_rays\": " << summary.medianTrialRays << ",\n";
    out << "    \"median_trial_ms\": " << SafeFinite(summary.medianTrialMs) << "\n";
    out << "  },\n";

    out << "  \"trials\": [";
    if (!trials.empty()) {
        out << "\n";
        for (size_t i = 0u; i < trials.size(); ++i) {
            const BenchmarkTrial& t = trials[i];
            out << "    {\n";
            out << "      \"trial_index\": " << t.trialIndex << ",\n";
            out << "      \"gpu_time_ms\": " << SafeFinite(t.gpuTimeMs) << ",\n";
            out << "      \"rays_traced\": " << t.raysTraced << ",\n";
            out << "      \"mrays_per_sec\": " << SafeFinite(t.mraysPerSec) << ",\n";
            out << "      \"completed_samples\": " << t.completedSamples << "\n";
            out << "    }" << (i + 1u < trials.size() ? "," : "") << "\n";
        }
        out << "  ]\n";
    } else {
        out << "]\n";
    }
    out << "}\n";

    const std::string text = out.str();
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    if (!ofs.good()) {
        std::fprintf(stderr, "[Benchmark] Failed while writing JSON output '%s'\n", path.c_str());
        return false;
    }
    return true;
}

} // namespace pbrt
