#pragma once

#include "test_harness.hpp"

#include <cstdio>

namespace pbrt_tests {

template <typename RegisterFn>
inline int RunTestBinaryMain(int argc, char** argv, const char* banner,
                             RegisterFn&& registerTests) {
    TestRunner runner;
    runner.ParseArgs(argc, argv);

    if (banner != nullptr && !runner.IsListMode()) {
        std::printf("%s\n", banner);
    }

    registerTests(runner);
    return runner.PrintSummaryAndExitCode();
}

} // namespace pbrt_tests
