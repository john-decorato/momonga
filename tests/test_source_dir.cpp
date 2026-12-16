#include "test_harness.hpp"

namespace pbrt_tests {

const std::string& TestSourceDir() {
    static const std::string kDir =
#ifdef PBRT_SOURCE_DIR
        PBRT_SOURCE_DIR;
#else
        ".";
#endif
    return kDir;
}

} // namespace pbrt_tests
