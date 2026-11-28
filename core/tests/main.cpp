#include <chrono>
#include <cstdio>

#include "check.hpp"

int main() {
    int failedTests = 0;
    for (auto &t : check::registry()) {
        const int before = check::failures();
        const auto start = std::chrono::steady_clock::now();
        t.fn();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const bool ok = check::failures() == before;
        failedTests += ok ? 0 : 1;
        std::printf("%s %-48s %8.1f ms\n", ok ? "  ok  " : "  FAIL", t.name, ms);
    }
    std::printf("\n%zu tests, %d failed\n", check::registry().size(), failedTests);
    return failedTests == 0 ? 0 : 1;
}
