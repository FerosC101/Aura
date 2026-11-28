// A deliberately tiny test harness: the core has no dependencies, and its tests
// should not grow one either. Register with TEST(name) { ... }; CHECK and
// CHECK_NEAR record failures without stopping the test.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace check {

struct Test { const char *name; std::function<void()> fn; };
inline std::vector<Test> &registry() { static std::vector<Test> r; return r; }
inline int &failures() { static int f = 0; return f; }
struct Registrar { Registrar(const char *n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };

inline void fail(const char *file, int line, const std::string &what) {
    ++failures();
    std::printf("    FAIL %s:%d  %s\n", file, line, what.c_str());
}

}  // namespace check

#define CHECK_CAT2(a, b) a##b
#define CHECK_CAT(a, b) CHECK_CAT2(a, b)
#define TEST(name)                                                                  \
    static void name();                                                             \
    static check::Registrar CHECK_CAT(reg_, name)(#name, name);                     \
    static void name()

#define CHECK(cond)                                                                 \
    do { if (!(cond)) check::fail(__FILE__, __LINE__, #cond); } while (0)

#define CHECK_MSG(cond, msg)                                                        \
    do { if (!(cond)) check::fail(__FILE__, __LINE__, std::string(#cond) + " -- " + (msg)); } while (0)

#define CHECK_NEAR(a, b, tol)                                                       \
    do {                                                                            \
        const double _a = (a), _b = (b);                                            \
        if (!(std::abs(_a - _b) <= (tol)))                                          \
            check::fail(__FILE__, __LINE__, std::string(#a " ~= " #b "  (") +      \
                        std::to_string(_a) + " vs " + std::to_string(_b) + ")");    \
    } while (0)
