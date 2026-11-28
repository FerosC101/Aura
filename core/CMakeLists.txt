# AURA engine core: the C++ engine shared by Android (and, later, iOS and
# embedded targets). Portable C++17, no dependencies beyond the vendored
# pocketfft header.
cmake_minimum_required(VERSION 3.22)
project(aura_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(aura_core STATIC
  src/fft.cpp
  src/features.cpp
  src/classifier.cpp
  src/separator.cpp
  src/policy.cpp
  src/mixer.cpp
  src/engine.cpp
)
target_include_directories(aura_core
  PUBLIC include
  PRIVATE third_party/pocketfft)
# pocketfft can spawn worker threads for multi-dimensional transforms; the
# engine never uses them, and a real-time process should not carry them.
target_compile_definitions(aura_core PRIVATE POCKETFFT_NO_MULTITHREADING)
if(NOT MSVC)
  target_compile_options(aura_core PRIVATE -Wall -Wextra)
endif()

# Host-side tests, run on the Mac against the same fixtures the Swift and
# Python engines pass. Not built for Android.
option(AURA_BUILD_TESTS "Build the core tests" ON)
if(AURA_BUILD_TESTS AND NOT ANDROID)
  file(GLOB AURA_TEST_SOURCES tests/test_*.cpp)
  add_executable(aura_core_tests tests/main.cpp ${AURA_TEST_SOURCES})
  target_link_libraries(aura_core_tests PRIVATE aura_core)
  target_compile_definitions(aura_core_tests PRIVATE
    AURA_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
