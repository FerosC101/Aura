cmake_minimum_required(VERSION 3.22.1)
project(aura_native LANGUAGES CXX)

# Oboe arrives as a prefab package from Gradle; nothing native is vendored.
find_package(oboe REQUIRED CONFIG)

add_library(aura_native SHARED passthrough.cpp)
target_link_libraries(aura_native oboe::oboe log)
