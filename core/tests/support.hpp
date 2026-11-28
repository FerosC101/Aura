// Fixture loading for the core tests. The audio is read straight from the iOS
// test folder (rendered by scripts/export_ios_fixtures.py), so the C++, Swift
// and Python engines are all judged on byte-identical input.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "aura/classifier.hpp"

namespace fixture {

constexpr float kSampleRate = 48000.0f;
constexpr int kHop = 960;

inline std::string root() { return AURA_REPO_ROOT; }
inline std::string path(const std::string &rel) {
    return root() + "/ios/AuraCore/Tests/AuraCoreTests/Fixtures/" + rel;
}
inline std::string scenePath(const std::string &key) {
    return root() + "/ios/AuraApp/Resources/Scenes/" + key + ".wav";
}

/// Minimal 16-bit PCM mono WAV reader, matching TestSupport.swift's (/32767).
inline std::vector<float> readWAV(const std::string &file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return {};
    std::vector<char> d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t off = 12;
    while (off + 8 <= d.size()) {
        uint32_t size;
        std::memcpy(&size, &d[off + 4], 4);
        if (std::memcmp(&d[off], "data", 4) == 0) {
            const size_t n = std::min<size_t>(size, d.size() - off - 8) / 2;
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) {
                int16_t s;
                std::memcpy(&s, &d[off + 8 + 2 * i], 2);
                out[i] = float(s) / 32767.0f;
            }
            return out;
        }
        off += 8 + size;
    }
    return {};
}

inline std::vector<float> load(const std::string &rel) { return readWAV(path(rel)); }

/// Run the classifier over a signal on the mix alone; per-category frame counts.
struct Tally { std::map<aura::SoundCategory, int> counts; int scored = 0; };
inline Tally classify(const std::vector<float> &x, int warmup = 25) {
    aura::SoundClassifier clf(kSampleRate, kHop);
    aura::SoundEvent ev[aura::SoundClassifier::kMaxEvents];
    Tally t;
    int frame = 0;
    for (size_t i = 0; i + kHop <= x.size(); i += kHop, ++frame) {
        const int n = clf.classify(x.data() + i, kHop, nullptr, ev);
        if (frame >= warmup) {
            ++t.scored;
            for (int e = 0; e < n; ++e) ++t.counts[ev[e].category];
        }
    }
    if (t.scored == 0) t.scored = 1;
    return t;
}

}  // namespace fixture
