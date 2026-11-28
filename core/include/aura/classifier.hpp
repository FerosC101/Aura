// Dependency-free multi-label sound classifier. Port of Classifier.swift
// (dsp_classifier.py).
//
// Tuned against aura/demo/synth.py, so it does well on the scripted demo
// scenes and poorly on real recordings (14% recall on ESC-50 fold 5, see
// docs/BENCHMARKS.md §1a). The live microphone path on a phone should use a
// neural backend; this one exists for the demo scenes and as the fallback.
#pragma once

#include <array>
#include <memory>

#include "aura/features.hpp"
#include "aura/taxonomy.hpp"
#include "aura/types.hpp"

namespace aura {

class SoundClassifier {
public:
    static constexpr float kSilenceFloorDBFS = -68.0f;
    static constexpr int kMaxEvents = kCategoryCount;

    SoundClassifier(float sampleRate, int frameLength);
    void reset();

    /// Classify one frame. `streams` is the separator output indexed by
    /// StreamKind, or nullptr to classify the mix alone. Writes up to
    /// kMaxEvents events into `out`, most confident first, and returns how
    /// many. Never allocates.
    int classify(const float *mix, int n, const float *const *streams, SoundEvent *out);

    const FrameFeatures &lastMixFeatures() const { return lastMix_; }
    float threshold = 0.42f;

private:
    void applyExclusions();
    float score(SoundCategory c) const { return raw_[int(c)]; }
    void scale(SoundCategory c, float f);
    template <size_t N> void compete(const std::array<SoundCategory, N> &group, float gamma);

    static constexpr float kAttack = 0.55f;
    static constexpr float kRelease = 0.12f;

    FeatureExtractor mixFX_;
    std::array<std::unique_ptr<FeatureExtractor>, kStreamCount> streamFX_;
    std::array<float, kCategoryCount> smoothed_{}, raw_{}, levels_{};
    FrameFeatures lastMix_;
};

}  // namespace aura
