// Where decisions become sound. Port of Mixer.swift (audio/mixer.py,
// audio/biquad.py).
#pragma once

#include <array>
#include <vector>

#include "aura/types.hpp"

namespace aura {

/// Cascaded peaking EQ with band-interaction compensation: zero added latency,
/// and a request for -18 dB measures -18 dB because neighbouring bands'
/// overlap is inverted out.
class BandShaper {
public:
    static constexpr int kBands = 6;
    static constexpr std::array<float, kBands> kCentres = {60, 160, 400, 1000, 2500, 6000};

    explicit BandShaper(float sampleRate);
    void setGains(const std::array<float, kBands> &g);
    bool isFlat() const;
    /// Combined response of the cascade at f, in dB.
    float response(float f) const;
    /// In-place DF2-transposed cascade; state carries across blocks.
    void process(float *x, int n);
    void reset();
    const std::array<float, kBands> &target() const { return target_; }

private:
    using Coeffs = std::array<double, 5>;   // b0 b1 b2 a1 a2
    static Coeffs peaking(float f, float q, float gainDB, float sr);
    static double responseDB(const std::array<Coeffs, kBands> &cs, float f, float sr);
    void interactionInverse();

    static constexpr float kQ = 0.9f;
    float sampleRate_;
    std::array<Coeffs, kBands> coeffs_;
    std::array<double, kBands> z1_{}, z2_{};
    std::array<float, kBands> target_{};
    std::array<std::array<double, kBands>, kBands> decouple_{};
};

/// Instant-attack, smooth-release limiter. Boosts from Person Lock, Name
/// Awareness and the safety lift can stack; clipping a siren would be worse
/// than useless.
class SoftLimiter {
public:
    explicit SoftLimiter(float sampleRate, float thresholdDB = -1, float releaseMS = 80);
    void process(float *x, int n);
    void reset() { gain_ = 1; active_ = false; }
    bool active() const { return active_; }

private:
    float threshold_, release_;
    float gain_ = 1;
    bool active_ = false;
};

class AudioMixer {
public:
    AudioMixer(float sampleRate, int maxBlock);
    void reset();

    /// Mix the separated streams (indexed by StreamKind) into out. With
    /// bypass, the streams are summed untouched.
    void mix(const float *const *streams, const GainDecision *decisions, int nd, bool bypass, float *out, int n);

    const std::array<float, BandShaper::kBands> &bandDB() const { return bandDB_; }
    const std::array<float, kStreamCount> &streamGainDB() const { return streamGainDB_; }
    const BandShaper &shaper() const { return shaper_; }
    bool limiting() const { return limiter_.active(); }

private:
    struct Groups { std::array<float, kStreamCount> db{}; std::array<bool, kStreamCount> has{}; };
    Groups group(const GainDecision *ds, int n) const;
    std::array<float, BandShaper::kBands> environmentBands(const GainDecision *ds, int n) const;

    static constexpr float kBandSlew = 0.25f;
    int slewSamples_;
    BandShaper shaper_;
    SoftLimiter limiter_;
    std::array<float, kStreamCount> streamGain_{}, streamGainDB_{};
    std::array<float, BandShaper::kBands> bandDB_{};
    std::vector<float> env_;
    std::array<std::array<float, BandShaper::kBands>, kCategoryCount> weights_{};
};

}  // namespace aura
