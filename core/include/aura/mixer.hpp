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
///
/// The default layout (six bands, Q 0.9) is the mixer's environment shaper.
/// Other layouts -- the low-delay path uses a finer one -- pass their own
/// centres and Q.
class BandShaper {
public:
    static constexpr int kBands = 6;
    static constexpr std::array<float, kBands> kCentres = {60, 160, 400, 1000, 2500, 6000};

    explicit BandShaper(float sampleRate);
    BandShaper(float sampleRate, std::vector<float> centres, float q);

    int bands() const { return int(centres_.size()); }
    const std::vector<float> &centres() const { return centres_; }

    /// One target gain in dB per band.
    void setGains(const float *g);
    void setGains(const std::array<float, kBands> &g) { setGains(g.data()); }
    bool isFlat() const;
    /// Combined response of the cascade at f, in dB.
    float response(float f) const;
    /// In-place DF2-transposed cascade; state carries across blocks.
    void process(float *x, int n);
    void reset();
    const std::vector<float> &target() const { return target_; }

private:
    using Coeffs = std::array<double, 5>;   // b0 b1 b2 a1 a2
    static Coeffs peaking(float f, float q, float gainDB, float sr);
    static double responseDB(const std::vector<Coeffs> &cs, float f, float sr);
    void interactionInverse();

    float sampleRate_;
    float q_;
    std::vector<float> centres_;
    std::vector<Coeffs> coeffs_;
    std::vector<double> z1_, z2_;
    std::vector<float> target_;
    std::vector<double> decouple_;   // bands x bands, row-major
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

/// Per-sample limiter for the low-delay path: the same threshold and release
/// as SoftLimiter, but decided sample by sample, so the result does not depend
/// on how the audio driver slices the stream. SoftLimiter sets one gain per
/// block, which is fine for the stream path's fixed hops and wrong for a
/// callback whose size the phone chooses.
class SampleLimiter {
public:
    explicit SampleLimiter(float sampleRate, float thresholdDB = -1, float releaseMS = 80);
    void process(float *x, int n);
    void reset() { gain_ = 1; }
    bool active() const { return gain_ < 0.999f; }

private:
    float threshold_, release_;
    float gain_ = 1;
};

class AudioMixer {
public:
    AudioMixer(float sampleRate, int maxBlock);
    void reset();

    /// Mix the separated streams (indexed by StreamKind) into out. With
    /// bypass, the streams are summed untouched.
    void mix(const float *const *streams, const GainDecision *decisions, int nd, bool bypass, float *out, int n);

    /// The gain bookkeeping half of mix(), without the audio: per-stream gains
    /// into streamGainDB(), the environment curve into bandDB() and the
    /// shaper. The low-delay path uses this to turn decisions into gains it
    /// then applies itself.
    void updateGains(const GainDecision *decisions, int nd);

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
