// Real-time spectral source separator. Port of Separator.swift
// (separation/spectral.py).
//
// Splits each hop into four streams that sum back to the one-hop-delayed
// input: primary speech, secondary speech, transient events, environment.
// Square-root Hann windows at 50% overlap satisfy COLA, so with unity masks
// the output is the input -- "AURA off" is genuinely transparent.
#pragma once

#include <array>
#include <vector>

#include "aura/fft.hpp"
#include "aura/types.hpp"

namespace aura {

class SourceSeparator {
public:
    SourceSeparator(float sampleRate, int hop);
    void reset();

    /// Consume one hop of input; outputs() then holds the four streams.
    void separate(const float *block);

    int hop() const { return hop_; }
    int algorithmicDelaySamples() const { return hop_; }

    /// The four streams for the last hop, indexed by StreamKind.
    const float *output(StreamKind k) const { return outputs_[int(k)].data(); }
    const float *const *outputs() const { return outputPtrs_.data(); }
    const std::vector<float> &mask(StreamKind k) const { return masks_[int(k)]; }
    /// Power spectrum of the last analysis window (bins = hop + 1), and the
    /// frequency of bin k. With the masks, this gives each stream's energy per
    /// band without another transform.
    const std::vector<float> &power() const { return power_; }
    float binHz() const { return sampleRate_ / float(nfft_); }
    int bins() const { return bins_; }

private:
    void synthesise(int stream);
    void speechMask();
    float voicingFactor(float voicing);
    float pitchAnalysis(const float *x);
    float estimateF0(const float *x);
    void transientSelector(bool shieldVoice);

    static constexpr float kSpeechLo = 150, kSpeechHi = 5500;
    static constexpr float kNoiseAdapt = 0.012f;
    static constexpr float kMaskFloor = 0.06f;

    float sampleRate_;
    int hop_, nfft_, bins_;
    RealFFT fft_, acFFT_;
    std::vector<float> window_, freqs_, bandWeight_;
    std::vector<float> input_, frame_, re_, im_, power_, mag_;
    std::vector<float> noisePSD_, prevGain_, prevSpeechPSD_;
    std::vector<float> comb_, transientSel_, speechGain_, floor_;
    std::array<std::vector<float>, kStreamCount> masks_, tails_, outputs_;
    std::array<const float *, kStreamCount> outputPtrs_{};
    std::vector<float> mRe_, mIm_, outFrame_;
    std::vector<float> acIn_, acRe_, acIm_, acOut_;
    float f0_ = 0, voicingState_ = 0;
};

}  // namespace aura
