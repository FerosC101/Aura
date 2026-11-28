// Port of Separator.swift. Order matters and was arrived at empirically in the
// Python reference: transients are extracted first (else sirens land in the
// speech stream), voiced harmonics are shielded from that extraction, and the
// speech mask is gated on voicing (else road noise leaks into speech).
#include "aura/separator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "aura/dsp.hpp"

namespace aura {

SourceSeparator::SourceSeparator(float sampleRate, int hop)
    : sampleRate_(sampleRate),
      hop_(hop),
      nfft_(hop * 2),
      bins_(hop + 1),
      fft_(hop * 2),
      acFFT_(RealFFT::supportedLength(2 * hop)) {
    const int nb = bins_, nf = nfft_;
    // Periodic Hann; its square root is COLA-compliant at 50% overlap.
    window_.resize(nf);
    for (int i = 0; i < nf; ++i) window_[i] = std::sqrt(0.5f - 0.5f * std::cos(2 * kPi * float(i) / float(hop * 2)));
    freqs_.resize(nb);
    for (int k = 0; k < nb; ++k) freqs_[k] = float(k) * sampleRate / float(hop * 2);
    const float taper = 250, lo = kSpeechLo, hi = kSpeechHi;
    bandWeight_.resize(nb);
    for (int k = 0; k < nb; ++k) {
        const float f = freqs_[k];
        float w = 1;
        if (f < lo - taper || f > hi + taper) w = 0;
        else if (f < lo) w = 0.5f * (1 - std::cos(kPi * (f - (lo - taper)) / taper));
        else if (f > hi) w = 0.5f * (1 + std::cos(kPi * (f - hi) / taper));
        bandWeight_[k] = w;
    }
    input_.assign(nf, 0); frame_.assign(nf, 0);
    re_.assign(nb, 0); im_.assign(nb, 0); power_.assign(nb, 0); mag_.assign(nb, 0);
    noisePSD_.assign(nb, 1e-7f); prevGain_.assign(nb, 0); prevSpeechPSD_.assign(nb, 0);
    comb_.assign(nb, 0); transientSel_.assign(nb, 0); speechGain_.assign(nb, 0); floor_.assign(nb, 0);
    for (int k = 0; k < kStreamCount; ++k) {
        masks_[k].assign(nb, 0);
        tails_[k].assign(hop, 0);
        outputs_[k].assign(hop, 0);
        outputPtrs_[k] = outputs_[k].data();
    }
    mRe_.assign(nb, 0); mIm_.assign(nb, 0); outFrame_.assign(nf, 0);
    acIn_.assign(acFFT_.n(), 0); acOut_.assign(acFFT_.n(), 0);
    acRe_.assign(acFFT_.bins(), 0); acIm_.assign(acFFT_.bins(), 0);
}

void SourceSeparator::reset() {
    std::fill(input_.begin(), input_.end(), 0.0f);
    std::fill(noisePSD_.begin(), noisePSD_.end(), 1e-7f);
    std::fill(prevGain_.begin(), prevGain_.end(), 0.0f);
    std::fill(prevSpeechPSD_.begin(), prevSpeechPSD_.end(), 0.0f);
    for (auto &t : tails_) std::fill(t.begin(), t.end(), 0.0f);
    f0_ = 0;
    voicingState_ = 0;
}

void SourceSeparator::separate(const float *block) {
    // Shift in the new hop and analyse the full window.
    for (int i = 0; i < hop_; ++i) { input_[i] = input_[hop_ + i]; input_[hop_ + i] = block[i]; }
    for (int i = 0; i < nfft_; ++i) frame_[i] = input_[i] * window_[i];
    fft_.forward(frame_.data(), re_.data(), im_.data());
    for (int k = 0; k < bins_; ++k) { power_[k] = re_[k] * re_[k] + im_[k] * im_[k]; mag_[k] = std::sqrt(power_[k]); }

    const float voicing = pitchAnalysis(block);
    transientSelector(voicing > 0.45f);
    speechMask();
    const float vf = voicingFactor(voicing);

    auto &mP = masks_[int(StreamKind::PrimarySpeech)], &mS = masks_[int(StreamKind::SecondarySpeech)];
    auto &mT = masks_[int(StreamKind::Transient)], &mE = masks_[int(StreamKind::Environment)];
    for (int k = 0; k < bins_; ++k) {
        const float t = transientSel_[k], rest = 1 - t;
        const float sg = speechGain_[k] * rest * vf;
        mP[k] = sg * comb_[k];
        mS[k] = sg * (1 - comb_[k]);
        mT[k] = t;
        mE[k] = rest - sg;
    }
    for (int s = 0; s < kStreamCount; ++s) synthesise(s);
}

void SourceSeparator::synthesise(int m) {
    const auto &mask = masks_[m];
    for (int k = 0; k < bins_; ++k) { mRe_[k] = re_[k] * mask[k]; mIm_[k] = im_[k] * mask[k]; }
    fft_.inverse(mRe_.data(), mIm_.data(), outFrame_.data());
    for (int i = 0; i < nfft_; ++i) outFrame_[i] *= window_[i];
    auto &out = outputs_[m];
    auto &tail = tails_[m];
    for (int i = 0; i < hop_; ++i) {
        out[i] = outFrame_[i] + tail[i];
        tail[i] = outFrame_[hop_ + i];
    }
}

void SourceSeparator::speechMask() {
    for (int k = 0; k < bins_; ++k) {
        const float p = power_[k];
        float n = noisePSD_[k];
        // Recursive minimum tracking: down fast, up slowly.
        n = p < n ? 0.7f * n + 0.3f * p : n * (1 + kNoiseAdapt) + kNoiseAdapt * p;
        n = std::max(n, 1e-9f);
        noisePSD_[k] = n;
        const float post = p / (n + 1e-12f);
        const float prior = 0.92f * (prevSpeechPSD_[k] / (n + 1e-12f)) + 0.08f * std::max(post - 1, 0.0f);
        float g = prior / (1 + prior) * bandWeight_[k];
        g = 0.65f * g + 0.35f * prevGain_[k];
        g = std::min(std::max(g, kMaskFloor * bandWeight_[k]), 1.0f);
        prevGain_[k] = g;
        prevSpeechPSD_[k] = g * g * p;
        speechGain_[k] = g;
    }
}

float SourceSeparator::voicingFactor(float voicing) {
    const float target = clamp((voicing - 0.15f) / 0.45f, 0, 1);
    const float coeff = target > voicingState_ ? 0.5f : 0.04f;
    voicingState_ += coeff * (target - voicingState_);
    return 0.12f + 0.88f * voicingState_;
}

float SourceSeparator::pitchAnalysis(const float *x) {
    const float est = estimateF0(x);
    if (est > 0) f0_ = f0_ == 0 ? est : 0.7f * f0_ + 0.3f * est;
    else f0_ *= 0.85f;
    if (f0_ < 60) {
        std::fill(comb_.begin(), comb_.end(), 1.0f);
        return 0;
    }
    const float width = std::max(f0_ * 0.35f, (freqs_[1] - freqs_[0]) * 1.5f);
    float total = 1e-12f, low = 0;
    for (int k = 0; k < bins_; ++k) {
        // Swift's .rounded() is round-half-away-from-zero, as is std::round.
        const float h = std::max(std::round(freqs_[k] / f0_), 1.0f);
        const float d = std::abs(freqs_[k] - h * f0_) / width;
        comb_[k] = std::min(std::exp(-0.5f * d * d), 1.0f);
        total += power_[k];
        if (std::abs(freqs_[k] - f0_) < width || std::abs(freqs_[k] - 2 * f0_) < width) low += power_[k];
    }
    const float inRange = (f0_ >= 70 && f0_ <= 350) ? 1.0f : 0.0f;
    return inRange * clamp((low / total) / 0.05f, 0, 1);
}

float SourceSeparator::estimateF0(const float *x) {
    const int n = hop_;
    const int sr = int(sampleRate_);
    const int minLag = std::max(2, sr / 350), maxLag = std::min(n - 1, sr / 70);
    if (maxLag <= minLag + 1) return 0;
    float mean = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= float(n);
    float energy = 1e-12f;
    for (int i = 0; i < n; ++i) { const float v = x[i] - mean; acIn_[i] = v; energy += v * v; }
    std::fill(acIn_.begin() + n, acIn_.end(), 0.0f);
    acFFT_.forward(acIn_.data(), acRe_.data(), acIm_.data());
    for (int k = 0; k < acFFT_.bins(); ++k) { acRe_[k] = acRe_[k] * acRe_[k] + acIm_[k] * acIm_[k]; acIm_[k] = 0; }
    acFFT_.inverse(acRe_.data(), acIm_.data(), acOut_.data());
    int best = minLag;
    float bestV = -std::numeric_limits<float>::infinity();
    for (int lag = minLag; lag <= maxLag; ++lag)
        if (acOut_[lag] > bestV) { bestV = acOut_[lag]; best = lag; }
    return bestV / energy < 0.30f ? 0.0f : sampleRate_ / float(best);
}

void SourceSeparator::transientSelector(bool shieldVoice) {
    const float binHz = freqs_[1] - freqs_[0];
    int k = std::max(9, int(std::round(700.0f / binHz))) | 1;
    k = std::min(k, (bins_ / 2) | 1);
    if (k < 5) { std::fill(transientSel_.begin(), transientSel_.end(), 0.0f); return; }
    const int notch = std::max(1, int(std::round(140.0f / binHz)));
    notchedFloor(mag_.data(), bins_, k / 2, notch, floor_.data());
    for (int i = 0; i < bins_; ++i) {
        // Below 200 Hz "peaks" are engine harmonics, which must stay
        // suppressible rather than be protected.
        if (freqs_[i] < 200) { transientSel_[i] = 0; continue; }
        float s = clamp((mag_[i] / (floor_[i] + 1e-12f) - 3) / 7, 0, 1);
        if (shieldVoice) s *= 1 - comb_[i];
        transientSel_[i] = s;
    }
}

}  // namespace aura
