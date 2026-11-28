// Acoustic descriptors per frame. Port of Features.swift (features.py).
#pragma once

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "aura/dsp.hpp"
#include "aura/fft.hpp"

namespace aura {

struct FrameFeatures {
    float rms = 0, dbfs = -90, peak = 0, crestFactor = 1;
    float centroidHz = 0, rolloffHz = 0, bandwidthHz = 0;
    float flatness = 1, entropy = 1, slope = 0, zcr = 0;

    // Band energy ratios.
    float sub = 0, low = 0, lowMid = 0, mid = 0, highMid = 0, high = 0, air = 0, speech = 0;
    float lowTotal() const { return sub + low; }
    float hfTotal() const { return high + air; }

    float tonality = 0, harmonicity = 0, f0Hz = 0, voicing = 0;
    int nTonalPeaks = 0;
    float tonalPeakHz = 0, tonalPersistence = 0;

    float flux = 0, fluxVariance = 0, levelSlopeDBs = 0;
    float modulationDepth = 0, modulationRateHz = 0;
    float peakDriftHz = 0, peakRangeHz = 0, pitchVariationHz = 0, stationarity = 0;
};

/// Streaming feature extractor. All working memory is allocated in the
/// constructor for one fixed frame length, so extract() can run on the audio
/// thread.
class FeatureExtractor {
public:
    static constexpr int kLogBands = 32;

    FeatureExtractor(float sampleRate, int frameLength);
    void reset();
    FrameFeatures extract(const float *x, int n);

    float sampleRate() const { return sampleRate_; }
    int frameLength() const { return frameLength_; }

private:
    void buildBandSlices();
    void tonality(int bins, FrameFeatures &f);
    void harmonicity(const float *x, int n, FrameFeatures &f);
    std::pair<float, float> modulation();
    float levelSlope();
    float pitchVariation();
    std::pair<float, float> peakTrack();
    float band(int bins, float total, float lo, float hi) const;

    float sampleRate_;
    int frameLength_;
    RealFFT fft_;
    RealFFT acFFT_;
    std::vector<float> win_, windowed_, re_, im_, mag_, prevMag_, power_, floor_, freqs_;
    std::vector<std::pair<int, int>> bandSlices_;
    std::vector<float> psd_, slopeX_, slopeY_, acIn_, acRe_, acIm_, acOut_, scratch_;
    float hop_;
    bool hasPrev_ = false;
    History fluxHist_{48}, envHist_{48}, dbHist_{48}, f0Hist_{48}, tonalHist_{48};
    History peakHist_{48};   // NaN when no tonal peak
};

}  // namespace aura
