// Line-by-line port of Features.swift; see features.py for why each measure is
// computed the way it is.
#include "aura/features.hpp"

#include <cassert>
#include <cmath>
#include <limits>

namespace aura {

FeatureExtractor::FeatureExtractor(float sampleRate, int frameLength)
    : sampleRate_(sampleRate),
      frameLength_(frameLength),
      fft_(frameLength),
      acFFT_(RealFFT::supportedLength(2 * frameLength)),
      win_(hanning(frameLength)),
      windowed_(frameLength),
      hop_(float(frameLength) / sampleRate) {
    const int bins = frameLength / 2 + 1;
    re_.assign(bins, 0); im_.assign(bins, 0); mag_.assign(bins, 0); prevMag_.assign(bins, 0);
    power_.assign(bins, 0); floor_.assign(bins, 0); slopeX_.assign(bins, 0); slopeY_.assign(bins, 0);
    freqs_.resize(bins);
    for (int k = 0; k < bins; ++k) freqs_[k] = float(k) * sampleRate / float(frameLength);
    psd_.assign(kLogBands, 0);
    acIn_.assign(acFFT_.n(), 0); acOut_.assign(acFFT_.n(), 0);
    acRe_.assign(acFFT_.bins(), 0); acIm_.assign(acFFT_.bins(), 0);
    scratch_.assign(64, 0);
    buildBandSlices();
}

void FeatureExtractor::reset() {
    hasPrev_ = false;
    fluxHist_.clear(); envHist_.clear(); dbHist_.clear();
    f0Hist_.clear(); tonalHist_.clear(); peakHist_.clear();
}

void FeatureExtractor::buildBandSlices() {
    const double lo = std::log(50.0), hi = std::log(double(std::min(8000.0f, sampleRate_ / 2 - 1)));
    std::vector<float> edges(kLogBands + 1);
    for (int i = 0; i <= kLogBands; ++i)
        edges[i] = float(std::exp(lo + (hi - lo) * double(i) / double(kLogBands)));
    auto searchLeft = [&](float v) {
        int i = 0;
        while (i < int(freqs_.size()) && freqs_[i] < v) ++i;
        return i;
    };
    bandSlices_.clear();
    for (int i = 0; i < kLogBands; ++i) {
        const int a = searchLeft(edges[i]);
        int b = searchLeft(edges[i + 1]);
        if (b <= a) b = std::min(a + 1, int(freqs_.size()));
        bandSlices_.emplace_back(a, b);
    }
}

float FeatureExtractor::band(int bins, float total, float lo, float hi) const {
    float s = 0;
    for (int k = 0; k < bins; ++k)
        if (freqs_[k] >= lo && freqs_[k] < hi) s += power_[k];
    return s / total;
}

FrameFeatures FeatureExtractor::extract(const float *x, int n) {
    assert(n == frameLength_ && "FeatureExtractor built for a different frame length");
    FrameFeatures f;

    // ---- level ----
    float sumSq = 0, pk = 0;
    for (int i = 0; i < n; ++i) { sumSq += x[i] * x[i]; pk = std::max(pk, std::abs(x[i])); }
    f.rms = std::sqrt(sumSq / float(n) + kEps);
    f.peak = pk;
    f.dbfs = toDB(f.rms);
    f.crestFactor = f.peak / std::max(f.rms, kEps);
    int crossings = 0;
    for (int i = 1; i < n; ++i)
        if ((x[i] < 0) != (x[i - 1] < 0)) ++crossings;
    f.zcr = float(crossings) / float(n - 1);

    // ---- spectrum ----
    const int bins = n / 2 + 1;
    for (int i = 0; i < n; ++i) windowed_[i] = x[i] * win_[i];
    fft_.forward(windowed_.data(), re_.data(), im_.data());
    float total = 0;
    for (int k = 0; k < bins; ++k) {
        const float p = re_[k] * re_[k] + im_[k] * im_[k];
        power_[k] = p;
        mag_[k] = std::sqrt(p);
        total += p;
    }
    total += kEps;

    // ---- spectral shape ----
    float cSum = 0;
    for (int k = 0; k < bins; ++k) cSum += freqs_[k] * power_[k];
    f.centroidHz = cSum / total;
    float bSum = 0;
    for (int k = 0; k < bins; ++k) { const float d = freqs_[k] - f.centroidHz; bSum += d * d * power_[k]; }
    f.bandwidthHz = std::sqrt(bSum / total);
    float cum = 0;
    const float target = 0.85f * (total - kEps);
    f.rolloffHz = freqs_[bins - 1];
    for (int k = 0; k < bins; ++k) {
        cum += power_[k];
        if (cum >= target) { f.rolloffHz = freqs_[k]; break; }
    }
    int m = 0;
    for (int k = 0; k < bins; ++k) {
        if (freqs_[k] > 60 && freqs_[k] < 10000) {
            slopeX_[m] = std::log10(freqs_[k]);
            slopeY_[m] = std::log10(power_[k] + kEps);
            ++m;
        }
    }
    if (m > 4) f.slope = linearSlope(slopeX_.data(), slopeY_.data(), m);

    // ---- log-band PSD, flatness, entropy ----
    double logSum = 0, aSum = 0, pSum = 0;
    for (int b = 0; b < kLogBands; ++b) {
        const auto [a, e] = bandSlices_[b];
        float s = 0;
        if (e > a) { for (int k = a; k < e; ++k) s += power_[k]; s /= float(e - a); }
        psd_[b] = s;
        logSum += std::log(double(s) + 1e-18);
        aSum += s;
        pSum += s;
    }
    const double gmean = std::exp(logSum / kLogBands);
    const double amean = aSum / kLogBands + 1e-18;
    f.flatness = clamp(float(gmean / amean), 0, 1);
    double ent = 0;
    for (int b = 0; b < kLogBands; ++b) {
        const double p = double(psd_[b]) / (pSum + 1e-18);
        ent -= p * std::log(p + 1e-18);
    }
    f.entropy = float(ent / std::log(double(kLogBands)));

    // ---- band energies ----
    f.sub = band(bins, total, 20, 80);      f.low = band(bins, total, 80, 250);
    f.lowMid = band(bins, total, 250, 800); f.mid = band(bins, total, 800, 2000);
    f.highMid = band(bins, total, 2000, 4000); f.high = band(bins, total, 4000, 8000);
    f.air = band(bins, total, 8000, 20000); f.speech = band(bins, total, 200, 3500);

    tonality(bins, f);
    harmonicity(x, n, f);
    f.voicing = (f.f0Hz >= 70 && f.f0Hz <= 350) ? f.harmonicity : 0;

    // ---- recurrent dynamics ----
    if (hasPrev_) {
        float pos = 0, meanMag = 0, dot = 0, n1 = 0, n2 = 0;
        for (int k = 0; k < bins; ++k) {
            const float d = mag_[k] - prevMag_[k];
            if (d > 0) pos += d;
            meanMag += mag_[k];
            dot += mag_[k] * prevMag_[k];
            n1 += mag_[k] * mag_[k];
            n2 += prevMag_[k] * prevMag_[k];
        }
        meanMag /= float(bins);
        f.flux = pos / (float(bins) * (meanMag + kEps));
        f.stationarity = dot / (std::sqrt(n1) * std::sqrt(n2) + kEps);
    }
    std::copy(mag_.begin(), mag_.begin() + bins, prevMag_.begin());
    hasPrev_ = true;

    fluxHist_.push(f.flux);
    envHist_.push(f.rms);
    dbHist_.push(f.dbfs);
    f0Hist_.push(f.f0Hz);
    tonalHist_.push(f.tonality);
    peakHist_.push(f.tonality > 0.45f ? f.tonalPeakHz : std::numeric_limits<float>::quiet_NaN());

    if (fluxHist_.count() > 4) f.fluxVariance = fluxHist_.variance();
    std::tie(f.modulationDepth, f.modulationRateHz) = modulation();
    f.levelSlopeDBs = levelSlope();
    f.pitchVariationHz = pitchVariation();
    std::tie(f.peakDriftHz, f.peakRangeHz) = peakTrack();
    if (tonalHist_.count() > 0) {
        int c = 0;
        for (int i = 0; i < tonalHist_.count(); ++i) if (tonalHist_.at(i) > 0.5f) ++c;
        f.tonalPersistence = float(c) / float(tonalHist_.count());
    }
    return f;
}

void FeatureExtractor::tonality(int bins, FrameFeatures &f) {
    const float binHz = freqs_[1] - freqs_[0];
    // Swift's .rounded() is round-half-away-from-zero, as is std::round.
    int k = std::max(9, int(std::round(600.0f / binHz))) | 1;
    k = std::min(k, (bins / 2) | 1);
    if (k < 5) return;
    const int c = k / 2;
    const int notch = std::max(1, int(std::round(120.0f / binHz)));
    notchedFloor(mag_.data(), bins, c, notch, floor_.data());

    float maxMag = 0;
    int argMax = -1;
    for (int i = 0; i < bins; ++i)
        if (freqs_[i] >= 150 && freqs_[i] <= 8000 && mag_[i] > maxMag) { maxMag = mag_[i]; argMax = i; }
    if (argMax < 0) return;
    const float gate = 0.2f * maxMag + kEps;
    int peaks = 0;
    float maxRatio = 1;
    bool anyGate = false;
    for (int i = 0; i < bins; ++i) {
        if (!(freqs_[i] >= 150 && freqs_[i] <= 8000 && mag_[i] > gate)) continue;
        const float r = mag_[i] / (floor_[i] + kEps);
        if (r > 8) ++peaks;
        if (!anyGate || r > maxRatio) maxRatio = r;
        anyGate = true;
    }
    if (!anyGate) maxRatio = 1;
    f.tonality = clamp(std::log10(std::max(maxRatio, 1.0f)) / 2, 0, 1);
    f.nTonalPeaks = peaks;
    f.tonalPeakHz = freqs_[argMax];
}

void FeatureExtractor::harmonicity(const float *x, int n, FrameFeatures &f) {
    if (n < 256) return;
    const int sr = int(sampleRate_);
    const int minLag = std::max(2, sr / 500);
    const int maxLag = std::min(n - 1, sr / 60);
    if (maxLag <= minLag) return;
    float mean = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= float(n);
    float energy = 0;
    for (int i = 0; i < n; ++i) { const float v = x[i] - mean; acIn_[i] = v; energy += v * v; }
    energy += kEps;
    std::fill(acIn_.begin() + n, acIn_.end(), 0.0f);
    acFFT_.forward(acIn_.data(), acRe_.data(), acIm_.data());
    for (int k = 0; k < acFFT_.bins(); ++k) {
        acRe_[k] = acRe_[k] * acRe_[k] + acIm_[k] * acIm_[k];
        acIm_[k] = 0;
    }
    acFFT_.inverse(acRe_.data(), acIm_.data(), acOut_.data());
    int best = minLag;
    float bestV = -std::numeric_limits<float>::infinity();
    for (int lag = minLag; lag <= maxLag; ++lag)
        if (acOut_[lag] > bestV) { bestV = acOut_[lag]; best = lag; }
    const float strength = clamp(bestV / energy, 0, 1);
    if (best >= maxLag - 1 || best <= minLag + 1) {
        f.harmonicity = strength * 0.4f;
        f.f0Hz = 0;
        return;
    }
    f.harmonicity = strength;
    f.f0Hz = strength > 0.25f ? sampleRate_ / float(best) : 0;
}

std::pair<float, float> FeatureExtractor::modulation() {
    const int n = envHist_.count();
    if (n < 12) return {0, 0};
    const float mean = envHist_.mean();
    if (mean < 1e-6f) return {0, 0};
    const float frameRate = 1.0f / std::max(hop_, 1e-4f);
    for (int i = 0; i < n; ++i) {
        const float w = n > 1 ? 0.5f - 0.5f * std::cos(2 * kPi * float(i) / float(n - 1)) : 1.0f;
        scratch_[i] = (envHist_.at(i) - mean) * w;
    }
    float bestMag = -1, bestHz = 0, total = 0;
    for (int k = 0; k <= n / 2; ++k) {
        float sr = 0, si = 0;
        for (int t = 0; t < n; ++t) {
            const float a = -2 * kPi * float(k * t) / float(n);
            sr += scratch_[t] * std::cos(a);
            si += scratch_[t] * std::sin(a);
        }
        const float mk = std::sqrt(sr * sr + si * si);
        total += mk;
        const float hz = float(k) * frameRate / float(n);
        if (hz >= 1.5f && hz <= 10 && mk > bestMag) { bestMag = mk; bestHz = hz; }
    }
    if (bestMag < 0 || total < kEps) return {0, 0};
    const float depth = clamp(2 * bestMag / (float(n) * mean + kEps), 0, 1);
    return {depth, bestHz};
}

float FeatureExtractor::levelSlope() {
    const int n = dbHist_.count();
    if (n < 8) return 0;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < n; ++i) {
        const double a = double(float(i) * hop_), b = dbHist_.at(i);
        sx += a; sy += b; sxx += a * a; sxy += a * b;
    }
    const double dn = n;
    const double den = dn * sxx - sx * sx;
    if (std::abs(den) <= 1e-12) return 0;
    return clamp(float((dn * sxy - sx * sy) / den), -200, 200);
}

float FeatureExtractor::pitchVariation() {
    int c = 0;
    float s = 0;
    for (int i = 0; i < f0Hist_.count(); ++i) if (f0Hist_.at(i) > 0) { ++c; s += f0Hist_.at(i); }
    if (c < 6) return 0;
    const float m = s / float(c);
    float v = 0;
    for (int i = 0; i < f0Hist_.count(); ++i)
        if (f0Hist_.at(i) > 0) { const float d = f0Hist_.at(i) - m; v += d * d; }
    return std::sqrt(v / float(c));
}

std::pair<float, float> FeatureExtractor::peakTrack() {
    int c = 0;
    float s = 0, lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < peakHist_.count(); ++i) {
        const float v = peakHist_.at(i);
        if (std::isnan(v)) continue;
        ++c; s += v; lo = std::min(lo, v); hi = std::max(hi, v);
    }
    if (c < 5) return {0, 0};
    const float m = s / float(c);
    float v = 0;
    for (int i = 0; i < peakHist_.count(); ++i) {
        const float p = peakHist_.at(i);
        if (!std::isnan(p)) v += (p - m) * (p - m);
    }
    return {std::sqrt(v / float(c)), hi - lo};
}

}  // namespace aura
