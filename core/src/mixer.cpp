// Port of Mixer.swift.
#include "aura/mixer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "aura/dsp.hpp"
#include "aura/taxonomy.hpp"

namespace aura {

// ---------------------------------------------------------------- BandShaper

BandShaper::BandShaper(float sampleRate) : sampleRate_(sampleRate) {
    for (int b = 0; b < kBands; ++b) coeffs_[b] = peaking(kCentres[b], kQ, 0, sampleRate);
    interactionInverse();
}

BandShaper::Coeffs BandShaper::peaking(float f, float q, float gainDB, float sr) {
    const double a = std::pow(10.0, double(gainDB) / 40);
    const double w0 = 2 * M_PI * double(std::min(f, sr * 0.45f)) / double(sr);
    const double alpha = std::sin(w0) / (2 * double(q));
    const double c = std::cos(w0);
    const double a0 = 1 + alpha / a;
    return {(1 + alpha * a) / a0, -2 * c / a0, (1 - alpha * a) / a0, -2 * c / a0, (1 - alpha / a) / a0};
}

double BandShaper::responseDB(const std::array<Coeffs, kBands> &cs, float f, float sr) {
    const double w = 2 * M_PI * double(f) / double(sr);
    const double cw = std::cos(w), sw = std::sin(w), c2 = std::cos(2 * w), s2 = std::sin(2 * w);
    double db = 0;
    for (const auto &c : cs) {
        const double nr = c[0] + c[1] * cw + c[2] * c2, ni = -(c[1] * sw + c[2] * s2);
        const double dr = 1 + c[3] * cw + c[4] * c2, di = -(c[3] * sw + c[4] * s2);
        db += 10 * std::log10((nr * nr + ni * ni) / (dr * dr + di * di));
    }
    return db;
}

/// Measure each band's effect on every centre and invert, so band gains can
/// be solved for rather than guessed. Gauss-Jordan with partial pivoting.
void BandShaper::interactionInverse() {
    constexpr int n = kBands;
    const float probe = 6;
    double m[n][2 * n] = {};
    for (int j = 0; j < n; ++j) {
        std::array<Coeffs, kBands> cs;
        for (int b = 0; b < n; ++b) cs[b] = peaking(kCentres[b], kQ, b == j ? probe : 0, sampleRate_);
        for (int i = 0; i < n; ++i) m[i][j] = responseDB(cs, kCentres[i], sampleRate_) / probe;
    }
    for (int i = 0; i < n; ++i) m[i][n + i] = 1;
    bool ok = true;
    for (int col = 0; col < n && ok; ++col) {
        // First of the largest pivots, as Swift's max(by:) picks.
        int p = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(m[r][col]) > std::abs(m[p][col])) p = r;
        if (std::abs(m[p][col]) <= 1e-12) { ok = false; break; }
        if (p != col) for (int k = 0; k < 2 * n; ++k) std::swap(m[col][k], m[p][k]);
        const double d = m[col][col];
        for (int k = 0; k < 2 * n; ++k) m[col][k] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = m[r][col];
            for (int k = 0; k < 2 * n; ++k) m[r][k] -= f * m[col][k];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) decouple_[i][j] = ok ? m[i][n + j] : (i == j ? 1 : 0);
}

void BandShaper::setGains(const std::array<float, kBands> &g) {
    bool changed = false;
    for (int i = 0; i < kBands; ++i)
        if (std::abs(g[i] - target_[i]) >= 0.05f) changed = true;
    if (!changed) return;
    for (int i = 0; i < kBands; ++i) target_[i] = clamp(g[i], -40, 12);
    for (int i = 0; i < kBands; ++i) {
        double raw = 0;
        for (int j = 0; j < kBands; ++j) raw += decouple_[i][j] * double(target_[j]);
        coeffs_[i] = peaking(kCentres[i], kQ, float(std::max(-48.0, std::min(18.0, raw))), sampleRate_);
    }
}

bool BandShaper::isFlat() const {
    return std::all_of(target_.begin(), target_.end(), [](float v) { return std::abs(v) < 0.05f; });
}

float BandShaper::response(float f) const { return float(responseDB(coeffs_, f, sampleRate_)); }

void BandShaper::process(float *x, int n) {
    if (isFlat()) return;
    for (int b = 0; b < kBands; ++b) {
        const auto &c = coeffs_[b];
        double s1 = z1_[b], s2 = z2_[b];
        for (int i = 0; i < n; ++i) {
            const double v = x[i];
            const double y = c[0] * v + s1;
            s1 = c[1] * v - c[3] * y + s2;
            s2 = c[2] * v - c[4] * y;
            x[i] = float(y);
        }
        z1_[b] = s1;
        z2_[b] = s2;
    }
}

void BandShaper::reset() { z1_.fill(0); z2_.fill(0); }

// --------------------------------------------------------------- SoftLimiter

SoftLimiter::SoftLimiter(float sampleRate, float thresholdDB, float releaseMS)
    : threshold_(std::pow(10.0f, thresholdDB / 20)), release_(std::exp(-1.0f / (sampleRate * releaseMS / 1000))) {}

void SoftLimiter::process(float *x, int n) {
    float peak = 0;
    for (int i = 0; i < n; ++i) peak = std::max(peak, std::abs(x[i]));
    active_ = peak > threshold_;
    const float target = active_ ? threshold_ / peak : 1.0f;
    gain_ = target < gain_ ? target : target + (gain_ - target) * release_;
    for (int i = 0; i < n; ++i) x[i] *= gain_;
}

// ---------------------------------------------------------------- AudioMixer

AudioMixer::AudioMixer(float sampleRate, int maxBlock)
    : slewSamples_(int(sampleRate * 0.025f)), shaper_(sampleRate), limiter_(sampleRate), env_(maxBlock) {
    streamGain_.fill(1);
    for (int c = 0; c < kCategoryCount; ++c) {
        const auto &ci = kCategories[c];
        const float lo = std::max(ci.bandLoHz, 20.0f), hi = std::max(ci.bandHiHz, lo * 1.05f);
        for (int b = 0; b < BandShaper::kBands; ++b) {
            const float f = BandShaper::kCentres[b];
            const float bLo = std::log10(f / 1.6f), bHi = std::log10(f * 1.6f);
            weights_[c][b] = clamp(
                std::max(std::min(std::log10(hi), bHi) - std::max(std::log10(lo), bLo), 0.0f) / (bHi - bLo), 0, 1);
        }
    }
}

void AudioMixer::reset() {
    shaper_.reset();
    limiter_.reset();
    streamGain_.fill(1);
    streamGainDB_.fill(0);
    bandDB_.fill(0);
}

void AudioMixer::mix(const float *const *streams, const GainDecision *decisions, int nd, bool bypass,
                     float *out, int n) {
    if (bypass) {
        for (int i = 0; i < n; ++i) out[i] = streams[0][i] + streams[1][i] + streams[2][i] + streams[3][i];
        limiter_.process(out, n);
        return;
    }
    const Groups g = group(decisions, nd);
    std::fill(out, out + n, 0.0f);
    for (auto kind : {StreamKind::PrimarySpeech, StreamKind::SecondarySpeech, StreamKind::Transient}) {
        const int k = int(kind);
        const float db = g.has[k] ? g.db[k] : 0.0f;
        streamGainDB_[k] = db;
        const float tgt = std::pow(10.0f, db / 20);
        const float prev = streamGain_[k];
        const float *s = streams[k];
        const int ns = std::min(n, slewSamples_);
        for (int i = 0; i < n; ++i) {
            const float gain = i < ns ? prev + (tgt - prev) * float(i) / float(ns) : tgt;
            out[i] += s[i] * gain;
        }
        streamGain_[k] = tgt;
    }
    // Environment: frequency-selective shaping.
    const auto target = environmentBands(decisions, nd);
    for (int b = 0; b < BandShaper::kBands; ++b) {
        // Attenuate fast, recover slowly: a one-frame detection dropout must
        // not let the rumble surge back.
        const float rate = target[b] > bandDB_[b] ? kBandSlew * 0.25f : kBandSlew;
        bandDB_[b] += rate * (target[b] - bandDB_[b]);
    }
    shaper_.setGains(bandDB_);
    const float *e = streams[int(StreamKind::Environment)];
    std::copy(e, e + n, env_.begin());
    shaper_.process(env_.data(), n);
    for (int i = 0; i < n; ++i) out[i] += env_[i];
    float sum = 0;
    for (float v : bandDB_) sum += v;
    streamGainDB_[int(StreamKind::Environment)] = sum / float(BandShaper::kBands);
    limiter_.process(out, n);
}

/// One gain per scalar stream. Critical decisions take their stream; speech
/// decisions govern the whole speech path unless one is promoted (see the note
/// in mixer.py on why labels and streams differ).
AudioMixer::Groups AudioMixer::group(const GainDecision *ds, int n) const {
    Groups r;
    for (int k = 0; k < kStreamCount; ++k) {
        bool any = false, anyCritical = false;
        float maxCritical = -std::numeric_limits<float>::infinity(), num = 0, den = 0;
        for (int i = 0; i < n; ++i) {
            if (int(ds[i].stream) != k) continue;
            any = true;
            if (ds[i].alwaysAudible || ds[i].safetyOverride) {
                anyCritical = true;
                maxCritical = std::max(maxCritical, ds[i].gainDB);
            }
            const float w = std::max(ds[i].confidence, 1e-3f);
            num += w * ds[i].gainDB;
            den += w;
        }
        if (!any) continue;
        r.has[k] = true;
        r.db[k] = anyCritical ? maxCritical : num / den;
    }
    bool anySpeech = false, anyPromoted = false;
    float maxPromoted = -std::numeric_limits<float>::infinity(), num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        const bool primary = ds[i].stream == StreamKind::PrimarySpeech;
        if (!primary && ds[i].stream != StreamKind::SecondarySpeech) continue;
        anySpeech = true;
        if (primary && ds[i].priority >= Priority::High) {
            anyPromoted = true;
            maxPromoted = std::max(maxPromoted, ds[i].gainDB);
        }
        const float w = std::max(ds[i].confidence, 1e-3f);
        num += w * ds[i].gainDB;
        den += w;
    }
    if (anySpeech) {
        const int p = int(StreamKind::PrimarySpeech);
        r.has[p] = true;
        r.db[p] = anyPromoted ? maxPromoted : num / den;
    }
    return r;
}

std::array<float, BandShaper::kBands> AudioMixer::environmentBands(const GainDecision *ds, int n) const {
    constexpr int nb = BandShaper::kBands;
    std::array<float, nb> num{}, den{}, floor;
    floor.fill(-std::numeric_limits<float>::infinity());
    for (int i = 0; i < n; ++i) {
        const auto &d = ds[i];
        if (d.stream != StreamKind::Environment) continue;
        const auto &w = weights_[int(d.category)];
        for (int b = 0; b < nb; ++b) {
            const float wt = w[b] * std::max(d.confidence, 1e-3f);
            num[b] += wt * d.gainDB;
            den[b] += wt;
            if ((d.alwaysAudible || d.safetyOverride) && w[b] > 0.05f) floor[b] = std::max(floor[b], d.gainDB);
        }
    }
    // Absence of a detection is not detection of absence: hold the curve.
    if (std::none_of(den.begin(), den.end(), [](float v) { return v > 1e-6f; })) return bandDB_;
    std::array<float, nb> out;
    for (int b = 0; b < nb; ++b) {
        float v = den[b] > 1e-6f ? num[b] / den[b] : 0;
        if (std::isfinite(floor[b])) v = std::max(v, floor[b]);
        out[b] = clamp(v, -30, 12);
    }
    return out;
}

}  // namespace aura
