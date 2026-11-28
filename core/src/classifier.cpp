// Port of Classifier.swift; detector constants are identical.
#include "aura/classifier.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace aura {
namespace {

using Cue = std::pair<float, float>;   // (score, weight)

/// Weighted geometric blend. A single strongly contradicting cue can veto a
/// detection, which an arithmetic mean cannot do.
float combine(std::initializer_list<Cue> cues) {
    float a = 0, w = 0;
    for (const auto &[s, wt] : cues) { a += wt * std::log(std::max(s, 1e-3f)); w += wt; }
    return w > 0 ? clamp(std::exp(a / w), 0, 1) : 0;
}

float humanSpeech(const FrameFeatures &f) {
    return combine({{ramp(f.modulationDepth, 0.18f, 0.45f), 2.2f},
                    {ramp(f.voicing, 0.18f, 0.45f), 2.0f},
                    {window(f.modulationRateHz, 1.2f, 2.2f, 8.0f, 11.0f), 1.0f},
                    {ramp(f.lowTotal(), 0.06f, 0.22f), 1.4f},
                    {window(f.entropy, 0.28f, 0.48f, 0.86f, 0.95f), 1.2f},
                    {ramp(f.fluxVariance * 1000, 8, 45), 1.2f},
                    {invRamp(f.tonality, 0.50f, 0.85f), 1.0f}});
}
float crowdSpeech(const FrameFeatures &f) {
    return combine({{ramp(f.voicing, 0.14f, 0.38f), 2.2f},
                    {window(f.modulationDepth, 0.0f, 0.04f, 0.30f, 0.52f), 1.8f},
                    {window(f.entropy, 0.32f, 0.48f, 0.78f, 0.92f), 1.2f},
                    {invRamp(f.flatness, 0.08f, 0.28f), 1.4f},
                    {invRamp(f.lowTotal(), 0.10f, 0.30f), 1.6f},
                    {invRamp(f.tonality, 0.45f, 0.80f), 1.0f}});
}
float vehicleHorn(const FrameFeatures &f) {
    return combine({{ramp(f.tonality, 0.45f, 0.72f), 2.2f},
                    {window(f.tonalPeakHz, 180, 280, 2000, 2800), 1.8f},
                    {invRamp(f.peakRangeHz, 130, 400), 2.0f},
                    {invRamp(f.entropy, 0.38f, 0.72f), 1.4f},
                    {ramp(f.dbfs, -44, -22), 1.0f},
                    {invRamp(f.modulationDepth, 0.18f, 0.45f), 1.6f}});
}
float emergencySiren(const FrameFeatures &f) {
    return combine({{ramp(f.peakRangeHz, 140, 430), 2.6f},
                    {ramp(f.tonality, 0.45f, 0.78f), 1.8f},
                    {window(f.tonalPeakHz, 330, 520, 3200, 4500), 1.4f},
                    {invRamp(f.entropy, 0.32f, 0.68f), 1.2f},
                    {ramp(f.dbfs, -50, -28), 0.8f}});
}
float engineNoise(const FrameFeatures &f) {
    return combine({{ramp(f.lowTotal(), 0.25f, 0.55f), 2.5f},
                    {invRamp(f.centroidHz, 180, 700), 2.0f},
                    {invRamp(f.modulationDepth, 0.14f, 0.45f), 1.2f},
                    {ramp(f.stationarity, 0.58f, 0.92f), 1.0f},
                    {invRamp(f.zcr, 0.10f, 0.34f), 1.0f},
                    {invRamp(f.tonality, 0.55f, 0.85f), 0.8f}});
}
float generalTraffic(const FrameFeatures &f) {
    return combine({{ramp(f.flatness, 0.10f, 0.32f), 1.8f},
                    {ramp(f.entropy, 0.58f, 0.84f), 1.6f},
                    {window(f.centroidHz, 380, 850, 3600, 6200), 1.4f},
                    {invRamp(f.voicing, 0.12f, 0.38f), 1.6f},
                    {invRamp(f.tonality, 0.35f, 0.72f), 1.0f},
                    {ramp(f.dbfs, -46, -26), 1.0f},
                    {invRamp(f.hfTotal(), 0.18f, 0.42f), 0.8f}});
}
float alarm(const FrameFeatures &f) {
    return combine({{window(f.tonalPeakHz, 1700, 2500, 6200, 8200), 2.2f},
                    {ramp(f.tonality, 0.42f, 0.70f), 1.6f},
                    {ramp(f.modulationDepth, 0.14f, 0.45f), 1.8f},
                    {invRamp(f.entropy, 0.28f, 0.62f), 1.0f},
                    {invRamp(f.peakRangeHz, 140, 420), 1.0f}});
}
float warningSignal(const FrameFeatures &f) {
    return combine({{window(f.tonalPeakHz, 560, 780, 1750, 2500), 2.2f},
                    {ramp(f.tonality, 0.42f, 0.72f), 1.6f},
                    {ramp(f.modulationDepth, 0.12f, 0.42f), 1.6f},
                    {invRamp(f.entropy, 0.28f, 0.62f), 1.0f},
                    {invRamp(f.peakRangeHz, 140, 420), 1.2f}});
}
float bicycleBell(const FrameFeatures &f) {
    return combine({{ramp(f.tonality, 0.58f, 0.88f), 2.0f},
                    {window(f.tonalPeakHz, 1400, 1900, 7000, 9200), 1.8f},
                    {invRamp(f.entropy, 0.20f, 0.58f), 1.4f},
                    {invRamp(f.modulationDepth, 0.22f, 0.52f), 1.2f},
                    {invRamp(f.peakRangeHz, 130, 400), 1.0f}});
}
float music(const FrameFeatures &f) {
    return combine({{invRamp(f.fluxVariance * 1000, 10, 45), 1.8f},
                    {ramp(f.tonality, 0.22f, 0.52f), 1.4f},
                    {window(f.modulationDepth, 0.0f, 0.03f, 0.32f, 0.58f), 1.4f},
                    {ramp(f.stationarity, 0.72f, 0.95f), 1.2f},
                    {window(f.entropy, 0.30f, 0.45f, 0.76f, 0.90f), 1.2f},
                    {ramp(f.lowTotal(), 0.06f, 0.24f), 1.0f},
                    {ramp(f.voicing, 0.10f, 0.35f), 0.8f}});
}
float mechanicalNoise(const FrameFeatures &f) {
    return combine({{ramp(f.hfTotal(), 0.10f, 0.34f), 2.0f},
                    {window(f.centroidHz, 1100, 2100, 6800, 9500), 1.6f},
                    {ramp(f.fluxVariance * 1000, 4, 26), 1.4f},
                    {ramp(f.entropy, 0.52f, 0.80f), 1.2f},
                    {invRamp(f.voicing, 0.12f, 0.38f), 1.0f},
                    {ramp(f.dbfs, -52, -30), 0.8f}});
}
float announcement(const FrameFeatures &f) {
    return combine({{ramp(f.modulationDepth, 0.26f, 0.50f), 2.8f},
                    {ramp(f.voicing, 0.22f, 0.48f), 1.6f},
                    {invRamp(f.lowTotal(), 0.05f, 0.20f), 2.2f},
                    {invRamp(f.hfTotal(), 0.04f, 0.20f), 1.2f},
                    {window(f.entropy, 0.18f, 0.30f, 0.64f, 0.86f), 1.0f},
                    {ramp(f.fluxVariance * 1000, 8, 45), 1.0f}});
}
float approachingVehicle(const FrameFeatures &f) {
    return combine({{ramp(f.levelSlopeDBs, 2.0f, 12.0f), 2.6f},
                    {ramp(f.lowTotal(), 0.12f, 0.42f), 1.6f},
                    {ramp(f.dbfs, -52, -32), 1.0f},
                    {invRamp(f.modulationDepth, 0.30f, 0.65f), 0.6f},
                    {invRamp(f.voicing, 0.15f, 0.40f), 2.0f}});
}
float ambient(const FrameFeatures &f) {
    return combine({{invRamp(f.dbfs, -52, -28), 1.4f},
                    {ramp(f.flatness, 0.14f, 0.40f), 1.2f},
                    {invRamp(f.tonality, 0.25f, 0.62f), 1.0f},
                    {invRamp(f.voicing, 0.12f, 0.35f), 1.0f},
                    {invRamp(f.modulationDepth, 0.18f, 0.45f), 0.8f}});
}

float detect(SoundCategory c, const FrameFeatures &f) {
    switch (c) {
        case SoundCategory::HumanSpeech: return humanSpeech(f);
        case SoundCategory::CrowdSpeech: return crowdSpeech(f);
        case SoundCategory::VehicleHorn: return vehicleHorn(f);
        case SoundCategory::EmergencySiren: return emergencySiren(f);
        case SoundCategory::EngineNoise: return engineNoise(f);
        case SoundCategory::GeneralTraffic: return generalTraffic(f);
        case SoundCategory::Alarm: return alarm(f);
        case SoundCategory::Music: return music(f);
        case SoundCategory::MechanicalNoise: return mechanicalNoise(f);
        case SoundCategory::Announcement: return announcement(f);
        case SoundCategory::BicycleBell: return bicycleBell(f);
        case SoundCategory::ApproachingVehicle: return approachingVehicle(f);
        case SoundCategory::WarningSignal: return warningSignal(f);
        case SoundCategory::Ambient: return ambient(f);
    }
    return 0;
}

/// Where each category is analysed; -1 means the full mix. Narrowband events
/// stay on the mix: see dsp_classifier.py on why the isolated transient stream
/// produced siren false positives.
int analysedOn(SoundCategory c) {
    switch (c) {
        case SoundCategory::HumanSpeech:
        case SoundCategory::Announcement: return int(StreamKind::PrimarySpeech);
        case SoundCategory::CrowdSpeech: return int(StreamKind::SecondarySpeech);
        case SoundCategory::EngineNoise:
        case SoundCategory::GeneralTraffic:
        case SoundCategory::MechanicalNoise:
        case SoundCategory::Music:
        case SoundCategory::ApproachingVehicle: return int(StreamKind::Environment);
        default: return -1;
    }
}

}  // namespace

SoundClassifier::SoundClassifier(float sampleRate, int frameLength) : mixFX_(sampleRate, frameLength) {
    for (auto &fx : streamFX_) fx = std::make_unique<FeatureExtractor>(sampleRate, frameLength);
    levels_.fill(-90.0f);
}

void SoundClassifier::reset() {
    mixFX_.reset();
    for (auto &fx : streamFX_) fx->reset();
    smoothed_.fill(0);
}

void SoundClassifier::scale(SoundCategory c, float f) { raw_[int(c)] *= clamp(f, 0, 1); }

template <size_t N>
void SoundClassifier::compete(const std::array<SoundCategory, N> &group, float gamma) {
    // First maximum wins ties, as Swift's max(by:) does.
    auto best = *std::max_element(group.begin(), group.end(),
                                  [&](SoundCategory a, SoundCategory b) { return score(a) < score(b); });
    const float b = score(best);
    if (b <= 1e-3f) return;
    for (auto c : group)
        if (c != best) scale(c, std::pow(score(c) / b, gamma));
}

void SoundClassifier::applyExclusions() {
    using S = SoundCategory;
    const std::array<S, 5> tonal{S::EmergencySiren, S::VehicleHorn, S::Alarm, S::WarningSignal, S::BicycleBell};
    compete(tonal, 2.0f);
    compete(std::array<S, 3>{S::HumanSpeech, S::CrowdSpeech, S::Announcement}, 1.6f);
    compete(std::array<S, 3>{S::GeneralTraffic, S::MechanicalNoise, S::Ambient}, 1.3f);
    compete(std::array<S, 2>{S::Music, S::CrowdSpeech}, 1.5f);
    compete(std::array<S, 2>{S::Music, S::EngineNoise}, 1.5f);

    float tonalStrength = 0;
    for (auto c : tonal) tonalStrength = std::max(tonalStrength, score(c));
    if (tonalStrength > 0.45f) {
        const float veto = 1 - 0.85f * tonalStrength;
        for (auto c : {S::CrowdSpeech, S::Music, S::HumanSpeech, S::Announcement, S::GeneralTraffic, S::Ambient})
            scale(c, veto);
    }
    const float approaching = score(S::ApproachingVehicle);
    if (approaching > 0.45f) {
        const float claim = 1 - 0.85f * approaching;
        scale(S::EngineNoise, claim);
        scale(S::GeneralTraffic, claim);
    }
    float fg = 0;
    for (int i = 0; i < kCategoryCount; ++i)
        if (S(i) != S::Ambient) fg = std::max(fg, raw_[i]);
    scale(S::Ambient, std::pow(std::max(1 - fg, 0.0f), 1.6f));
}

int SoundClassifier::classify(const float *mix, int n, const float *const *streams, SoundEvent *out) {
    const FrameFeatures mixF = mixFX_.extract(mix, n);
    lastMix_ = mixF;
    std::array<FrameFeatures, kStreamCount> streamF;
    if (streams)
        for (int k = 0; k < kStreamCount; ++k) streamF[k] = streamFX_[k]->extract(streams[k], n);
    const bool silent = mixF.dbfs < kSilenceFloorDBFS;

    for (int i = 0; i < kCategoryCount; ++i) {
        const auto c = SoundCategory(i);
        const int on = analysedOn(c);
        const FrameFeatures &f = (on >= 0 && streams) ? streamF[on] : mixF;
        float s = 0;
        if (!(silent && c != SoundCategory::Ambient)) {
            s = detect(c, f);
            if (on >= 0 && streams && f.dbfs < kSilenceFloorDBFS) s = 0;
        }
        raw_[i] = s;
        levels_[i] = f.dbfs;
    }
    applyExclusions();

    int count = 0;
    for (int i = 0; i < kCategoryCount; ++i) {
        const float s = raw_[i], prev = smoothed_[i];
        const float v = prev + (s > prev ? kAttack : kRelease) * (s - prev);
        smoothed_[i] = v;
        if (v >= threshold) out[count++] = makeEvent(SoundCategory(i), v, levels_[i]);
    }
    if (count == 0)
        out[count++] = makeEvent(SoundCategory::Ambient,
                                 std::max(smoothed_[int(SoundCategory::Ambient)], 0.3f), mixF.dbfs);
    std::stable_sort(out, out + count, [](const SoundEvent &a, const SoundEvent &b) {
        return a.confidence > b.confidence;
    });
    return count;
}

}  // namespace aura
