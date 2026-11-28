// Port of PolicyMixerTests.swift. The safety tests are the guarantees the
// product's "Safety Sounds: Always On" rests on.
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "aura/mixer.hpp"
#include "aura/policy.hpp"
#include "check.hpp"

using namespace aura;
using S = SoundCategory;

static PolicyContext ctx(ListeningMode m) { PolicyContext c; c.mode = m; return c; }

// The worked examples from the brief.
TEST(policy_brief_examples) {
    PolicyEngine p;
    const auto horn = p.explain(S::VehicleHorn, ctx(ListeningMode::Walk));
    CHECK(horn.priority == Priority::Critical);
    CHECK(horn.gainDB >= 0);
    const auto engine = p.explain(S::EngineNoise, ctx(ListeningMode::Commute));
    CHECK(engine.action == SoundAction::Suppress);
    CHECK(engine.gainDB <= -12);
    CHECK(p.explain(S::HumanSpeech, ctx(ListeningMode::Social)).action == SoundAction::Enhance);
}

// Every safety category, every mode, with a hostile override: nothing can
// take a siren below the floor.
TEST(policy_safety_sounds_are_never_silenced) {
    PolicyEngine p;
    for (int c = 0; c < kCategoryCount; ++c) {
        if (!kCategories[c].safetyCritical) continue;
        for (int m = 0; m < kModeCount; ++m) {
            PolicyContext x = ctx(ListeningMode(m));
            x.userOverride[c] = -40;
            x.suppressionStrength = 1.5f;
            x.learnedBias[c] = -6;
            const auto d = p.explain(S(c), x);
            CHECK_MSG(d.gainDB >= SafetyGuard::kMinGainDB,
                      std::string(kCategories[c].key) + " in mode " + std::to_string(m));
            CHECK(d.alwaysAudible);
        }
    }
}

TEST(policy_uncertain_safety_sound_is_kept) {
    GainDecision d{S::EmergencySiren, SoundAction::Suppress, -18, Priority::Low, StreamKind::Transient};
    const bool overridden = SafetyGuard().apply(d, makeEvent(S::EmergencySiren, 0.45f, -30), -30);
    CHECK(overridden);
    CHECK(d.gainDB >= 0);
}

TEST(policy_person_lock_promotes_and_ducks) {
    PolicyEngine p;
    PolicyContext locked = ctx(ListeningMode::Social);
    locked.personLockActive = true;
    CHECK(p.explain(S::HumanSpeech, locked).gainDB > p.explain(S::HumanSpeech, ctx(ListeningMode::Social)).gainDB);
    CHECK(p.explain(S::CrowdSpeech, locked).gainDB < p.explain(S::CrowdSpeech, ctx(ListeningMode::Social)).gainDB);
}

// Care mode's reason to exist, pinned as in tests/test_policy_and_safety.py.
TEST(policy_care_mode_beats_social_on_competing_speech) {
    PolicyEngine p;
    CHECK(p.explain(S::HumanSpeech, ctx(ListeningMode::Care)).action == SoundAction::Enhance);
    CHECK(p.explain(S::CrowdSpeech, ctx(ListeningMode::Care)).gainDB <
          p.explain(S::CrowdSpeech, ctx(ListeningMode::Social)).gainDB);
}

TEST(mixer_shaper_hits_targets) {
    BandShaper s(48000);
    const std::array<float, BandShaper::kBands> target = {-18, -18, -6, 0, 0, 0};
    s.setGains(target);
    for (int i = 0; i < BandShaper::kBands; ++i)
        CHECK_NEAR(s.response(BandShaper::kCentres[i]), target[i], 1.5);
}

TEST(mixer_engine_suppression_leaves_horn_band_alone) {
    AudioMixer m(48000, 960);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-0.1f, 0.1f);
    std::vector<std::vector<float>> streams(4, std::vector<float>(960));
    for (auto &s : streams) for (auto &v : s) v = u(rng);
    const float *ptrs[4] = {streams[0].data(), streams[1].data(), streams[2].data(), streams[3].data()};
    std::vector<float> out(960);
    GainDecision d{S::EngineNoise, SoundAction::Suppress, -18, Priority::Low, StreamKind::Environment, 0.95f};
    for (int i = 0; i < 80; ++i) m.mix(ptrs, &d, 1, false, out.data(), 960);
    CHECK(m.bandDB()[0] < -10);
    CHECK(m.bandDB()[1] < -10);
    for (int b = 3; b < 6; ++b) CHECK_MSG(std::abs(m.bandDB()[b]) < 2, "horn band " + std::to_string(b) + " disturbed");
}

TEST(mixer_limiter_prevents_clipping) {
    SoftLimiter l(48000);
    std::vector<float> x(960, 4.0f);
    l.process(x.data(), 960);
    float peak = 0;
    for (float v : x) peak = std::max(peak, std::abs(v));
    CHECK(peak <= std::pow(10.0f, -1.0f / 20) + 1e-3f);
}
