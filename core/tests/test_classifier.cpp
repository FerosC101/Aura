// Port of ClassifierTests.swift: same sources, same recall floors.
#include <chrono>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "check.hpp"
#include "support.hpp"

using aura::SoundCategory;
using S = SoundCategory;

TEST(classifier_isolated_sources_are_detected) {
    // The same floors as tests/test_classification.py and the Swift port.
    const std::vector<std::tuple<const char *, S, double>> expected = {
        {"human_speech", S::HumanSpeech, 0.50},       {"crowd_speech", S::CrowdSpeech, 0.70},
        {"engine_noise", S::EngineNoise, 0.80},       {"general_traffic", S::GeneralTraffic, 0.70},
        {"vehicle_horn", S::VehicleHorn, 0.70},       {"emergency_siren", S::EmergencySiren, 0.70},
        {"alarm", S::Alarm, 0.50},                    {"music", S::Music, 0.70},
        {"mechanical_noise", S::MechanicalNoise, 0.70}, {"announcement", S::Announcement, 0.50},
        {"approaching_vehicle", S::ApproachingVehicle, 0.70}, {"warning_signal", S::WarningSignal, 0.50},
    };
    for (const auto &[file, cat, floor] : expected) {
        const auto x = fixture::load(std::string("sources/") + file + ".wav");
        CHECK_MSG(!x.empty(), std::string("missing fixture ") + file);
        const auto t = fixture::classify(x);
        const double recall = double(t.counts.count(cat) ? t.counts.at(cat) : 0) / t.scored;
        std::printf("      %-20s %5.0f%%  (floor %.0f%%)\n", file, recall * 100, floor * 100);
        CHECK_MSG(recall >= floor, std::string(file) + " below its recall floor");
    }
}

TEST(classifier_siren_and_horn_are_distinguished) {
    for (auto [truth, rival] : {std::pair{S::EmergencySiren, S::VehicleHorn}, std::pair{S::VehicleHorn, S::EmergencySiren}}) {
        const auto t = fixture::classify(fixture::load(std::string("sources/") +
                                                       std::string(aura::info(truth).key) + ".wav"));
        auto get = [&](S c) { return t.counts.count(c) ? t.counts.at(c) : 0; };
        CHECK_MSG(get(truth) > get(rival), std::string(aura::info(truth).key) + " not preferred");
    }
}

TEST(classifier_silence_is_ambient_only) {
    const auto t = fixture::classify(std::vector<float>(960 * 60, 0.0f));
    CHECK(t.counts.size() == 1 && t.counts.count(S::Ambient) == 1);
}

TEST(classifier_fits_the_realtime_budget) {
    const auto x = fixture::load("sources/general_traffic.wav");
    aura::SoundClassifier clf(fixture::kSampleRate, fixture::kHop);
    aura::SoundEvent ev[aura::SoundClassifier::kMaxEvents];
    const int frames = int(x.size()) / fixture::kHop;
    const auto start = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) clf.classify(x.data() + f * fixture::kHop, fixture::kHop, nullptr, ev);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / frames;
    std::printf("      classifier: %.3f ms/frame\n", ms);
    CHECK_MSG(ms < 10, "classification alone would eat half the 20 ms budget");
}
