// Port of SeparatorTests.swift.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "aura/separator.hpp"
#include "check.hpp"
#include "support.hpp"

using aura::StreamKind;

// Streams must sum back to the delayed input. The mixer's whole model depends
// on this: without it, bypass would not be transparent.
TEST(separator_streams_sum_to_input) {
    const auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    CHECK_MSG(!x.empty(), "missing psc_demo.wav");
    aura::SourceSeparator sep(48000, 960);
    double err = 0, sig = 0;
    const size_t end = std::min<size_t>(x.size(), 960 * 300);
    for (size_t i = 0; i + 960 <= end; i += 960) {
        sep.separate(x.data() + i);
        if (i >= 960) {
            for (int j = 0; j < 960; ++j) {
                float sum = 0;
                for (int k = 0; k < aura::kStreamCount; ++k) sum += sep.outputs()[k][j];
                const float ref = x[i - 960 + j];
                err += double(sum - ref) * (sum - ref);
                sig += double(ref) * ref;
            }
        }
    }
    const double snr = 10 * std::log10(sig / std::max(err, 1e-30));
    std::printf("      reconstruction SNR %.1f dB (Swift: 135 dB, Python float64: 153 dB)\n", snr);
    CHECK(snr > 90);
}

static std::vector<double> route(const std::string &file) {
    const auto x = fixture::load("sources/" + file + ".wav");
    aura::SourceSeparator sep(48000, 960);
    std::vector<double> e(4, 0);
    for (size_t i = 0; i + 960 <= x.size(); i += 960) {
        sep.separate(x.data() + i);
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 960; ++j) e[k] += double(sep.outputs()[k][j]) * sep.outputs()[k][j];
    }
    double t = 1e-18;
    for (double v : e) t += v;
    for (double &v : e) v /= t;
    return e;
}

TEST(separator_routing) {
    const auto engine = route("engine_noise"), siren = route("emergency_siren");
    const auto speech = route("human_speech"), traffic = route("general_traffic");
    std::printf("      engine env %.4f, siren transient %.4f, speech primary %.4f, traffic env %.4f\n",
                engine[3], siren[2], speech[0], traffic[3]);
    CHECK(engine[int(StreamKind::Environment)] > 0.9);
    CHECK(siren[int(StreamKind::Transient)] > 0.6);
    CHECK(speech[0] + speech[1] > 0.5);
    CHECK(speech[int(StreamKind::Transient)] < 0.15);
    CHECK_MSG(traffic[int(StreamKind::Environment)] > 0.9, "road noise leaking into speech");
}
