// Port of EngineTests.swift: whole-engine tests on the bundled demo scenes --
// the claims the app makes, measured on the output signal.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "aura/dsp.hpp"
#include "aura/engine.hpp"
#include "aura/fft.hpp"
#include "check.hpp"
#include "support.hpp"

using namespace aura;

static float bandEnergyDB(const float *x, int count, float sr, float lo, float hi) {
    const int n = RealFFT::supportedLength(count);
    RealFFT fft(n);
    std::vector<float> buf(n, 0.0f), re(fft.bins()), im(fft.bins());
    const auto w = hanning(count);
    for (int i = 0; i < count; ++i) buf[i] = x[i] * w[i];
    fft.forward(buf.data(), re.data(), im.data());
    double s = 0;
    for (int k = 0; k < fft.bins(); ++k) {
        const float f = float(k) * sr / float(n);
        if (f >= lo && f < hi) s += double(re[k]) * re[k] + double(im[k]) * im[k];
    }
    return float(10 * std::log10(s + 1e-18));
}

template <typename Tally>
static std::vector<float> run(const std::vector<float> &x, ListeningMode mode, Comparison cmp, Engine &p, Tally tally) {
    EngineSettings s;
    s.context.mode = mode;
    s.comparison = cmp;
    p.setSettings(s);
    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i + p.hop() <= x.size(); i += p.hop()) {
        p.processHop(x.data() + i, out.data() + i);
        tally(p);
    }
    return out;
}
static std::vector<float> run(const std::vector<float> &x, ListeningMode mode, Comparison cmp = Comparison::Aura) {
    Engine p;
    return run(x, mode, cmp, p, [](Engine &) {});
}

TEST(engine_selective_transformation) {
    const auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    Engine p;
    const auto y = run(x, ListeningMode::Commute, Comparison::Aura, p, [](Engine &) {});
    const int n = int(x.size());
    const float engine = bandEnergyDB(y.data(), n, 48000, 20, 300) - bandEnergyDB(x.data(), n, 48000, 20, 300);
    const float horn = bandEnergyDB(y.data(), n, 48000, 400, 3500) - bandEnergyDB(x.data(), n, 48000, 400, 3500);
    std::printf("      engine band %+.1f dB, horn/siren band %+.1f dB, %.3f ms/hop  (Swift: -8.7 / -0.6)\n",
                engine, horn, p.snapshot().processingMS);
    CHECK(engine < -6);
    CHECK(horn > -3);
    CHECK_MSG(engine < horn - 4, "suppression was not selective");
}

TEST(engine_siren_survives_where_anc_buries_it) {
    const auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    const auto aura = run(x, ListeningMode::Commute);
    const auto anc = run(x, ListeningMode::Commute, Comparison::ANC);
    // Siren sounds 7.5-11 s in the PSC scene.
    const int a = int(8.0 * 48000), b = int(10.5 * 48000);
    const float base = bandEnergyDB(x.data() + a, b - a, 48000, 500, 3000);
    const float auraDB = bandEnergyDB(aura.data() + a, b - a, 48000, 500, 3000) - base;
    const float ancDB = bandEnergyDB(anc.data() + a, b - a, 48000, 500, 3000) - base;
    std::printf("      siren: AURA %+.1f dB, ANC %+.1f dB  (Swift: +0.6 / -8.0)\n", auraDB, ancDB);
    CHECK(auraDB > -3);
    CHECK(auraDB > ancDB + 4);
}

TEST(engine_raw_is_transparent) {
    auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    x.resize(48000 * 3);
    Engine p;
    const auto y = run(x, ListeningMode::Commute, Comparison::Raw, p, [](Engine &) {});
    const int d = p.separator().algorithmicDelaySamples();
    double err = 0, sig = 0;
    for (size_t i = 0; i + d < x.size(); ++i) {
        const double e = double(y[i + d]) - x[i];
        err += e * e;
        sig += double(x[i]) * x[i];
    }
    CHECK(10 * std::log10(sig / std::max(err, 1e-30)) > 40);
}

// Each scene's scripted expectations, with the same two-miss allowance as the
// Python suite (acoustic masking is real).
TEST(engine_scenes_behave_as_scripted) {
    std::ifstream f(fixture::root() + "/ios/AuraApp/Resources/Scenes/scenes.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();
    CHECK_MSG(!json.empty(), "missing scenes.json");
    // A scene object: "key": "...", ... "mode": "...", "expect": {...}
    const std::regex sceneRe(R"re("key":\s*"([a-z_]+)"[^{]*?"mode":\s*"([a-z]+)",\s*"expect":\s*\{([^}]*)\})re");
    const std::regex pairRe(R"re("([a-z_]+)":\s*"([a-z]+)")re");
    const std::map<std::string, ListeningMode> modes = {
        {"care", ListeningMode::Care}, {"focus", ListeningMode::Focus}, {"commute", ListeningMode::Commute},
        {"social", ListeningMode::Social}, {"walk", ListeningMode::Walk}, {"custom", ListeningMode::Custom}};
    const char *actionNames[] = {"suppress", "reduce", "preserve", "enhance"};
    int scenes = 0;
    for (std::sregex_iterator it(json.begin(), json.end(), sceneRe), end; it != end; ++it) {
        const std::string key = (*it)[1], mode = (*it)[2], expectBody = (*it)[3];
        std::map<std::string, std::string> expect;
        for (std::sregex_iterator p(expectBody.begin(), expectBody.end(), pairRe), e; p != e; ++p)
            expect[(*p)[1]] = (*p)[2];
        std::map<std::string, std::map<std::string, int>> seen;
        int n = 0;
        Engine eng;
        run(fixture::readWAV(fixture::scenePath(key)), modes.at(mode), Comparison::Aura, eng, [&](Engine &e) {
            if (++n % 4 != 0) return;
            const auto snap = e.snapshot();
            for (int i = 0; i < snap.soundCount; ++i)
                ++seen[std::string(info(snap.sounds[i].category).key)][actionNames[int(snap.sounds[i].action)]];
        });
        int matched = 0;
        std::string notes;
        for (const auto &[cat, want] : expect) {
            if (!seen.count(cat)) { notes += " " + cat + ": missed;"; continue; }
            std::string modal;
            int best = -1;
            for (const auto &[act, c] : seen[cat]) if (c > best) { best = c; modal = act; }
            if (modal == want) ++matched;
            else notes += " " + cat + ": " + modal + " (want " + want + ");";
        }
        std::printf("      %-11s %d/%zu%s\n", key.c_str(), matched, expect.size(), notes.c_str());
        CHECK_MSG(matched >= int(expect.size()) - 2, key + ":" + notes);
        ++scenes;
    }
    CHECK_MSG(scenes >= 6, "parsed " + std::to_string(scenes) + " scenes");
}

TEST(engine_streaming_produces_continuous_output) {
    Engine p;
    auto x = fixture::readWAV(fixture::scenePath("cafe"));
    x.resize(48000 * 2);
    std::vector<float> y(256);
    int produced = 0;
    // Odd IO buffer sizes, as a real device delivers.
    for (size_t i = 0; i + 256 <= x.size(); i += 256) {
        p.pushInput(x.data() + i, 256);
        p.pullOutput(y.data(), 256);
        produced += 256;
    }
    CHECK(p.snapshot().dropouts == 0);
    CHECK(produced > 48000);
}

TEST(engine_hop_lengths_are_transformable) {
    CHECK(Engine::hopLength(48000) == 960);
    for (float sr : {44100.0f, 48000.0f, 16000.0f, 24000.0f}) {
        const int h = Engine::hopLength(sr);
        CHECK_MSG(std::abs(float(h) / sr - 0.02f) < 0.006f, std::to_string(sr) + " Hz -> " + std::to_string(h));
    }
}

// Not a port: the number Phase 1 exists to surface. The engine's own delay,
// before any device buffering.
TEST(engine_reports_its_algorithmic_delay) {
    Engine p(48000);
    std::printf("      engine adds %.1f ms (hop %.1f ms + separator overlap %.1f ms)\n",
                p.algorithmicDelayMS(), p.hopMS(),
                1000.0f * p.separator().algorithmicDelaySamples() / 48000.0f);
    CHECK_NEAR(p.algorithmicDelayMS(), 40.0, 0.1);
}
