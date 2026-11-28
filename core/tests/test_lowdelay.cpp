// The low-delay path: what it promises (no added delay, the same decisions,
// the safety floor) and what it costs (separating sounds that share a band),
// both measured rather than asserted from the design.
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "aura/dsp.hpp"
#include "aura/engine.hpp"
#include "aura/fft.hpp"
#include "check.hpp"
#include "support.hpp"

using namespace aura;

namespace {

float bandEnergyDB(const float *x, int count, float lo, float hi) {
    const int n = RealFFT::supportedLength(count);
    RealFFT fft(n);
    std::vector<float> buf(n, 0.0f), re(fft.bins()), im(fft.bins());
    const auto w = hanning(count);
    for (int i = 0; i < count; ++i) buf[i] = x[i] * w[i];
    fft.forward(buf.data(), re.data(), im.data());
    double s = 0;
    for (int k = 0; k < fft.bins(); ++k) {
        const float f = float(k) * 48000.0f / float(n);
        if (f >= lo && f < hi) s += double(re[k]) * re[k] + double(im[k]) * im[k];
    }
    return float(10 * std::log10(s + 1e-18));
}

std::vector<float> runPath(const std::vector<float> &x, Path path, ListeningMode mode,
                           Comparison cmp = Comparison::Aura, int block = 960) {
    Engine e(48000, 0.02f, path);
    EngineSettings s;
    s.context.mode = mode;
    s.comparison = cmp;
    e.setSettings(s);
    std::vector<float> y(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); i += block) {
        const int n = int(std::min<size_t>(block, x.size() - i));
        e.process(x.data() + i, y.data() + i, n);
    }
    return y;
}

}  // namespace

// The promise: no output sample waits for any input sample after it.
TEST(lowdelay_adds_no_delay) {
    Engine stream(48000, 0.02f, Path::Stream), low(48000, 0.02f, Path::LowDelay);
    std::printf("      added delay: stream path %.1f ms, low-delay path %.1f ms (decision lag %.1f ms)\n",
                stream.addedDelayMS(), low.addedDelayMS(), low.decisionLagMS());
    CHECK(low.addedDelayMS() == 0.0f);

    // Raw is the input itself, sample for sample, at any block size.
    auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    x.resize(48000 * 2);
    const auto raw = runPath(x, Path::LowDelay, ListeningMode::Commute, Comparison::Raw, 96);
    double err = 0;
    for (size_t i = 0; i < x.size(); ++i) err = std::max(err, double(std::abs(raw[i] - x[i])));
    CHECK_MSG(err < 1e-6, "raw is not the input: max diff " + std::to_string(err));

    // With AURA shaping the sound, the output still lines up with the input:
    // cross-correlation peaks at lag 0. The stream path peaks two hops late.
    auto lagOf = [&](const std::vector<float> &y) {
        int best = 0;
        double bestV = -1;
        for (int lag = 0; lag <= 2400; lag += 1) {
            double v = 0;
            for (size_t i = 48000; i + lag < y.size(); i += 7) v += double(y[i + lag]) * x[i];
            if (v > bestV) { bestV = v; best = lag; }
        }
        return best;
    };
    const int lowLag = lagOf(runPath(x, Path::LowDelay, ListeningMode::Commute));
    const int streamLag = lagOf(runPath(x, Path::Stream, ListeningMode::Commute));
    std::printf("      measured alignment: low-delay %d samples, stream %d samples (%.1f ms)\n",
                lowLag, streamLag, streamLag / 48.0);
    CHECK_MSG(lowLag <= 2, "low-delay output lags by " + std::to_string(lowLag) + " samples");
}

// A phone hands the engine whatever block size its driver likes -- 96 frames
// on the Honor X9c. The result must not depend on it.
TEST(lowdelay_is_identical_at_any_block_size) {
    auto x = fixture::readWAV(fixture::scenePath("clinic"));
    x.resize(48000 * 3);
    const auto ref = runPath(x, Path::LowDelay, ListeningMode::Care, Comparison::Aura, 960);
    for (int block : {96, 37, 1, 480, 2000}) {
        const auto y = runPath(x, Path::LowDelay, ListeningMode::Care, Comparison::Aura, block);
        double err = 0;
        for (size_t i = 0; i < x.size(); ++i) err = std::max(err, double(std::abs(y[i] - ref[i])));
        CHECK_MSG(err < 1e-6, "block " + std::to_string(block) + " differs by " + std::to_string(err));
    }
}

// The headline numbers, both paths side by side on the same scene.
TEST(lowdelay_keeps_the_band_results) {
    const auto x = fixture::readWAV(fixture::scenePath("psc_demo"));
    const int n = int(x.size());
    const auto low = runPath(x, Path::LowDelay, ListeningMode::Commute);
    const auto stream = runPath(x, Path::Stream, ListeningMode::Commute);
    const auto anc = runPath(x, Path::LowDelay, ListeningMode::Commute, Comparison::ANC);
    const int d = 1920;   // align the stream path's 40 ms for a fair window
    auto change = [&](const std::vector<float> &y, int shift, int a, int b, float lo, float hi) {
        return bandEnergyDB(y.data() + a + shift, b - a, lo, hi) - bandEnergyDB(x.data() + a, b - a, lo, hi);
    };
    const float lowEngine = change(low, 0, 0, n - d, 20, 300), strEngine = change(stream, d, 0, n - d, 20, 300);
    const float lowMid = change(low, 0, 0, n - d, 400, 3500), strMid = change(stream, d, 0, n - d, 400, 3500);
    const int a = int(8.0 * 48000), b = int(10.5 * 48000);
    const float lowSiren = change(low, 0, a, b, 500, 3000), strSiren = change(stream, d, a, b, 500, 3000);
    const float ancSiren = change(anc, 0, a, b, 500, 3000);
    std::printf("      engine band     stream %+5.1f dB   low-delay %+5.1f dB\n", strEngine, lowEngine);
    std::printf("      400-3500 Hz     stream %+5.1f dB   low-delay %+5.1f dB\n", strMid, lowMid);
    std::printf("      siren sounding  stream %+5.1f dB   low-delay %+5.1f dB   ANC %+5.1f dB\n",
                strSiren, lowSiren, ancSiren);
    CHECK_MSG(lowEngine < -6, "engine rumble not suppressed");
    CHECK_MSG(lowSiren > -3, "siren not kept audible while sounding");
    CHECK_MSG(lowSiren > ancSiren + 4, "no better than noise cancelling on the siren");
}

// Same analysis, so the same decisions: every scene scores as it does on the
// stream path.
TEST(lowdelay_makes_the_same_decisions) {
    for (const char *key : {"psc_demo", "clinic", "jeepney"}) {
        const auto x = fixture::readWAV(fixture::scenePath(key));
        const ListeningMode mode = std::string(key) == "clinic" ? ListeningMode::Care : ListeningMode::Commute;
        Engine s(48000, 0.02f, Path::Stream), l(48000, 0.02f, Path::LowDelay);
        EngineSettings st;
        st.context.mode = mode;
        s.setSettings(st);
        l.setSettings(st);
        std::vector<float> ys(960), yl(960);
        int diffs = 0, hops = 0;
        for (size_t i = 0; i + 960 <= x.size(); i += 960, ++hops) {
            s.processHop(x.data() + i, ys.data());
            l.process(x.data() + i, yl.data(), 960);
            if (hops % 4 == 3) {
                const auto a = s.snapshot(), b = l.snapshot();
                if (a.soundCount != b.soundCount) { ++diffs; continue; }
                for (int k = 0; k < a.soundCount; ++k)
                    if (a.sounds[k].category != b.sounds[k].category || a.sounds[k].action != b.sounds[k].action) ++diffs;
            }
        }
        CHECK_MSG(diffs == 0, std::string(key) + ": " + std::to_string(diffs) + " differing snapshots");
    }
}

// What each path does to each source, measured per source.
//
// A mixture of known stems goes through a path. That path's gains are then
// applied to every stem on its own -- in the energy domain, with the
// separator's own framing -- giving the gain each source actually received,
// bin by bin. Decision-level tests ("5/5 as scripted") say what the engine
// *decided*; this says what the listener *gets*.
//
// Two measures, because total energy misleads: a voice's strongest energy is
// its fundamental near 100-300 Hz, exactly where engine rumble lives, and
// cutting the rumble cuts that too -- while intelligibility lives at
// 500-4000 Hz. So each source's gain is reported in a stated band, and the
// talker-versus-masker benefit as the change in talker-to-masker ratio per
// band, averaged over the speech bands. An EQ applies one gain to everything
// in a band, so its benefit there is ~0 by construction; only separation can
// raise it.
namespace {

struct StemSpec { const char *label; const char *file; float db; };

struct PerSource {
    std::vector<std::string> labels;
    // [source][bin], long-term energy summed over hops.
    std::vector<std::vector<double>> in, stream, low;
    float binHz;
    // The method's prediction for the mixture itself, and what each path
    // actually produced, measured hop by hop with uniform time weight.
    std::vector<double> mixIn, mixStream, mixLow;
    std::vector<double> actIn, actInS, actStream, actLow;   // hop-length FFT bins
    float actBinHz;

    static float bandGain(const std::vector<double> &out, const std::vector<double> &in, float binHz, float lo, float hi) {
        double a = 0, b = 0;
        for (size_t k = 1; k < in.size(); ++k) {
            const float f = float(k) * binHz;
            if (f >= lo && f < hi) { a += out[k]; b += in[k]; }
        }
        return float(10 * std::log10(a / b));
    }

    float gain(const std::vector<std::vector<double>> &out, size_t s, float lo, float hi) const {
        double a = 0, b = 0;
        for (size_t k = 1; k < in[s].size(); ++k) {
            const float f = float(k) * binHz;
            if (f >= lo && f < hi) { a += out[s][k]; b += in[s][k]; }
        }
        return float(10 * std::log10(a / b));
    }
    /// Mean change in talker-to-masker ratio over the EQ bands in 500-4000 Hz.
    float benefit(const std::vector<std::vector<double>> &out, size_t talker, size_t masker) const {
        const auto c = Engine::lowDelayCentres();
        double sum = 0;
        int n = 0;
        for (size_t b = 0; b < c.size(); ++b) {
            if (c[b] < 500 || c[b] > 4000) continue;
            const float lo = b > 0 ? std::sqrt(c[b - 1] * c[b]) : 0, hi = b + 1 < c.size() ? std::sqrt(c[b] * c[b + 1]) : 24000;
            double ti = 0, to = 0, mi = 0, mo = 0;
            for (size_t k = 1; k < in[talker].size(); ++k) {
                const float f = float(k) * binHz;
                if (f < lo || f >= hi) continue;
                ti += in[talker][k]; to += out[talker][k]; mi += in[masker][k]; mo += out[masker][k];
            }
            sum += 10 * std::log10((to / mo) / (ti / mi));
            ++n;
        }
        return float(sum / n);
    }
};

PerSource perSource(const std::vector<StemSpec> &spec, ListeningMode mode) {
    const int hop = 960, nfft = 2 * hop, bins = hop + 1;
    std::vector<std::vector<float>> x;
    size_t len = SIZE_MAX;
    for (const auto &s : spec) {
        auto v = fixture::load(std::string("sources/") + s.file + ".wav");
        const float g = std::pow(10.0f, s.db / 20);
        for (auto &u : v) u *= g;
        len = std::min(len, v.size());
        x.push_back(std::move(v));
    }
    std::vector<float> mix(len, 0.0f);
    for (auto &v : x) { v.resize(len); for (size_t i = 0; i < len; ++i) mix[i] += v[i]; }

    RealFFT fft(nfft);
    std::vector<float> win(nfft), frame(nfft), re(bins), im(bins);
    for (int i = 0; i < nfft; ++i) win[i] = std::sqrt(0.5f - 0.5f * std::cos(2 * kPi * float(i) / float(nfft)));

    EngineSettings st;
    st.context.mode = mode;
    Engine sEng(48000, 0.02f, Path::Stream), lEng(48000, 0.02f, Path::LowDelay);
    sEng.setSettings(st);
    lEng.setSettings(st);
    BandShaper eq(48000, Engine::lowDelayCentres(), Engine::kLowDelayQ);
    PerSource r;
    r.binHz = 48000.0f / float(nfft);
    for (const auto &s : spec) r.labels.push_back(s.label);
    r.in.assign(x.size(), std::vector<double>(bins, 0));
    r.stream = r.low = r.in;
    std::vector<float> y(hop), prevT(eq.bands(), 0.0f), prev2T(eq.bands(), 0.0f), glide(eq.bands());
    std::vector<float> P(bins);
    const int warm = 40, hops = int(len / hop);
    r.mixIn.assign(bins, 0); r.mixStream.assign(bins, 0); r.mixLow.assign(bins, 0);
    RealFFT hopFFT(hop);
    const auto hann = hanning(hop);
    const int hb = hopFFT.bins();
    r.actBinHz = 48000.0f / float(hop);
    r.actIn.assign(hb, 0); r.actInS.assign(hb, 0); r.actStream.assign(hb, 0); r.actLow.assign(hb, 0);
    std::vector<float> hbuf(hop), hre(hb), him(hb), yS(hop), yL(hop);
    auto hopEnergy = [&](const float *v, std::vector<double> &acc) {
        for (int i = 0; i < hop; ++i) hbuf[i] = v[i] * hann[i];
        hopFFT.forward(hbuf.data(), hre.data(), him.data());
        for (int k = 0; k < hb; ++k) acc[k] += double(hre[k]) * hre[k] + double(him[k]) * him[k];
    };
    for (int h = 0; h < hops; ++h) {
        sEng.processHop(mix.data() + size_t(h) * hop, y.data());
        yS = y;
        // Low-delay: the gains audible during hop h glide from the decision
        // made two hops back to the one made at the end of the last hop.
        for (int b = 0; b < eq.bands(); ++b) glide[b] = 0.5f * (prev2T[b] + prevT[b]);
        eq.setGains(glide.data());
        lEng.process(mix.data() + size_t(h) * hop, y.data(), hop);
        yL = y;
        prev2T = prevT;
        prevT = lEng.lowDelayTargetDB();
        if (h < warm) continue;
        // Actual output, uniformly weighted. The stream path's output hop h
        // carries input hop h-1 (the separator's one-hop delay); the
        // low-delay path's carries input hop h.
        hopEnergy(mix.data() + size_t(h) * hop, r.actIn);
        hopEnergy(mix.data() + size_t(h - 1) * hop, r.actInS);
        hopEnergy(yL.data(), r.actLow);
        hopEnergy(yS.data(), r.actStream);
        const auto &sep = sEng.separator();
        const auto &mx = sEng.mixer();
        const auto &sg = mx.streamGainDB();
        for (size_t s = 0; s < x.size(); ++s) {
            for (int i = 0; i < nfft; ++i) frame[i] = x[s][size_t(h - 1) * hop + i] * win[i];
            fft.forward(frame.data(), re.data(), im.data());
            for (int k = 1; k < bins; ++k) {
                const float f = float(k) * r.binHz;
                // Streams are summed back as waveforms, so a bin's net gain is
                // the mask-weighted *sum* of the stream gains, squared.
                double a = 0;
                for (int m = 0; m < kStreamCount; ++m) {
                    const float mk = sep.mask(StreamKind(m))[k];
                    const float gk = m == int(StreamKind::Environment) ? std::pow(10.0f, mx.shaper().response(f) / 20)
                                                                       : std::pow(10.0f, sg[m] / 20);
                    a += double(mk) * gk;
                }
                const double streamG2 = a * a;
                const double p = double(re[k]) * re[k] + double(im[k]) * im[k];
                const double lowG2 = std::pow(10.0f, eq.response(f) / 10);
                r.in[s][k] += p;
                r.stream[s][k] += p * streamG2;
                r.low[s][k] += p * lowG2;
            }
        }
        // The same prediction, on the mixture itself.
        for (int i = 0; i < nfft; ++i) frame[i] = mix[size_t(h - 1) * hop + i] * win[i];
        fft.forward(frame.data(), re.data(), im.data());
        for (int k = 1; k < bins; ++k) {
            const float f = float(k) * r.binHz;
            double a = 0;
            for (int m = 0; m < kStreamCount; ++m) {
                const float mk = sep.mask(StreamKind(m))[k];
                const float gk = m == int(StreamKind::Environment) ? std::pow(10.0f, mx.shaper().response(f) / 20)
                                                                   : std::pow(10.0f, sg[m] / 20);
                a += double(mk) * gk;
            }
            const double p = double(re[k]) * re[k] + double(im[k]) * im[k];
            r.mixIn[k] += p;
            r.mixStream[k] += p * a * a;
            r.mixLow[k] += p * std::pow(10.0f, eq.response(f) / 10);
        }
    }
    return r;
}

void report(const char *title, const PerSource &g) {
    std::printf("      %s\n", title);
    std::printf("        %-30s %9s %11s\n", "gain, 500-4000 Hz", "stream", "low-delay");
    for (size_t s = 0; s < g.labels.size(); ++s)
        std::printf("        %-30s %+7.1f dB %+8.1f dB\n", g.labels[s].c_str(),
                    g.gain(g.stream, s, 500, 4000), g.gain(g.low, s, 500, 4000));
    for (size_t s = 1; s < g.labels.size(); ++s)
        std::printf("        %-30s %+7.1f dB %+8.1f dB\n", ("talker over " + g.labels[s]).c_str(),
                    g.benefit(g.stream, 0, s), g.benefit(g.low, 0, s));
}

}  // namespace

// The method checks itself: for the mixture, its prediction must match what
// each path actually produced, measured hop by hop with uniform weight. (A
// first version compared against one long windowed FFT of the whole clip,
// which weights the middle of the clip over its ends; with the engine taking
// ~1.5 s to settle on "engine noise" in a 3 s clip, that read -10.9 dB where
// the uniform truth is about -4.6.)
TEST(lowdelay_per_source_method_is_sound) {
    const auto g = perSource({{"talker", "human_speech", -8}, {"engine rumble", "engine_noise", -10}},
                             ListeningMode::Commute);
    report("Commute: talker + engine rumble", g);
    for (auto [lo, hi] : {std::pair{20.0f, 300.0f}, std::pair{500.0f, 4000.0f}}) {
        const float pS = PerSource::bandGain(g.mixStream, g.mixIn, g.binHz, lo, hi);
        const float pL = PerSource::bandGain(g.mixLow, g.mixIn, g.binHz, lo, hi);
        const float aS = PerSource::bandGain(g.actStream, g.actInS, g.actBinHz, lo, hi);
        const float aL = PerSource::bandGain(g.actLow, g.actIn, g.actBinHz, lo, hi);
        std::printf("        mix %4.0f-%-4.0f Hz  predicted %+5.1f / %+5.1f   actual %+5.1f / %+5.1f dB (stream / low-delay)\n",
                    lo, hi, pS, pL, aS, aL);
        CHECK_MSG(std::abs(pS - aS) < 1.5f, "stream-path prediction off by " + std::to_string(pS - aS) + " dB");
        CHECK_MSG(std::abs(pL - aL) < 1.5f, "low-delay prediction off by " + std::to_string(pL - aL) + " dB");
    }
}

// Not pass/fail on the stream path: Care mode's benefit, reported on both
// paths so the trade stays visible. Asserted only for what the low-delay path
// promises -- it must not make the talker worse off than its competition.
TEST(lowdelay_per_source_care_mode) {
    const auto two = perSource({{"talker", "human_speech", -8}, {"waiting room", "crowd_speech", -11}},
                               ListeningMode::Care);
    report("Care: talker + waiting room", two);
    const auto four = perSource({{"talker", "human_speech", -8}, {"waiting room", "crowd_speech", -11},
                                 {"air-conditioning", "mechanical_noise", -9}, {"television", "music", -10}},
                                ListeningMode::Care);
    report("Care: clinic, four sources", four);
    for (size_t s = 1; s < four.labels.size(); ++s)
        CHECK_MSG(four.benefit(four.low, 0, s) > -1.5f, "low-delay path disadvantages the talker vs " + four.labels[s]);
}

TEST(lowdelay_fits_the_realtime_budget) {
    auto x = fixture::readWAV(fixture::scenePath("clinic"));
    std::vector<float> y(96);
    Engine e(48000, 0.02f, Path::LowDelay);
    EngineSettings s;
    s.context.mode = ListeningMode::Care;
    e.setSettings(s);
    const auto t0 = std::chrono::steady_clock::now();
    size_t i = 0;
    for (; i + 96 <= x.size(); i += 96) e.process(x.data() + i, y.data(), 96);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double audio = 1000.0 * double(i) / 48000.0;
    std::printf("      low-delay: %.2f ms of compute per second of audio (%.2f%% of real time)\n",
                ms / audio * 1000, 100 * ms / audio);
    CHECK(ms < audio * 0.25);
}
