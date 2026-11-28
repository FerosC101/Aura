// Port of Engine.swift.
#include "aura/engine.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>

#include "aura/dsp.hpp"

namespace aura {

// ---------------------------------------------------------------- ANC

ANCSimulator::ANCSimulator(float sampleRate, float cutoff) {
    // 2nd-order Butterworth low-pass (bilinear).
    const float k = std::tan(kPi * cutoff / sampleRate);
    const float norm = 1 / (1 + std::sqrt(2.0f) * k + k * k);
    b_[0] = k * k * norm; b_[1] = 2 * k * k * norm; b_[2] = k * k * norm;
    a_[0] = 2 * (k * k - 1) * norm; a_[1] = (1 - std::sqrt(2.0f) * k + k * k) * norm;
    gain_ = std::pow(10.0f, -18.0f / 20);
    highGain_ = std::pow(gain_, 0.45f);
}

void ANCSimulator::process(const float *x, float *y, int n) {
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        const float low = b_[0] * v + z1_;
        z1_ = b_[1] * v - a_[0] * low + z2_;
        z2_ = b_[2] * v - a_[1] * low;
        y[i] = (low * gain_ + (v - low) * highGain_) * 0.9f;
    }
}

// ---------------------------------------------------------------- Engine

int Engine::hopLength(float sampleRate, float seconds) {
    const int want = int(sampleRate * seconds);
    int best = 960, bestErr = INT_MAX;
    for (int f : {1, 3, 5, 15}) {
        for (int n = f * 16; n < want * 2; n *= 2) {
            if (std::abs(n - want) < bestErr) { bestErr = std::abs(n - want); best = n; }
        }
    }
    return best;
}

std::vector<float> Engine::lowDelayCentres() {
    // 50 Hz up in 2/3-octave steps: 50, 79, 126, 200 ... 12.7 kHz.
    std::vector<float> c;
    for (float f = 50; f < 13000; f *= std::pow(2.0f, 2.0f / 3)) c.push_back(f);
    return c;
}

Engine::Engine(float sampleRate, float hopSeconds, Path path)
    : sampleRate_(sampleRate),
      hop_(hopLength(sampleRate, hopSeconds)),
      path_(path),
      separator_(sampleRate, hop_),
      classifier_(sampleRate, hop_),
      mixer_(sampleRate, hop_),
      anc_(sampleRate),
      ancHop_(hop_),
      inBuf_(hop_),
      outBuf_(hop_ * 4),
      hopIn_(hop_),
      hopOut_(hop_),
      eq_(sampleRate, lowDelayCentres(), kLowDelayQ),
      ldLimiter_(sampleRate) {
    // One hop of slack so output never starves, as the Swift engine primes
    // its output ring. The low-delay path keeps none: it never waits.
    outCount_ = path == Path::Stream ? hop_ : 0;

    // Each EQ band owns the analysis bins nearest its centre: split at the
    // geometric midpoints between neighbours.
    const auto &c = eq_.centres();
    const int nb = int(c.size());
    const float binHz = separator_.binHz();
    const int bins = separator_.bins();
    int lo = 0;
    for (int b = 0; b < nb; ++b) {
        const float edge = b + 1 < nb ? std::sqrt(c[b] * c[b + 1]) : sampleRate * 0.5f;
        const int hi = b + 1 < nb ? std::min(bins, int(std::ceil(edge / binHz))) : bins;
        ldBins_.emplace_back(lo, std::max(hi, lo + 1));
        lo = std::max(hi, lo + 1);
    }
    // Which bands a safety category occupies, for its audibility floor --
    // the same octave-overlap measure the mixer uses.
    ldCategoryWeight_.assign(kCategoryCount, std::vector<float>(nb, 0.0f));
    for (int k = 0; k < kCategoryCount; ++k) {
        const float clo = std::max(kCategories[k].bandLoHz, 20.0f);
        const float chi = std::max(kCategories[k].bandHiHz, clo * 1.05f);
        for (int b = 0; b < nb; ++b) {
            const float bLo = std::log10(c[b] / 1.26f), bHi = std::log10(c[b] * 1.26f);
            ldCategoryWeight_[k][b] = clamp(
                std::max(std::min(std::log10(chi), bHi) - std::max(std::log10(clo), bLo), 0.0f) / (bHi - bLo), 0, 1);
        }
    }
    ldFrom_.assign(nb, 0.0f);
    ldTo_.assign(nb, 0.0f);
    ldNow_.assign(nb, 0.0f);
}

void Engine::setSettings(const EngineSettings &s) {
    std::lock_guard<std::mutex> g(settingsLock_);
    pending_ = s;
}

EngineSettings Engine::settings() const {
    std::lock_guard<std::mutex> g(settingsLock_);
    return pending_;
}

EngineSnapshot Engine::snapshot() const {
    std::lock_guard<std::mutex> g(snapLock_);
    return snap_;
}

float Engine::levelDB(const float *x, int n) {
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    return toDB(std::sqrt(s / float(n)));
}

namespace {
using Clock = std::chrono::steady_clock;
float msBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<float, std::milli>(b - a).count();
}
}  // namespace

void Engine::readSettings() {
    // Never wait on the UI thread: take the new settings if they are free,
    // otherwise keep last hop's.
    if (settingsLock_.try_lock()) { cached_ = pending_; settingsLock_.unlock(); }
    policy_.safety.enabled = cached_.safetyEnabled;
}

/// Separation, classification and policy for one hop -- shared by both paths,
/// so they make identical decisions on identical input.
void Engine::analyse(const float *src, bool bypass, float inDB) {
    const auto t0 = Clock::now();
    separator_.separate(src);
    const auto t1 = Clock::now();
    nEvents_ = classifier_.classify(src, hop_, separator_.outputs(), events_.data());
    const auto t2 = Clock::now();

    PolicyContext ctx = cached_.context;
    ctx.personLockActive = lockActive_.load(std::memory_order_relaxed);
    ctx.nameDetected = nameHeard_.load(std::memory_order_relaxed);
    ctx.sceneLevelDB = inDB;
    if (bypass) ctx.enabled = false;
    policy_.decide(events_.data(), nEvents_, ctx, decisions_.data());
    const auto t3 = Clock::now();

    // Metrics: exponential means, so the readout is stable but current.
    const float k = 0.05f;
    stSep_ += k * (msBetween(t0, t1) - stSep_);
    stCls_ += k * (msBetween(t1, t2) - stCls_);
    stPol_ += k * (msBetween(t2, t3) - stPol_);
}

void Engine::processHop(const float *x, float *y) {
    const auto t0 = Clock::now();
    readSettings();
    const float *src = x;
    if (cached_.comparison == Comparison::ANC) {
        anc_.process(x, ancHop_.data(), hop_);
        src = ancHop_.data();
    }
    const bool bypass = cached_.comparison != Comparison::Aura || !cached_.context.enabled;
    const float inDB = levelDB(src, hop_);
    analyse(src, bypass, inDB);

    const auto t3 = Clock::now();
    mixer_.mix(separator_.outputs(), decisions_.data(), nEvents_, bypass, y, hop_);
    const auto t4 = Clock::now();
    const float k = 0.05f;
    stMix_ += k * (msBetween(t3, t4) - stMix_);
    stTotal_ += k * (msBetween(t0, t4) - stTotal_);

    float pi = 0, po = 0;
    for (int i = 0; i < hop_; ++i) { pi = std::max(pi, std::abs(src[i])); po = std::max(po, std::abs(y[i])); }
    waveIn_[waveHead_] = pi;
    waveOut_[waveHead_] = po;
    waveHead_ = (waveHead_ + 1) % EngineSnapshot::kWavePoints;
    ++frames_;
    // Publish roughly 12 times a second.
    if (frames_ % 4 == 0) publish(inDB, levelDB(y, hop_));
}

void Engine::publish(float inDB, float outDB) {
    if (!snapLock_.try_lock()) return;   // the UI is reading; skip this one
    EngineSnapshot &s = snap_;
    s.soundCount = 0;
    for (int i = 0; i < nEvents_ && s.soundCount < EngineSnapshot::kMaxCards; ++i) {
        const SoundEvent &e = events_[i];
        SoundCard card{e.category, e.confidence, SoundAction::Preserve, 0, false};
        for (int j = 0; j < nEvents_; ++j)
            if (decisions_[j].category == e.category) {
                card.action = decisions_[j].action;
                card.gainDB = decisions_[j].gainDB;
                card.safetyOverride = decisions_[j].safetyOverride;
                break;
            }
        s.sounds[s.soundCount++] = card;
    }
    s.safetyOverride = policy_.lastSafetyOverride() && cached_.comparison == Comparison::Aura;
    s.inputDB = inDB;
    s.outputDB = outDB;
    s.bandDB = mixer_.bandDB();
    s.personLock = lockActive_.load(std::memory_order_relaxed);
    s.nameHeard = nameHeard_.load(std::memory_order_relaxed);
    for (int i = 0; i < EngineSnapshot::kWavePoints; ++i) {
        s.waveIn[i] = waveIn_[(waveHead_ + i) % EngineSnapshot::kWavePoints];
        s.waveOut[i] = waveOut_[(waveHead_ + i) % EngineSnapshot::kWavePoints];
    }
    s.separationMS = stSep_; s.classificationMS = stCls_; s.policyMS = stPol_;
    s.mixingMS = stMix_; s.processingMS = stTotal_;
    s.load = stTotal_ / hopMS();
    s.frames = frames_;
    s.dropouts = dropouts_;
    snapLock_.unlock();
}

void Engine::pushInput(const float *x, int n) {
    // Fill hop-sized blocks; process each as it completes.
    int i = 0;
    while (i < n) {
        const int take = std::min(n - i, hop_ - inCount_);
        std::copy(x + i, x + i + take, inBuf_.begin() + inCount_);
        inCount_ += take;
        i += take;
        if (inCount_ == hop_) {
            processHop(inBuf_.data(), hopOut_.data());
            inCount_ = 0;
            const int cap = int(outBuf_.size());
            if (outCount_ + hop_ > cap) { ++dropouts_; continue; }   // reader stalled
            for (int j = 0; j < hop_; ++j) outBuf_[(outStart_ + outCount_ + j) % cap] = hopOut_[j];
            outCount_ += hop_;
        }
    }
}

void Engine::pullOutput(float *y, int n) {
    const int cap = int(outBuf_.size());
    const int got = std::min(n, outCount_);
    for (int i = 0; i < got; ++i) y[i] = outBuf_[(outStart_ + i) % cap];
    outStart_ = (outStart_ + got) % cap;
    outCount_ -= got;
    if (got < n) {
        std::fill(y + got, y + n, 0.0f);
        if (frames_ > 2) ++dropouts_;
    }
}

void Engine::flush() {
    inCount_ = 0;
    outStart_ = 0;
    outCount_ = path_ == Path::Stream ? hop_ : 0;
    ldPos_ = 0;
    std::fill(ldFrom_.begin(), ldFrom_.end(), 0.0f);
    std::fill(ldTo_.begin(), ldTo_.end(), 0.0f);
    std::fill(ldNow_.begin(), ldNow_.end(), 0.0f);
    eq_.reset();
    ldLimiter_.reset();
    std::fill(outBuf_.begin(), outBuf_.end(), 0.0f);
    separator_.reset();
    classifier_.reset();
    mixer_.reset();
    anc_.reset();
}

// ------------------------------------------------------------ low delay

void Engine::process(const float *x, float *y, int n) {
    if (path_ == Path::LowDelay) {
        processLowDelay(x, y, n);
    } else {
        pushInput(x, n);
        pullOutput(y, n);
    }
}

/// The audible path. Every output sample depends only on input samples up to
/// and including itself: the EQ is causal and the gains it uses were decided
/// from audio that has already passed. Nothing is buffered on the way to the
/// ear.
void Engine::processLowDelay(const float *x, float *y, int n) {
    const int nb = eq_.bands();
    int i = 0;
    while (i < n) {
        // Process up to the next sub-block or analysis boundary, whichever
        // comes first, so gains glide every millisecond and the analysis sees
        // exactly one hop at a time.
        const int chunk = std::min({n - i, kSubBlock - (ldPos_ % kSubBlock), hop_ - inCount_});
        std::copy(x + i, x + i + chunk, inBuf_.begin() + inCount_);

        float *out = y + i;
        switch (cached_.comparison) {
            case Comparison::Raw:
                std::copy(x + i, x + i + chunk, out);
                break;
            case Comparison::ANC:
                anc_.process(x + i, out, chunk);
                break;
            case Comparison::Aura: {
                // Glide from the gains in force when the last decision landed
                // to the new ones, across one hop: no steps, so no clicks.
                // The gain is fixed per 1 ms sub-block, not per chunk, so the
                // result is the same however the driver slices the audio.
                const int sub = ldPos_ / kSubBlock;
                const float t = std::min(1.0f, float((sub + 1) * kSubBlock) / float(hop_));
                for (int b = 0; b < nb; ++b) ldNow_[b] = ldFrom_[b] + t * (ldTo_[b] - ldFrom_[b]);
                eq_.setGains(ldNow_.data());
                std::copy(x + i, x + i + chunk, out);
                eq_.process(out, chunk);
                break;
            }
        }
        // Boosts from Person Lock, Name Awareness and the safety lift can
        // stack; clipping a siren would be worse than useless.
        ldLimiter_.process(out, chunk);

        for (int j = 0; j < chunk; ++j) {
            ldOutPeak_ = std::max(ldOutPeak_, std::abs(out[j]));
            ldOutEnergy_ += out[j] * out[j];
        }
        ldPos_ += chunk;
        inCount_ += chunk;
        i += chunk;
        if (inCount_ == hop_) {
            analyseLowDelay(inBuf_.data());
            inCount_ = 0;
        }
    }
}

void Engine::analyseLowDelay(const float *hop) {
    const auto t0 = Clock::now();
    readSettings();
    const bool bypass = cached_.comparison != Comparison::Aura || !cached_.context.enabled;
    const float inDB = levelDB(hop, hop_);
    analyse(hop, bypass, inDB);

    const auto t3 = Clock::now();
    mixer_.updateGains(decisions_.data(), nEvents_);
    lowDelayTargets(bypass);
    // The next glide starts from wherever the EQ is now.
    ldFrom_ = ldNow_;
    ldPos_ = 0;
    const auto t4 = Clock::now();
    const float k = 0.05f;
    stMix_ += k * (msBetween(t3, t4) - stMix_);
    stTotal_ += k * (msBetween(t0, t4) - stTotal_);

    // Same metrics the stream path keeps, measured over the hop just played.
    float pi = 0;
    for (int i = 0; i < hop_; ++i) pi = std::max(pi, std::abs(hop[i]));
    waveIn_[waveHead_] = pi;
    waveOut_[waveHead_] = ldOutPeak_;
    waveHead_ = (waveHead_ + 1) % EngineSnapshot::kWavePoints;
    const float outDB = toDB(std::sqrt(ldOutEnergy_ / float(hop_)));
    ldOutPeak_ = 0;
    ldOutEnergy_ = 0;
    ++frames_;
    if (frames_ % 4 == 0) publish(inDB, outDB);
}

/// Turn this hop's decisions into one gain per EQ band.
///
/// The stream path splits each frequency bin between four streams with masks
/// that sum to one, applies a gain per stream, and sums the streams back as
/// waveforms -- coherently. So a bin's net gain is the mask-weighted sum of the
/// stream gains,
///
///     a(f) = sum_k M_k(f) * G_k(f),
///
/// and a band filter matches the stream path's output energy in band b when
///
///     g_b^2 = sum_{f in b} P(f) * a(f)^2  /  sum_{f in b} P(f).
///
/// G_k is the mixer's gain for stream k: a scalar for the speech and
/// transient streams, the environment shaper's response for the environment.
/// Where one stream owns a bin this is that stream's gain; where several share
/// it, the band takes their blend -- which is exactly what is lost: a band
/// cannot lift a voice and cut the babble inside it at the same time.
///
/// (An earlier version summed G_k^2 * M_k^2 instead, as if the streams were
/// independent noise. With soft masks that under-cuts -- half a bin at gain 1
/// and half at 0 is -6 dB, not -3 -- and the per-source test caught it.)
void Engine::lowDelayTargets(bool bypass) {
    const int nb = eq_.bands();
    if (bypass) {
        std::fill(ldTo_.begin(), ldTo_.end(), 0.0f);
        return;
    }
    const auto &power = separator_.power();
    const auto &sg = mixer_.streamGainDB();
    float g[kStreamCount];
    for (int k = 0; k < kStreamCount; ++k) g[k] = std::pow(10.0f, sg[k] / 20);
    const auto &mP = separator_.mask(StreamKind::PrimarySpeech), &mS = separator_.mask(StreamKind::SecondarySpeech);
    const auto &mT = separator_.mask(StreamKind::Transient), &mE = separator_.mask(StreamKind::Environment);
    const auto &c = eq_.centres();
    for (int b = 0; b < nb; ++b) {
        const auto [lo, hi] = ldBins_[b];
        // The environment curve is a smooth six-band EQ, so its value at the
        // band centre stands for the whole 2/3-octave band.
        const float gEnv = std::pow(10.0f, mixer_.shaper().response(c[b]) / 20);
        double num = 0, den = 0;
        for (int bin = lo; bin < hi; ++bin) {
            const double a = double(mP[bin]) * g[int(StreamKind::PrimarySpeech)] +
                             double(mS[bin]) * g[int(StreamKind::SecondarySpeech)] +
                             double(mT[bin]) * g[int(StreamKind::Transient)] + double(mE[bin]) * gEnv;
            num += power[bin] * a * a;
            den += power[bin];
        }
        // An empty band carries no information; hold its gain rather than
        // snapping it back to unity on silence.
        if (den > 1e-12) ldTo_[b] = clamp(float(10 * std::log10(num / den)), -30, 12);
    }
    // Safety floor, band by band: wherever a protected sound lives, the EQ
    // may not take it below the gain the SafetyGuard granted it.
    for (int i = 0; i < nEvents_; ++i) {
        const GainDecision &d = decisions_[i];
        if (!(d.alwaysAudible || d.safetyOverride)) continue;
        const auto &w = ldCategoryWeight_[int(d.category)];
        for (int b = 0; b < nb; ++b)
            if (w[b] > 0.05f) ldTo_[b] = std::max(ldTo_[b], d.gainDB);
    }
}

}  // namespace aura
