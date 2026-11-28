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

Engine::Engine(float sampleRate, float hopSeconds)
    : sampleRate_(sampleRate),
      hop_(hopLength(sampleRate, hopSeconds)),
      separator_(sampleRate, hop_),
      classifier_(sampleRate, hop_),
      mixer_(sampleRate, hop_),
      anc_(sampleRate),
      ancHop_(hop_),
      inBuf_(hop_),
      outBuf_(hop_ * 4),
      hopIn_(hop_),
      hopOut_(hop_) {
    // One hop of slack so output never starves, as the Swift engine primes
    // its output ring.
    outCount_ = hop_;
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

void Engine::processHop(const float *x, float *y) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    // Never wait on the UI thread: take the new settings if they are free,
    // otherwise keep last hop's.
    if (settingsLock_.try_lock()) { cached_ = pending_; settingsLock_.unlock(); }
    policy_.safety.enabled = cached_.safetyEnabled;

    const float *src = x;
    if (cached_.comparison == Comparison::ANC) {
        anc_.process(x, ancHop_.data(), hop_);
        src = ancHop_.data();
    }
    const bool bypass = cached_.comparison != Comparison::Aura || !cached_.context.enabled;

    separator_.separate(src);
    const auto t1 = clock::now();
    nEvents_ = classifier_.classify(src, hop_, separator_.outputs(), events_.data());
    const auto t2 = clock::now();

    PolicyContext ctx = cached_.context;
    ctx.personLockActive = lockActive_.load(std::memory_order_relaxed);
    ctx.nameDetected = nameHeard_.load(std::memory_order_relaxed);
    const float inDB = levelDB(src, hop_);
    ctx.sceneLevelDB = inDB;
    if (bypass) ctx.enabled = false;
    policy_.decide(events_.data(), nEvents_, ctx, decisions_.data());
    const auto t3 = clock::now();

    mixer_.mix(separator_.outputs(), decisions_.data(), nEvents_, bypass, y, hop_);
    const auto t4 = clock::now();

    // Metrics: exponential means, so the readout is stable but current.
    auto ms = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };
    const float k = 0.05f;
    stSep_ += k * (ms(t0, t1) - stSep_);
    stCls_ += k * (ms(t1, t2) - stCls_);
    stPol_ += k * (ms(t2, t3) - stPol_);
    stMix_ += k * (ms(t3, t4) - stMix_);
    stTotal_ += k * (ms(t0, t4) - stTotal_);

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
    outCount_ = hop_;
    std::fill(outBuf_.begin(), outBuf_.end(), 0.0f);
    separator_.reset();
    classifier_.reset();
    mixer_.reset();
    anc_.reset();
}

}  // namespace aura
