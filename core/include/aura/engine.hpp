// The AURA engine: separation -> classification -> policy -> mixing, one hop
// at a time. Port of Engine.swift (pipeline/engine.py).
//
// Threads:
//  * the audio thread calls processHop() (or pushInput()/pullOutput()). It
//    never blocks: settings are read with try_lock into a cached copy, and the
//    snapshot is published with try_lock.
//  * the UI thread calls setSettings() and snapshot().
// Person Lock and Name Awareness run elsewhere (Phase 2) and report in through
// setSemantic(), which is lock-free.
//
// Latency: this design adds about two hops -- one to collect a block, one for
// the separator's 50% overlap -- so 40 ms at 48 kHz, on top of the device's
// own. See algorithmicDelayMS() and docs/LIMITATIONS.md.
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "aura/classifier.hpp"
#include "aura/mixer.hpp"
#include "aura/policy.hpp"
#include "aura/separator.hpp"

namespace aura {

/// How the input reaches the listener. Raw and ANC bypass AURA so the three
/// can be compared honestly on the same material.
enum class Comparison : uint8_t { Raw, ANC, Aura };

struct EngineSettings {
    PolicyContext context;
    Comparison comparison = Comparison::Aura;
    /// Safety categories the user kept on; all by default.
    std::array<bool, kCategoryCount> safetyEnabled = SafetyGuard().enabled;
};

struct SoundCard {
    SoundCategory category;
    float confidence;
    SoundAction action;
    float gainDB;
    bool safetyOverride;
};

struct EngineSnapshot {
    static constexpr int kMaxCards = 6;
    static constexpr int kWavePoints = 90;
    std::array<SoundCard, kMaxCards> sounds{};
    int soundCount = 0;
    bool safetyOverride = false;
    float inputDB = -90, outputDB = -90;
    std::array<float, BandShaper::kBands> bandDB{};
    bool personLock = false, nameHeard = false;
    std::array<float, kWavePoints> waveIn{}, waveOut{};
    float separationMS = 0, classificationMS = 0, policyMS = 0, mixingMS = 0, processingMS = 0;
    float load = 0;
    long frames = 0;
    int dropouts = 0;
};

/// Conventional ANC, for the comparison: attenuates by frequency with no idea
/// what anything means -- the siren goes quiet along with the engine.
class ANCSimulator {
public:
    explicit ANCSimulator(float sampleRate, float cutoff = 900);
    void reset() { z1_ = 0; z2_ = 0; }
    void process(const float *x, float *y, int n);

private:
    float b_[3], a_[2];
    float z1_ = 0, z2_ = 0;
    float gain_, highGain_;
};

class Engine {
public:
    explicit Engine(float sampleRate = 48000, float hopSeconds = 0.02f);

    /// The hop nearest `seconds` of the form {1,3,5,15} * 2^k. 48 kHz gives
    /// exactly 960 (20 ms). Kept identical to the Swift engine's choice.
    static int hopLength(float sampleRate, float seconds = 0.02f);

    int hop() const { return hop_; }
    float sampleRate() const { return sampleRate_; }
    float hopMS() const { return 1000.0f * float(hop_) / sampleRate_; }
    /// Delay the engine adds beyond the device: block collection plus the
    /// separator's overlap.
    float algorithmicDelayMS() const { return 1000.0f * float(hop_ + separator_.algorithmicDelaySamples()) / sampleRate_; }

    // UI thread.
    void setSettings(const EngineSettings &s);
    EngineSettings settings() const;
    EngineSnapshot snapshot() const;

    // Any thread; lock-free.
    void setSemantic(bool personLockActive, bool nameHeard) {
        lockActive_.store(personLockActive, std::memory_order_relaxed);
        nameHeard_.store(nameHeard, std::memory_order_relaxed);
    }

    // Audio thread.
    /// Exactly one hop in, one hop out.
    void processHop(const float *x, float *y);
    /// Arbitrary callback sizes: buffer input, process whole hops, drain output.
    /// Both must be called from the same (audio) thread.
    void pushInput(const float *x, int n);
    void pullOutput(float *y, int n);
    void flush();

    const SourceSeparator &separator() const { return separator_; }

private:
    void publish(float inDB, float outDB);
    static float levelDB(const float *x, int n);

    float sampleRate_;
    int hop_;
    SourceSeparator separator_;
    SoundClassifier classifier_;
    PolicyEngine policy_;
    AudioMixer mixer_;
    ANCSimulator anc_;

    mutable std::mutex settingsLock_;
    EngineSettings pending_, cached_;
    mutable std::mutex snapLock_;
    EngineSnapshot snap_;
    std::atomic<bool> lockActive_{false}, nameHeard_{false};

    std::vector<float> ancHop_, inBuf_, outBuf_, hopIn_, hopOut_;
    int inCount_ = 0, outStart_ = 0, outCount_ = 0;

    std::array<SoundEvent, SoundClassifier::kMaxEvents> events_{};
    std::array<GainDecision, SoundClassifier::kMaxEvents> decisions_{};
    int nEvents_ = 0;
    float stSep_ = 0, stCls_ = 0, stPol_ = 0, stMix_ = 0, stTotal_ = 0;
    std::array<float, EngineSnapshot::kWavePoints> waveIn_{}, waveOut_{};
    int waveHead_ = 0;
    long frames_ = 0;
    int dropouts_ = 0;
};

}  // namespace aura
