// Policy engine and SafetyGuard. Port of Policy.swift (policy/*.py).
//
// Layers, each overridable only by the one beneath: mode -> user override ->
// learned bias -> Person Lock -> Name Awareness -> confidence -> SafetyGuard.
//
// The preference learner is not here: it deals in dates and stored records,
// belongs to the app, and is not on the audio path. The engine consumes its
// output through PolicyContext::learnedBias.
#pragma once

#include <array>
#include <cmath>
#include <limits>

#include "aura/taxonomy.hpp"
#include "aura/types.hpp"

namespace aura {

struct ModeProfile {
    ListeningMode mode;
    std::array<SoundAction, kCategoryCount> intents;
    std::array<bool, kCategoryCount> critical;
    /// Walk mode suppresses at 0.7x: over-suppression while walking is a
    /// safety problem, not a matter of taste.
    float suppressionScale;

    SoundAction intent(SoundCategory c) const { return intents[int(c)]; }
    Priority priority(SoundCategory c) const;
};

const ModeProfile &modeProfile(ListeningMode m);
float actionGainDB(SoundAction a);

/// The last layer to touch a decision, and the only one nothing overrides.
struct SafetyGuard {
    static constexpr float kMinGainDB = -3;
    static constexpr float kUncertainLow = 0.30f;
    static constexpr float kUncertainHigh = 0.72f;
    static constexpr float kMaxLiftDB = 8;

    SafetyGuard();
    /// Safety categories the user kept on. Defaults to all of them.
    std::array<bool, kCategoryCount> enabled{};

    bool isProtected(SoundCategory c) const { return info(c).safetyCritical && enabled[int(c)]; }
    /// Applies the floor, the lift and doubt-towards-audibility in place.
    /// Returns whether it overrode anything.
    bool apply(GainDecision &d, const SoundEvent &e, float sceneLevelDB) const;
};

struct PolicyContext {
    ListeningMode mode = ListeningMode::Commute;
    bool enabled = true;
    bool personLockActive = false;
    bool nameDetected = false;
    /// User slider per category in dB; NaN means "not set".
    std::array<float, kCategoryCount> userOverride;
    /// From the app's preference learner; 0 means none.
    std::array<float, kCategoryCount> learnedBias{};
    float suppressionStrength = 1;
    float sceneLevelDB = -30;

    PolicyContext() { userOverride.fill(std::numeric_limits<float>::quiet_NaN()); }
};

class PolicyEngine {
public:
    static constexpr float kPersonLockBoostDB = 6;
    static constexpr float kPersonLockDuckDB = -7;
    static constexpr float kNameBoostDB = 5;

    /// Decide every event; writes n decisions into out, highest priority (then
    /// confidence) first. Never allocates.
    int decide(const SoundEvent *events, int n, const PolicyContext &ctx, GainDecision *out);

    /// What would happen to `c` right now -- drives the mixer rows in the UI.
    GainDecision explain(SoundCategory c, const PolicyContext &ctx) const;

    bool lastSafetyOverride() const { return lastSafetyOverride_; }
    SafetyGuard safety;

private:
    GainDecision decideOne(const SoundEvent &e, const ModeProfile &p, const PolicyContext &ctx) const;
    bool lastSafetyOverride_ = false;
};

}  // namespace aura
