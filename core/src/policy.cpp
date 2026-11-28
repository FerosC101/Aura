// Port of Policy.swift; mode tables and constants are identical.
#include "aura/policy.hpp"

#include <algorithm>
#include <initializer_list>
#include <utility>

#include "aura/dsp.hpp"

namespace aura {
namespace {

using S = SoundCategory;
using A = SoundAction;

ModeProfile make(ListeningMode m, A defaultAction, float scale,
                 std::initializer_list<std::pair<S, A>> intents, std::initializer_list<S> critical = {}) {
    ModeProfile p{m, {}, {}, scale};
    p.intents.fill(defaultAction);
    p.critical.fill(false);
    for (auto [c, a] : intents) p.intents[int(c)] = a;
    for (auto c : critical) p.critical[int(c)] = true;
    return p;
}

// Built by name, as in Policy.swift, so the table cannot drift out of the
// enum's order.
const std::array<ModeProfile, kModeCount> kProfiles = {
    // Care: the difference from Social is crowdSpeech and music -- in a clinic
    // the competing sound is other speech and a television. See CARE in
    // policy/modes.py for why music and machinery are reduced, not suppressed.
    make(ListeningMode::Care, A::Reduce, 1.2f,
         {{S::HumanSpeech, A::Enhance}, {S::Announcement, A::Preserve}, {S::CrowdSpeech, A::Suppress},
          {S::Music, A::Reduce}, {S::MechanicalNoise, A::Reduce}, {S::Ambient, A::Reduce},
          {S::GeneralTraffic, A::Reduce}, {S::EngineNoise, A::Reduce},
          {S::Alarm, A::Preserve}, {S::EmergencySiren, A::Preserve}, {S::VehicleHorn, A::Preserve},
          {S::WarningSignal, A::Preserve}, {S::BicycleBell, A::Preserve}, {S::ApproachingVehicle, A::Preserve}}),
    make(ListeningMode::Focus, A::Reduce, 1.15f,
         {{S::HumanSpeech, A::Preserve}, {S::CrowdSpeech, A::Suppress}, {S::Announcement, A::Preserve},
          {S::GeneralTraffic, A::Suppress}, {S::EngineNoise, A::Suppress}, {S::MechanicalNoise, A::Suppress},
          {S::Music, A::Reduce}, {S::Ambient, A::Suppress}, {S::Alarm, A::Preserve}, {S::EmergencySiren, A::Preserve},
          {S::VehicleHorn, A::Preserve}, {S::WarningSignal, A::Preserve}, {S::BicycleBell, A::Reduce},
          {S::ApproachingVehicle, A::Reduce}}),
    make(ListeningMode::Commute, A::Reduce, 1.0f,
         {{S::HumanSpeech, A::Preserve}, {S::Announcement, A::Enhance}, {S::CrowdSpeech, A::Reduce},
          {S::VehicleHorn, A::Preserve}, {S::EmergencySiren, A::Preserve}, {S::WarningSignal, A::Preserve},
          {S::Alarm, A::Preserve}, {S::EngineNoise, A::Suppress}, {S::GeneralTraffic, A::Reduce},
          {S::MechanicalNoise, A::Reduce}, {S::Music, A::Reduce}, {S::Ambient, A::Reduce},
          {S::ApproachingVehicle, A::Preserve}, {S::BicycleBell, A::Preserve}}),
    make(ListeningMode::Social, A::Reduce, 1.0f,
         {{S::HumanSpeech, A::Enhance}, {S::CrowdSpeech, A::Suppress}, {S::Announcement, A::Preserve},
          {S::Music, A::Reduce}, {S::GeneralTraffic, A::Suppress}, {S::EngineNoise, A::Suppress},
          {S::MechanicalNoise, A::Suppress}, {S::Ambient, A::Suppress}, {S::Alarm, A::Preserve},
          {S::EmergencySiren, A::Preserve}, {S::VehicleHorn, A::Preserve}, {S::WarningSignal, A::Preserve},
          {S::BicycleBell, A::Preserve}, {S::ApproachingVehicle, A::Preserve}}),
    make(ListeningMode::Walk, A::Preserve, 0.7f,
         {{S::ApproachingVehicle, A::Enhance}, {S::VehicleHorn, A::Enhance}, {S::EmergencySiren, A::Enhance},
          {S::BicycleBell, A::Enhance}, {S::WarningSignal, A::Enhance}, {S::Alarm, A::Preserve},
          {S::HumanSpeech, A::Preserve}, {S::Announcement, A::Preserve}, {S::CrowdSpeech, A::Reduce},
          {S::GeneralTraffic, A::Reduce}, {S::EngineNoise, A::Reduce}, {S::MechanicalNoise, A::Reduce},
          {S::Music, A::Reduce}, {S::Ambient, A::Reduce}},
         {S::ApproachingVehicle, S::VehicleHorn, S::EmergencySiren, S::BicycleBell, S::WarningSignal}),
    make(ListeningMode::Custom, A::Preserve, 1.0f, {}),
};

float confidenceWeight(float c) {
    return c <= SafetyGuard::kUncertainLow
               ? 0
               : clamp((c - SafetyGuard::kUncertainLow) / (0.85f - SafetyGuard::kUncertainLow), 0, 1);
}

}  // namespace

Priority ModeProfile::priority(SoundCategory c) const {
    if (critical[int(c)]) return Priority::Critical;
    if (mode == ListeningMode::Commute && c == S::Announcement) return Priority::High;
    switch (intent(c)) {
        case A::Enhance: return Priority::High;
        case A::Preserve: return Priority::Normal;
        default: return Priority::Low;
    }
}

const ModeProfile &modeProfile(ListeningMode m) { return kProfiles[int(m)]; }

float actionGainDB(SoundAction a) {
    switch (a) {
        case A::Enhance: return 5;
        case A::Preserve: return 0;
        case A::Reduce: return -9;
        case A::Suppress: return -16;
    }
    return 0;
}

SafetyGuard::SafetyGuard() {
    for (int i = 0; i < kCategoryCount; ++i) enabled[i] = kCategories[i].safetyCritical;
}

bool SafetyGuard::apply(GainDecision &d, const SoundEvent &e, float sceneLevelDB) const {
    if (!isProtected(d.category)) return false;
    d.alwaysAudible = true;
    d.priority = Priority::Critical;
    bool overridden = false;
    // 1. Hard floor.
    if (d.gainDB < kMinGainDB) { d.gainDB = kMinGainDB; overridden = true; }
    // 2. Lift a quiet warning above a loud scene.
    const float deficit = sceneLevelDB - e.levelDB;
    if (deficit > 6) {
        const float lift = std::min(kMaxLiftDB, deficit - 6);
        if (lift > 0.5f) { d.gainDB = std::max(d.gainDB, lift); overridden = true; }
    }
    // 3. Doubt resolves towards audibility.
    if (e.confidence >= kUncertainLow && e.confidence < kUncertainHigh && d.gainDB < 0) {
        d.gainDB = 0;
        overridden = true;
    }
    if (overridden) {
        d.safetyOverride = true;
        d.action = actionForGain(d.gainDB);
    }
    return overridden;
}

GainDecision PolicyEngine::decideOne(const SoundEvent &e, const ModeProfile &p, const PolicyContext &ctx) const {
    const SoundCategory c = e.category;
    SoundAction action = p.intent(c);
    float gain = actionGainDB(action);
    Priority priority = p.priority(c);

    if (gain < 0) gain *= p.suppressionScale * ctx.suppressionStrength;

    const float o = ctx.userOverride[int(c)];
    if (!std::isnan(o)) {
        gain = o;
        action = actionForGain(o);
        priority = std::max(priority, Priority::Normal);
    }
    const float b = ctx.learnedBias[int(c)];
    if (std::abs(b) > 0.25f) gain += b;
    if (ctx.personLockActive) {
        if (e.stream == StreamKind::PrimarySpeech) {
            gain += kPersonLockBoostDB;
            priority = Priority::High;
        } else if (e.stream == StreamKind::SecondarySpeech) {
            gain += kPersonLockDuckDB * ctx.suppressionStrength;
        }
    }
    if (ctx.nameDetected && (e.stream == StreamKind::PrimarySpeech || e.stream == StreamKind::SecondarySpeech)) {
        gain = std::max(gain, 0.0f) + kNameBoostDB;
        priority = std::max(priority, Priority::High);
    }
    // Tentative detections produce tentative actions.
    const float w = confidenceWeight(e.confidence);
    if (w < 0.999f) gain *= w;
    gain = clamp(gain, -40, 12);
    (void)action;
    GainDecision d{c, actionForGain(gain), gain, priority, e.stream, e.confidence};
    d.alwaysAudible = info(c).safetyCritical;
    return d;
}

int PolicyEngine::decide(const SoundEvent *events, int n, const PolicyContext &ctx, GainDecision *out) {
    if (!ctx.enabled) {
        lastSafetyOverride_ = false;
        for (int i = 0; i < n; ++i)
            out[i] = {events[i].category, A::Preserve, 0, Priority::Normal, events[i].stream, events[i].confidence};
        return n;
    }
    const ModeProfile &profile = modeProfile(ctx.mode);
    bool any = false;
    for (int i = 0; i < n; ++i) {
        out[i] = decideOne(events[i], profile, ctx);
        any = safety.apply(out[i], events[i], ctx.sceneLevelDB) || any;
    }
    lastSafetyOverride_ = any;
    std::stable_sort(out, out + n, [](const GainDecision &a, const GainDecision &b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.confidence > b.confidence;
    });
    return n;
}

GainDecision PolicyEngine::explain(SoundCategory c, const PolicyContext &ctx) const {
    const SoundEvent e = makeEvent(c, 0.9f, ctx.sceneLevelDB);
    // Confidence 1, not the probe's 0.9: Swift's GainDecision default, kept for parity.
    if (!ctx.enabled) return {c, A::Preserve, 0, Priority::Normal, e.stream, 1.0f};
    GainDecision d = decideOne(e, modeProfile(ctx.mode), ctx);
    safety.apply(d, e, ctx.sceneLevelDB);
    return d;
}

}  // namespace aura
