// Value types shared across the engine.
//
// A port of ios/AuraCore/Sources/AuraCore/Types.swift, itself a port of
// src/aura/types.py. All three must agree: the C++ engine is checked against
// the same fixtures the Swift and Python engines pass.
#pragma once

#include <cmath>
#include <cstdint>

namespace aura {

enum class ListeningMode : uint8_t { Care, Focus, Commute, Social, Walk, Custom };
constexpr int kModeCount = 6;

/// Ordered loudest to quietest, so the highest rank is the most audible.
enum class SoundAction : uint8_t { Suppress = 0, Reduce = 1, Preserve = 2, Enhance = 3 };

inline int rank(SoundAction a) { return static_cast<int>(a); }

/// The action a final gain amounts to. Thresholds match types.py.
inline SoundAction actionForGain(float db) {
    if (db >= 2.0f) return SoundAction::Enhance;
    if (db > -3.0f) return SoundAction::Preserve;
    if (db > -12.0f) return SoundAction::Reduce;
    return SoundAction::Suppress;
}

enum class Priority : uint8_t { Low = 0, Normal = 1, High = 2, Critical = 3 };

/// The separated streams the mixer can address independently.
enum class StreamKind : uint8_t { PrimarySpeech = 0, SecondarySpeech, Transient, Environment };
constexpr int kStreamCount = 4;

enum class SoundCategory : uint8_t {
    HumanSpeech, CrowdSpeech, VehicleHorn, EmergencySiren, EngineNoise,
    GeneralTraffic, Alarm, Music, MechanicalNoise, Announcement,
    BicycleBell, ApproachingVehicle, WarningSignal, Ambient,
};
constexpr int kCategoryCount = 14;

struct SoundEvent {
    SoundCategory category;
    float confidence;
    StreamKind stream;
    float levelDB = -60.0f;
};

/// What the policy engine decided for one detected sound.
///
/// No `reason` string, unlike the Swift and Python versions: a decision is
/// made on the audio thread, and building text there allocates. The UI can
/// reconstruct the explanation from these fields when it needs one.
struct GainDecision {
    SoundCategory category;
    SoundAction action;
    float gainDB;
    Priority priority;
    StreamKind stream;
    float confidence = 1.0f;
    bool alwaysAudible = false;
    bool safetyOverride = false;

    float linearGain() const { return std::pow(10.0f, gainDB / 20.0f); }
};

}  // namespace aura
