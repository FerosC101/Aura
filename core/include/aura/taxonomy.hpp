// The AURA sound taxonomy: the acoustic metadata every component needs.
//
// Port of Taxonomy.swift (and classification/taxonomy.py). Display labels and
// icons are deliberately not here -- they are UI, and the Android app keeps its
// own. The engine never needs a word to describe a sound, only its stream, its
// spectral home and whether the SafetyGuard protects it.
#pragma once

#include <array>
#include <string_view>

#include "aura/types.hpp"

namespace aura {

struct CategoryInfo {
    std::string_view key;      // matches the Python taxonomy keys exactly
    StreamKind stream;
    bool safetyCritical;
    float bandLoHz;
    float bandHiHz;
};

inline constexpr std::array<CategoryInfo, kCategoryCount> kCategories = {{
    {"human_speech", StreamKind::PrimarySpeech, false, 85, 4000},
    {"crowd_speech", StreamKind::SecondarySpeech, false, 150, 3500},
    {"vehicle_horn", StreamKind::Transient, true, 300, 4000},
    {"emergency_siren", StreamKind::Transient, true, 500, 3000},
    {"engine_noise", StreamKind::Environment, false, 20, 300},
    {"general_traffic", StreamKind::Environment, false, 100, 6000},
    {"alarm", StreamKind::Transient, true, 800, 6000},
    {"music", StreamKind::Environment, false, 40, 12000},
    {"mechanical_noise", StreamKind::Environment, false, 60, 8000},
    {"announcement", StreamKind::PrimarySpeech, false, 200, 4000},
    {"bicycle_bell", StreamKind::Transient, true, 1500, 8000},
    {"approaching_vehicle", StreamKind::Environment, true, 50, 4000},
    {"warning_signal", StreamKind::Transient, true, 700, 5000},
    {"ambient", StreamKind::Environment, false, 20, 20000},
}};

inline const CategoryInfo &info(SoundCategory c) { return kCategories[static_cast<int>(c)]; }

inline SoundEvent makeEvent(SoundCategory c, float confidence, float levelDB = -60.0f) {
    const float clamped = confidence < 0 ? 0 : (confidence > 1 ? 1 : confidence);
    return {c, clamped, info(c).stream, levelDB};
}

/// Look a category up by its key ("vehicle_horn"); false if unknown.
inline bool categoryFromKey(std::string_view key, SoundCategory &out) {
    for (int i = 0; i < kCategoryCount; ++i) {
        if (kCategories[i].key == key) {
            out = static_cast<SoundCategory>(i);
            return true;
        }
    }
    return false;
}

}  // namespace aura
