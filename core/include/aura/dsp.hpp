// Small DSP building blocks. Port of DSPUtil.swift.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace aura {

constexpr float kEps = 1e-10f;
constexpr float kPi = 3.14159265358979323846f;

/// Fixed-capacity history of recent values, oldest first on read.
/// Storage is allocated once in the constructor; push never allocates.
class History {
public:
    explicit History(int capacity) : storage_(capacity, 0.0f), capacity_(capacity) {}

    void push(float v) {
        storage_[head_] = v;
        head_ = (head_ + 1) % capacity_;
        count_ = std::min(count_ + 1, capacity_);
    }
    void clear() { head_ = 0; count_ = 0; }

    int count() const { return count_; }
    int capacity() const { return capacity_; }

    /// Value i in chronological order (0 = oldest).
    float at(int i) const { return storage_[(head_ - count_ + i + capacity_) % capacity_]; }

    float mean() const {
        if (count_ == 0) return 0;
        float s = 0;
        for (int i = 0; i < count_; ++i) s += at(i);
        return s / static_cast<float>(count_);
    }

    /// Population variance (NumPy's default ddof=0).
    float variance() const {
        if (count_ == 0) return 0;
        const float m = mean();
        float s = 0;
        for (int i = 0; i < count_; ++i) { const float d = at(i) - m; s += d * d; }
        return s / static_cast<float>(count_);
    }

private:
    std::vector<float> storage_;
    int head_ = 0;
    int count_ = 0;
    int capacity_;
};

/// Symmetric Hann window, identical to np.hanning(n).
inline std::vector<float> hanning(int n) {
    if (n <= 1) return {1.0f};
    std::vector<float> w(n);
    for (int i = 0; i < n; ++i) w[i] = 0.5f - 0.5f * std::cos(2 * kPi * float(i) / float(n - 1));
    return w;
}

/// Least-squares slope of y against x (np.polyfit(x, y, 1)[0]), in double.
inline float linearSlope(const float *x, const float *y, int n) {
    if (n <= 1) return 0;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < n; ++i) {
        const double a = x[i], b = y[i];
        sx += a; sy += b; sxx += a * a; sxy += a * b;
    }
    const double dn = n;
    const double den = dn * sxx - sx * sx;
    if (std::abs(den) <= 1e-12) return 0;
    return static_cast<float>((dn * sxy - sx * sy) / den);
}

inline float clamp(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }

inline float toDB(float rms) { return 20.0f * std::log10(std::max(rms, 1e-9f)); }

/// 0 below lo, 1 above hi, linear between.
inline float ramp(float x, float lo, float hi) {
    if (hi <= lo) return x >= hi ? 1.0f : 0.0f;
    return clamp((x - lo) / (hi - lo), 0, 1);
}

inline float invRamp(float x, float lo, float hi) { return 1.0f - ramp(x, lo, hi); }

/// Trapezoid: 1 on [pLo, pHi], tapering to 0 at lo and hi.
inline float window(float x, float lo, float pLo, float pHi, float hi) {
    if (x < pLo) return ramp(x, lo, pLo);
    if (x > pHi) return invRamp(x, pHi, hi);
    return 1.0f;
}

/// Notched moving-average local floor: out[i] is the mean of mag over a window
/// of halfWidth around i, excluding `notch` bins either side of i itself.
inline void notchedFloor(const float *mag, int n, int halfWidth, int notch, float *out) {
    const int c = halfWidth;
    const float kept = float((2 * c + 1) - (2 * std::min(notch, c) + 1));
    if (kept <= 0) { std::fill(out, out + n, 0.0f); return; }
    const float inv = 1.0f / kept;
    for (int i = 0; i < n; ++i) {
        float s = 0;
        const int lo = std::max(0, i - c), hi = std::min(n - 1, i + c);
        for (int j = lo; j <= hi; ++j) {
            const int d = j - i;
            if (d < -notch || d > notch) s += mag[j];
        }
        out[i] = s * inv;
    }
}

}  // namespace aura
