#include "aura/fft.hpp"

#include <algorithm>
#include <climits>

#include "pocketfft_hdronly.h"

namespace aura {

struct RealFFT::Plan {
    explicit Plan(size_t n) : plan(n) {}
    pocketfft::detail::pocketfft_r<float> plan;
};

RealFFT::RealFFT(int n) : n_(n), work_(n), plan_(std::make_unique<Plan>(static_cast<size_t>(n))) {}
RealFFT::~RealFFT() = default;

// pocketfft's real transform works in FFTPACK "halfcomplex" order:
//   [r0, r1, i1, r2, i2, ..., r(n/2)]           (n even)
// and its raw imaginary parts already follow NumPy's sign convention
// (X[k] = sum x[t] e^{-2 pi i k t / n}). That was checked, not assumed: an
// earlier version negated them, as pocketfft's general_r2c appears to, and
// the naive-DFT test in tests/test_fft.cpp caught every imaginary part with
// the wrong sign.

void RealFFT::forward(const float *x, float *re, float *im) {
    std::copy(x, x + n_, work_.begin());
    plan_->plan.exec(work_.data(), 1.0f, true);
    re[0] = work_[0];
    im[0] = 0.0f;
    int i = 1, k = 1;
    for (; i < n_ - 1; i += 2, ++k) {
        re[k] = work_[i];
        im[k] = work_[i + 1];
    }
    if (i < n_) {          // even n: the Nyquist bin is real
        re[k] = work_[i];
        im[k] = 0.0f;
    }
}

void RealFFT::inverse(const float *re, const float *im, float *y) {
    work_[0] = re[0];
    int i = 1, k = 1;
    for (; i < n_ - 1; i += 2, ++k) {
        work_[i] = re[k];
        work_[i + 1] = im[k];
    }
    if (i < n_) work_[i] = re[k];
    plan_->plan.exec(work_.data(), 1.0f / static_cast<float>(n_), false);
    std::copy(work_.begin(), work_.end(), y);
}

int RealFFT::supportedLength(int minimum) {
    int best = INT_MAX;
    for (int f : {1, 3, 5, 15}) {
        int len = f * 16;
        while (len < minimum) len *= 2;
        best = std::min(best, len);
    }
    return best;
}

}  // namespace aura
